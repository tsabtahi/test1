"""Standard object detector on the Fourier features of the CPHD crop (train_raw.py --arch det).

    X (P x S complex phase history)
      -> the Fourier front end of fourier_net.py (taper, DFT along range and cross-range, two half-apertures)
      -> feature channels per transform bin:  logZ  logZ1  logZ2  coh_re  coh_im   (pick with --det-channels)
      -> resampled onto a north-up east/north image, --det-pixel-m per pixel (default 1 m: 512 x 512 for 512 m),
         from the crop's own geometry, so the image is in the same frame as the labels
      -> a detector (--detector):
           fasterrcnn (default), retinanet, fcos: torchvision, ResNet-FPN backbone whose first conv takes the chosen
             channels (ImageNet weights, RGB filters averaged over the new channels)
           rfdetr: RF-DETR transformer (DINOv2 ViT + deformable DETR decoder, COCO weights), --rfdetr-size
             nano / small / medium / large; its patch embedding takes the chosen channels the same way

No ResNet-18 stem or heat/offset/size heads: the detector's own anchors, losses and NMS. Ignored ships (cut off by
the crop edge, or crowd) are left out of the training targets. Output boxes are converted back to crop-local metres
so train_raw.py's evaluation, collages and GeoJSON work unchanged.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from fourier_net import FourierShipNet, LearnableDFT

CHANNELS = ("logZ", "logZ1", "logZ2", "coh_re", "coh_im")


class _Front(nn.Module):
    """The Fourier front end only (same maths and parameter names as FourierShipNet), sampled onto any E/N grid."""
    transform = FourierShipNet.transform
    features = staticmethod(FourierShipNet.features)
    sample_grid = FourierShipNet.sample_grid                      # reads self.cell_en: (n, n, 2) east/north metres

    def __init__(self, P, S, n_pix, pixel_m, learn):
        super().__init__()
        self.dft_p, self.dft_s = LearnableDFT(P, learn), LearnableDFT(S, learn)
        self.taper_p = nn.Parameter(torch.hann_window(P, periodic=False) * 0.9 + 0.1, requires_grad=learn)
        self.taper_s = nn.Parameter(torch.hann_window(S, periodic=False) * 0.9 + 0.1, requires_grad=learn)
        H = n_pix * pixel_m / 2
        c = (torch.arange(n_pix, dtype=torch.float64) + 0.5) * pixel_m
        n_, e_ = torch.meshgrid(H - c, c - H, indexing="ij")         # row 0 = north edge
        self.register_buffer("cell_en", torch.stack([e_, n_], -1), persistent=False)


def _backbone(name, in_ch, pretrained, retina_like):
    from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
    from torchvision.ops.feature_pyramid_network import LastLevelP6P7
    import torchvision
    weights = None
    if pretrained:
        weights = {"resnet18": torchvision.models.ResNet18_Weights.DEFAULT,      # the ones cached in the image
                   "resnet34": torchvision.models.ResNet34_Weights.DEFAULT,
                   "resnet50": torchvision.models.ResNet50_Weights.DEFAULT}[name]
    kw = dict(returned_layers=[2, 3, 4], extra_blocks=LastLevelP6P7(256, 256)) if retina_like else {}
    try:
        bb = resnet_fpn_backbone(backbone_name=name, weights=weights, trainable_layers=5, **kw)
    except Exception as e:                                       # offline / unwritable cache: random init
        print(f"  {name} ImageNet weights not available ({type(e).__name__}: {e}); starting from random weights")
        bb = resnet_fpn_backbone(backbone_name=name, weights=None, trainable_layers=5, **kw)
    old = bb.body.conv1
    new = nn.Conv2d(in_ch, old.out_channels, 7, 2, 3, bias=False)
    new.weight.data = old.weight.data.mean(1, keepdim=True).repeat(1, in_ch, 1, 1) * (3 / in_ch)
    bb.body.conv1 = new
    return bb


class DetShipNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        from torchvision.models.detection import FasterRCNN, RetinaNet, FCOS
        from torchvision.models.detection.anchor_utils import AnchorGenerator
        self.cfg = cfg
        self.px = float(cfg.get("det_pixel_m", 1.0))
        self.H = cfg["cells"] * cfg["cell_m"] / 2
        self.n = int(round(2 * self.H / self.px))
        self.ch = [CHANNELS.index(c) for c in cfg.get("det_channels") or CHANNELS]
        self.front = _Front(cfg["pulses"], cfg["samples"], self.n, self.px, not cfg.get("fixed_dft", False))
        kind, bname = cfg.get("detector", "fasterrcnn"), cfg.get("det_backbone", "resnet50")
        if kind == "rfdetr":                                     # transformer detector: no ResNet / FPN / anchors
            self.det = RFDETRDetector(cfg.get("rfdetr_size", "small"), len(self.ch), self.n,
                                      cfg.get("pretrained", True), cfg.get("max_objs", 100))
            return
        retina_like = kind in ("retinanet", "fcos")
        bb = _backbone(bname, len(self.ch), cfg.get("pretrained", True), retina_like)
        # ships are 5-400 m long and lie at any heading (axis-aligned boxes): small anchors, wide aspect ratios
        s0 = max(4.0, 8.0 / self.px)
        sizes = tuple((s0 * 2 ** i,) for i in range(5))
        ratios = ((0.25, 0.5, 1.0, 2.0, 4.0),) * 5
        common = dict(min_size=self.n, max_size=self.n, image_mean=[0.0] * len(self.ch), image_std=[1.0] * len(self.ch))
        if kind == "fasterrcnn":
            self.det = FasterRCNN(bb, num_classes=2, rpn_anchor_generator=AnchorGenerator(sizes, ratios),
                                  box_detections_per_img=cfg.get("max_objs", 100), box_score_thresh=0.001, **common)
        elif kind == "retinanet":
            self.det = RetinaNet(bb, num_classes=2, anchor_generator=AnchorGenerator(sizes, ratios),
                                 detections_per_img=cfg.get("max_objs", 100), score_thresh=0.001, **common)
        elif kind == "fcos":
            self.det = FCOS(bb, num_classes=2, anchor_generator=AnchorGenerator(sizes, ((1.0,),) * 5),
                            detections_per_img=cfg.get("max_objs", 100), score_thresh=0.001, **common)
        else:
            raise ValueError(f"unknown detector {kind}")

    def front_parameters(self):
        f = self.front
        return [f.dft_p.wr, f.dft_p.wi, f.dft_s.wr, f.dft_s.wi, f.taper_p, f.taper_s]

    def image(self, b):
        """(B, C, n, n) feature image, north up, det_pixel_m per pixel."""
        with torch.autocast("cuda", enabled=False):
            Z, Z1, Z2 = self.front.transform(b["X"].to(torch.complex64))
            x = self.front.features(Z, Z1, Z2).float()[:, self.ch]
            g = F.grid_sample(x, self.front.sample_grid(b), mode="bilinear", padding_mode="zeros", align_corners=False)
        return g

    # crop-local metres [e0, n0, e1, n1] <-> image pixels [x0, y0, x1, y1]
    def m2px(self, bx):
        return torch.stack([(bx[:, 0] + self.H) / self.px, (self.H - bx[:, 3]) / self.px,
                            (bx[:, 2] + self.H) / self.px, (self.H - bx[:, 1]) / self.px], 1)

    def px2m(self, bx):
        return torch.stack([bx[:, 0] * self.px - self.H, self.H - bx[:, 3] * self.px,
                            bx[:, 2] * self.px - self.H, self.H - bx[:, 1] * self.px], 1)

    def targets(self, b, device):
        out = []
        for gt, ig in zip(b["gt"], b["gt_ignore"]):
            gt = torch.as_tensor(gt, dtype=torch.float32, device=device).reshape(-1, 4)
            keep = ~torch.as_tensor(ig, dtype=torch.bool, device=device).reshape(-1)
            p = self.m2px(gt[keep]).clamp(0, self.n) if keep.any() else torch.zeros((0, 4), device=device)
            ok = ((p[:, 2] - p[:, 0]) >= 1) & ((p[:, 3] - p[:, 1]) >= 1)
            p = p[ok]
            out.append(dict(boxes=p, labels=torch.ones(len(p), dtype=torch.int64, device=device)))
        return out

    def forward(self, b):
        img = self.image(b)
        amp = self.cfg.get("amp") and img.is_cuda
        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if amp else _null()
        if self.training:
            with ctx:
                losses = self.det(list(img), self.targets(b, img.device))
            return dict(det_losses={k: v.float() for k, v in losses.items()})
        with ctx:
            res = self.det(list(img))
        dets = [(r["scores"].float(), self.px2m(r["boxes"].float())) for r in res]
        return dict(dets=dets, image=img)


def _ensure_assignment_solver():
    """RF-DETR's matcher solves the Hungarian matching on the GPU with the optional package torch_linear_assignment
    (Triton). If it is missing, or its kernel fails, use SciPy's exact solver (what RF-DETR itself uses on CPU)."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    from rfdetr.models import _assignment
    if getattr(_assignment._solve_to_indices, "_cphd_patched", False):
        return
    original = _assignment._solve_to_indices
    state = {"gpu": True}
    try:
        import torch_linear_assignment  # noqa: F401
    except ImportError:
        state["gpu"] = False
        print("  RF-DETR: torch_linear_assignment not installed, matching with SciPy on the CPU")

    def scipy_solve(stacked, num_matches):
        c = stacked.detach().float().cpu().numpy()
        rows = np.zeros((len(c), num_matches), np.int64)
        cols = np.zeros((len(c), num_matches), np.int64)
        for p in range(len(c)):
            r, k = linear_sum_assignment(c[p])                 # rows come back in ascending order
            rows[p], cols[p] = r[:num_matches], k[:num_matches]
        return torch.from_numpy(rows), torch.from_numpy(cols)

    def solve(stacked, num_matches):
        if state["gpu"]:
            try:
                return original(stacked, num_matches)
            except Exception as e:                             # e.g. Triton kernel not usable here
                state["gpu"] = False
                print(f"  RF-DETR: GPU matching failed ({type(e).__name__}: {e}); using SciPy from now on")
        return scipy_solve(stacked, num_matches)
    solve._cphd_patched = True
    _assignment._solve_to_indices = solve


class RFDETRDetector(nn.Module):
    """RF-DETR (Roboflow, Apache-2.0: DINOv2 windowed ViT backbone + LW-DETR deformable decoder, Hungarian matching,
    no anchors, no NMS) behind the same interface as the torchvision detectors above:
        training:  det(list of (C, n, n) images, targets with pixel xyxy boxes)  ->  dict of weighted losses
        eval:      det(list of images)                                        ->  [dict(boxes=xyxy px, scores)]
    The ViT's patch embedding is rebuilt for the C feature channels (pretrained RGB filters averaged, as for the
    ResNet conv1). The image is resized to the variant's native resolution (small = 512 = our 1 m image, no resize).
    Pretrained COCO weights come from RF_HOME (filled in the Docker image); without them the model starts random."""
    SIZES = {"nano": "RFDETRNanoConfig", "small": "RFDETRSmallConfig", "medium": "RFDETRMediumConfig",
             "large": "RFDETRLargeConfig"}

    def __init__(self, size, in_ch, n, pretrained, max_objs):
        super().__init__()
        import os, logging
        import rfdetr.config as rc
        from rfdetr.models import build_model_from_config, build_criterion_from_config, load_pretrain_weights
        from rfdetr.assets.model_weights import get_model_cache_dir
        logging.getLogger("rfdetr").setLevel(logging.ERROR)
        _ensure_assignment_solver()
        Cfg = getattr(rc, self.SIZES[size])
        weights = None
        if pretrained:
            weights = os.path.join(get_model_cache_dir(), Cfg.model_fields["pretrain_weights"].default)
        mc = Cfg(num_classes=1, pretrain_weights=weights)
        tc = rc.TrainConfig(dataset_dir=".", output_dir=".")
        self.model = build_model_from_config(mc, tc)
        if weights:
            try:
                load_pretrain_weights(self.model, mc)
                print(f"  RF-DETR {size}: COCO weights from {weights}")
            except Exception as e:                             # offline / not in the image: random start
                print(f"  RF-DETR {size}: pretrained weights not available ({type(e).__name__}: {e}); "
                      "starting from random weights")
        else:
            print(f"  RF-DETR {size}: random weights")
        self.criterion, _ = build_criterion_from_config(mc, tc)
        self.res, self.n, self.max_objs = int(mc.resolution), n, max_objs
        pe = [m for name, m in self.model.named_modules() if name.endswith("patch_embeddings")][0]
        old = pe.projection
        new = nn.Conv2d(in_ch, old.out_channels, old.kernel_size, old.stride, bias=old.bias is not None)
        new.weight.data = old.weight.data.mean(1, keepdim=True).repeat(1, in_ch, 1, 1) * (3 / in_ch)
        if old.bias is not None:
            new.bias.data = old.bias.data.clone()
        pe.projection, pe.num_channels = new, in_ch
        for m in self.model.modules():                         # the ViT config records the channel count too
            if hasattr(m, "config") and hasattr(m.config, "num_channels"):
                m.config.num_channels = in_ch

    def _run(self, images):
        x = torch.stack(images)
        if x.shape[-1] != self.res:
            x = F.interpolate(x, size=(self.res, self.res), mode="bilinear", align_corners=False)
        return self.model(x)

    def forward(self, images, targets=None):
        out = self._run(images)
        if self.training:
            n = float(self.n)
            tg = []
            for t in targets:
                bx = t["boxes"] / n                              # pixel xyxy -> normalised cx, cy, w, h
                tg.append(dict(labels=torch.zeros(len(bx), dtype=torch.int64, device=bx.device),
                               boxes=torch.stack([(bx[:, 0] + bx[:, 2]) / 2, (bx[:, 1] + bx[:, 3]) / 2,
                                                  bx[:, 2] - bx[:, 0], bx[:, 3] - bx[:, 1]], 1)))
            ld = self.criterion(out, tg)
            wd = self.criterion.weight_dict
            grouped = {}                                       # aux decoder layers / encoder summed per loss type
            for k, v in ld.items():
                if k in wd:
                    base = k.split("_enc")[0].rstrip("0123456789").rstrip("_")
                    grouped[base] = grouped.get(base, 0.0) + v * wd[k]
            return grouped
        logits, boxes = out["pred_logits"].float(), out["pred_boxes"].float()
        sc = torch.sigmoid(logits[..., 0])                     # class 0 = ship
        res = []
        for s, b in zip(sc, boxes):
            k = min(self.max_objs, len(s))
            top = s.topk(k)
            bb = b[top.indices] * self.n
            xyxy = torch.stack([bb[:, 0] - bb[:, 2] / 2, bb[:, 1] - bb[:, 3] / 2,
                                bb[:, 0] + bb[:, 2] / 2, bb[:, 1] + bb[:, 3] / 2], 1).clamp(0, self.n)
            res.append(dict(boxes=xyxy, scores=top.values, labels=torch.ones_like(top.indices)))
        return res


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False
