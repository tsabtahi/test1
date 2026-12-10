"""Compare train_raw.py runs side by side (e.g. Faster R-CNN vs RF-DETR on the same scenes).

    python compare_runs.py /runs/det_frcnn /runs/det_rfdetr_s [more runs ...] [--out /runs/compare.png]

For every run, from its config.json and metrics.jsonl:
    model       arch / detector / size or backbone, parameters (from the log), DFT fixed or learnable
    best        epoch with the highest validation AP30, and at that epoch: AP30, AP50, recall and precision within
                25 m, false alarms per km2, centre error
    last        validation AP30 at the last epoch, and the training-set AP30 there (eval_train) -> overfitting gap
    speed       median crops/s over training
It warns when the runs were not validated on the same scenes (then the numbers do not compare), and with --out draws
validation AP30 (solid) and training-set AP30 (dashed) per epoch for all runs.
"""
import argparse, json, os, statistics


def load(run):
    cfg = json.load(open(os.path.join(run, "config.json")))
    ev, evt, steps = [], [], []
    for line in open(os.path.join(run, "metrics.jsonl")):
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if "eval" in d:
            ev.append(d["eval"])
        elif "eval_train" in d:
            evt.append(d["eval_train"])
        elif "step" in d:
            steps.append(d)
    return cfg, ev, evt, steps


def describe(cfg):
    a = cfg.get("args", {})
    arch = cfg.get("arch", a.get("arch"))
    if arch == "det":
        det = cfg.get("detector", "fasterrcnn")
        what = f"rfdetr-{cfg.get('rfdetr_size', 'small')}" if det == "rfdetr" else f"{det}/{cfg.get('det_backbone')}"
        ch = cfg.get("det_channels")
        if ch and len(ch) != 5:
            what += f" ({len(ch)} ch)"
    else:
        what = arch
    return what + (" fixedDFT" if cfg.get("fixed_dft") else "") + (" aug" if cfg.get("aug") else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default=None, help="PNG of AP30 per epoch (needs matplotlib)")
    a = ap.parse_args()
    rows, curves, vals = [], [], []
    for r in a.runs:
        try:
            cfg, ev, evt, steps = load(r)
        except FileNotFoundError as e:
            print(f"{r}: {e}")
            continue
        vals.append((r, tuple(sorted(cfg.get("val_scenes") or []))))
        if not ev:
            print(f"{r}: no evaluation yet")
            continue
        best = max(ev, key=lambda e: e.get("ap30", 0))
        last = ev[-1]
        tl = {e["epoch"]: e for e in evt}.get(last["epoch"])
        sp = [s["crops_per_s"] for s in steps if s.get("crops_per_s")]
        rows.append(dict(run=os.path.basename(os.path.normpath(r)), model=describe(cfg), epochs=last["epoch"] + 1,
                         best_ep=best["epoch"], ap30=best["ap30"], ap50=best["ap50"],
                         rec25=best.get("recall_within_25m", float("nan")),
                         prec25=best.get("precision_within_25m", float("nan")),
                         fa=best.get("false_alarms_per_km2", float("nan")), cerr=best.get("centre_error_m", float("nan")),
                         last_ap30=last["ap30"], train_ap30=tl["ap30"] if tl else float("nan"),
                         speed=statistics.median(sp) if sp else float("nan")))
        curves.append((rows[-1]["run"], [(e["epoch"], e["ap30"]) for e in ev], [(e["epoch"], e["ap30"]) for e in evt]))
    if len({v for _, v in vals}) > 1:
        print("WARNING: the runs were validated on different scenes; their numbers do not compare directly.")
        for r, v in vals:
            print(f"   {os.path.basename(os.path.normpath(r))}: {', '.join(v) or '?'}")
    if not rows:
        return
    hdr = ["run", "model", "ep", "best", "AP30", "AP50", "rec25m", "prec25m", "FA/km2", "ctr_m", "AP30 last", "train AP30", "crops/s"]
    keys = ["run", "model", "epochs", "best_ep", "ap30", "ap50", "rec25", "prec25", "fa", "cerr", "last_ap30", "train_ap30", "speed"]
    w = [max(len(h), *(len(f"{r[k]:.3f}" if isinstance(r[k], float) else str(r[k])) for r in rows)) for h, k in zip(hdr, keys)]
    print("  ".join(h.rjust(x) if i > 1 else h.ljust(x) for i, (h, x) in enumerate(zip(hdr, w))))
    for r in rows:
        cells = [f"{r[k]:.3f}" if isinstance(r[k], float) else str(r[k]) for k in keys]
        print("  ".join(c.rjust(x) if i > 1 else c.ljust(x) for i, (c, x) in enumerate(zip(cells, w))))
    print("best = epoch with the highest val AP30 (the metrics after it are at that epoch); "
          "AP30 last / train AP30 = at the last epoch: a big gap means overfitting")
    if a.out:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for k, (name, v, t) in enumerate(curves):
            col = f"C{k}"
            ax.plot([x for x, _ in v], [y for _, y in v], "-o", color=col, ms=3, label=f"{name} val")
            if t:
                ax.plot([x for x, _ in t], [y for _, y in t], "--", color=col, alpha=0.6, label=f"{name} train")
        ax.set_xlabel("epoch"); ax.set_ylabel("AP30"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(a.out, dpi=130)
        print(f"-> {a.out}")


if __name__ == "__main__":
    main()
