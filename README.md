


```
docker rm -f det_rf
docker run -d --name det_rf --gpus '"device=1"' --ipc=host --user $(id -u):$(id -g) -e HOME=/tmp \
  -v /home/tabtahi/SATLOCK/dataset/annotations_adjusted:/ann:ro \
  -v /home/tabtahi/SATLOCK/dataset/cphd_crops:/crops:ro -v /home/tabtahi/SATLOCK/runs:/runs \
  cphd-gpu /app/train_raw.py train --crops /crops --ann-root /ann --out /runs/det_rfdetr_s_e40 \
  --only-adjusted --arch det --detector rfdetr --rfdetr-size small --fixed-dft --aug --amp \
  --batch 4 --epochs 40 --samples-per-epoch 2000 --lr 1e-4 --shift-m 128 --collage-every 4

docker rm -f tb_adj 2>/dev/null
docker run -d --name tb_adj --user $(id -u):$(id -g) -e HOME=/tmp -p 127.0.0.1:6007:6006 \
  -v /home/tabtahi/SATLOCK/runs:/runs:ro --entrypoint tensorboard cphd-gpu \
  --logdir_spec frcnn:/runs/det_frcnn,rfdetr:/runs/det_rfdetr_s_e40 --host 0.0.0.0 --port 6006 --load_fast=false
```

```
docker run -d --name fewshot-api --gpus all \
  -p 8020:8000 \
  -v $(pwd)/weights:/fewshot/weights \
  -v $(pwd)/torch_cache:/root/.cache/torch \
  --restart unless-stopped \
  fewshot-api
```

```
docker rm -f fewshot-api 2>/dev/null
docker run -d --name fewshot-api --gpus all \
  -p 8020:8000 \
  -v $(pwd):/fewshot \
  -v $(pwd)/torch_cache:/root/.cache/torch \
  -w /fewshot \
  --restart unless-stopped \
  <image> \
  uvicorn api_server:app --host 0.0.0.0 --port 8000
```
