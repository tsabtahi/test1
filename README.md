


```
docker rm -f det_rf
docker run -d --name det_rf --gpus '"device=1"' --ipc=host --user $(id -u):$(id -g) -e HOME=/tmp \
  -v /home/tabtahi/SATLOCK/dataset/annotations_adjusted:/ann:ro \
  -v /home/tabtahi/SATLOCK/dataset/cphd_crops:/crops:ro -v /home/tabtahi/SATLOCK/runs:/runs \
  cphd-gpu /app/train_raw.py train --crops /crops --ann-root /ann --out /runs/det_rfdetr_s_e40 \
  --only-adjusted --arch det --detector rfdetr --rfdetr-size small --fixed-dft --aug --amp \
  --batch 4 --epochs 40 --samples-per-epoch 2000 --lr 1e-4 --shift-m 128 --collage-every 4
```
