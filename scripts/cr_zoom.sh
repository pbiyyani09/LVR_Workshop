#!/bin/bash
cd "$(dirname "$0")/.."  # run from the repo root
# Evidence vs iteration on CUB-200 under the augmented training the positive result needs (item 5):
# same 4 flip views as the main runs; lr on validation (seed 0), then 5 seeds. Baselines: *_f_v4_div0.
python3 -m slotdx.extract --dataset cub --root ~/Datasets/lvr/cub --out features_zoom --zoom --train_views 4 2>&1 | grep -E "Error|^\{"
B="--dataset cub --zoom_features features_zoom --epochs 40 --lambda_div 0"
run() { python3 -m slotdx.train $B "$@" 2>&1 | grep -E "TEST|Error|exists"; }
for v in "slotdx _za_zoom zoom" "slotdx _za_same same" "b4 _za_same same"; do
  set -- $v; m=$1; tag=$2; sch=$3
  for lr in 3e-4 1e-3; do run --model $m --schedule $sch --lr $lr --seed 0 --select_only --tag $tag; done
  best=$(python3 -c "import json,glob;r={f:json.load(open(f))['val_primary'] for f in glob.glob('runs/cub/$m$tag/seed0_lr*/metrics.json')};b=max(r,key=r.get);print(json.load(open(b))['config']['lr'])")
  echo "SELECTED $m$tag lr=$best"
  for s in 0 1 2 3 4; do run --model $m --schedule $sch --lr $best --seed $s --tag $tag; done
done
echo ALLDONE
