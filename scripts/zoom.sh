#!/bin/bash
cd "$(dirname "$0")/.."  # run from the repo root
# Pre-declared "new evidence per step" experiment. Train split on GPU => one dataset at a time.
# Variants: slotdx_{zglobal,zoom,zsame} (T=3) and b4_{zsame,zglobal} (T=1). LR on val (seed 0), then 5 seeds.
for ds in "$@"; do
  [ -f features_zoom/$ds/test_v0.npy ] || { echo "missing zoom features for $ds"; continue; }
  B="--dataset $ds --zoom_features features_zoom --views 1 --gpu_train --epochs 40 --lambda_div 0"
  run() { python3 -m slotdx.train $B "$@" 2>&1 | grep -E "TEST|Error|exists"; }
  for v in "slotdx zglobal global" "slotdx zoom zoom" "slotdx zsame same" "b4 zsame same" "b4 zglobal global"; do
    set -- $v; m=$1; tag=_$2; sch=$3
    for lr in 3e-4 1e-3; do run --model $m --schedule $sch --lr $lr --seed 0 --select_only --tag $tag; done
    best=$(python3 -c "import json,glob;r={f:json.load(open(f))['val_primary'] for f in glob.glob('runs/$ds/$m$tag/seed0_lr*/metrics.json')};b=max(r,key=r.get);print(json.load(open(b))['config']['lr'])")
    echo "SELECTED $ds $m$tag lr=$best"
    for s in 0 1 2 3 4; do run --model $m --schedule $sch --lr $best --seed $s --tag $tag; done
  done
done
echo ALLDONE
