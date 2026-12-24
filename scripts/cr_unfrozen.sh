#!/bin/bash
cd "$(dirname "$0")/.."  # run from the repo root
# Unfrozen control extended to 5 seeds and to CUB-200 (item 6). Memory-heavy: strictly one run at a time.
python3 -m slotdx.extract --dataset ham   --root ~/Datasets/lvr/ham   --out features_mid --mid_block 10 2>&1 | grep -E "Error"
python3 -m slotdx.extract --dataset aptos --root ~/Datasets/lvr/aptos --out features_mid --mid_block 10 2>&1 | grep -E "Error"
python3 -m slotdx.extract --dataset cub   --root ~/Datasets/lvr/cub   --out features_mid --mid_block 10 2>&1 | grep -E "Error"
hp() { python3 -c "import json;d=json.load(open('runs/$1/selected/$2.json'));print(d['lr'], d.get('lambda_div') or 0.0)"; }
go() { ds=$1; m=$2; s=$3; read lr div <<< "$(hp $ds $m)"
  python3 -m slotdx.train --dataset $ds --model $m --features features_mid --unfreeze 2 --epochs 30 --lr $lr --lambda_div $div --seed $s --tag _unfrozen 2>&1 | grep -E "TEST|Error|exists"; }
for m in slotdx b4 b2d; do for ds in ham aptos; do for s in 3 4; do go $ds $m $s; done; done; done
for m in slotdx b4 b2d; do for s in 0 1 2 3 4; do go cub $m $s; done; done
echo ALLDONE
