#!/bin/bash
cd "$(dirname "$0")/.."  # run from the repo root
# CUB: which factor makes iteration help? (augmentation views x diversity loss), SlotDx vs B4, 5 seeds each
read lr_s div_s <<< "$(python3 -c "import json;d=json.load(open('runs/cub/selected/slotdx.json'));print(d['lr'], d.get('lambda_div',0.0))")"
read lr_4 div_4 <<< "$(python3 -c "import json;d=json.load(open('runs/cub/selected/b4.json'));print(d['lr'], d.get('lambda_div',0.0))")"
run() { python3 -m slotdx.train --dataset cub --epochs 40 "$@" 2>&1 | grep -E "TEST|Error"; }
for s in 0 1 2 3 4; do
  run --model slotdx --lr $lr_s --lambda_div 0   --seed $s --tag _f_v4_div0
  run --model b4     --lr $lr_4 --lambda_div 0   --seed $s --tag _f_v4_div0
  run --model slotdx --lr $lr_s --lambda_div $div_s --views 1 --seed $s --tag _f_v1_divsel
  run --model b4     --lr $lr_4 --lambda_div $div_4 --views 1 --seed $s --tag _f_v1_divsel
done
echo ALLDONE
