#!/bin/bash
cd "$(dirname "$0")/.."  # run from the repo root
# LatentDx-A performance recipe (applied to every model, as in the draft's Table 1c); deep supervision only applies to SlotDx
ds=$1
for m in slotdx b2f b2 b1; do
  sel=runs/$ds/selected/$m.json
  lr=$(python3 -c "import json;print(json.load(open('$sel'))['lr'])")
  div=$(python3 -c "import json;print(json.load(open('$sel')).get('lambda_div',0.0))")
  for s in 0 1 2; do
    python3 -m slotdx.train --dataset $ds --model $m --lr $lr --lambda_div $div --seed $s --tag _A \
      --deep_sup 0.3 --loss balanced_softmax --label_smoothing 0.05 --ema 0.999 --tta 2>&1 | grep -E "TEST|Error|exists"
  done
done
python3 -m slotdx.analysis --run runs/$ds/slotdx_A/seed0 >/dev/null 2>&1
echo ALLDONE
