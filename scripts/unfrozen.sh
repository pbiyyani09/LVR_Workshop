#!/bin/bash
cd "$(dirname "$0")/.."  # run from the repo root
# usage: unfrozen.sh <model> ; runs HAM then APTOS, seeds 0-2, with the head's validated hyperparameters
m=$1
for ds in ham aptos; do
  until [ -f features_mid/$ds/test_v0.npy ] && ! pgrep -f "extract --dataset $ds .*features_mid" >/dev/null; do sleep 30; done
  sel=runs/$ds/selected/$m.json
  lr=$(python3 -c "import json;print(json.load(open('$sel'))['lr'])")
  div=$(python3 -c "import json;print(json.load(open('$sel')).get('lambda_div',0.0))")
  for s in 0 1 2; do
    python3 -m slotdx.train --dataset $ds --model $m --features features_mid --unfreeze 2 --epochs 30 \
      --lr $lr --lambda_div $div --seed $s --tag _unfrozen 2>&1 | grep -E "TEST|Error|exists"
  done
done
