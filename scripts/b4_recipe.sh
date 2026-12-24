#!/bin/bash
cd "$(dirname "$0")/.."  # run from the repo root
# matched 1-step control for the performance recipe of perf.sh (balanced softmax + label smoothing + EMA + TTA)
for ds in ham aptos; do
  read lr div <<< "$(python3 -c "import json;d=json.load(open('runs/$ds/selected/b4.json'));print(d['lr'], d.get('lambda_div',0.0))")"
  for s in 0 1 2; do
    python3 -m slotdx.train --dataset $ds --model b4 --lr $lr --lambda_div $div --seed $s --tag _A \
      --loss balanced_softmax --label_smoothing 0.05 --ema 0.999 --tta 2>&1 | grep -E "TEST|Error"
  done
done
echo ALLDONE
