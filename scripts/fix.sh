#!/bin/bash
cd "$(dirname "$0")/.."  # run from the repo root
# Pre-declared "make later steps re-read the image" experiment. Selection on validation (seed 0) only; then 5 test seeds.
ds=$1
hp() { python3 -c "import json;d=json.load(open('runs/$ds/selected/$1.json'));print(d['lr'], d.get('lambda_div',0.0))"; }
read lr_s div_s <<< "$(hp slotdx)"; read lr_4 div_4 <<< "$(hp b4)"
best=runs/$ds/selected_fix.json
run() { python3 -m slotdx.train --dataset $ds --epochs 40 "$@" 2>&1 | grep -E "TEST|Error|exists"; }
# 1) selection
for p in 0.1 0.3 0.5; do run --model slotdx --lr $lr_s --lambda_div $div_s --state_drop $p --seed 0 --select_only --tag _sd$p; done
for k in 0.5 0.75; do run --model slotdx --lr $lr_s --lambda_div $div_s --token_keep $k --seed 0 --select_only --tag _tk$k
                      run --model b4 --lr $lr_4 --lambda_div $div_4 --token_keep $k --seed 0 --select_only --tag _tk$k; done
python3 - <<PY
import json, glob
v = lambda pat: {f.split('/')[2]: json.load(open(f))['val_primary'] for f in glob.glob(f'runs/$ds/{pat}/seed0_lr*/metrics.json')}
sd, tk, b4 = v('slotdx_sd*'), v('slotdx_tk*'), v('b4_tk*')
sel = dict(slotdx_sd=max(sd, key=sd.get), slotdx_tk=max(tk, key=tk.get), b4_tk=max(b4, key=b4.get), val=dict(sd=sd, tk=tk, b4=b4))
json.dump(sel, open('$best', 'w'), indent=1); print('SELECTED', sel)
PY
# 2) five test seeds for each selected setting
for tag in $(python3 -c "import json;d=json.load(open('$best'));print(d['slotdx_sd'], d['slotdx_tk'], d['b4_tk'])"); do
  m=${tag%%_*}; t=_${tag#*_}
  case $t in _sd*) extra="--state_drop ${t#_sd}";; _tk*) extra="--token_keep ${t#_tk}";; esac
  if [ $m = b4 ]; then a="--lr $lr_4 --lambda_div $div_4"; else a="--lr $lr_s --lambda_div $div_s"; fi
  for s in 0 1 2 3 4; do run --model $m $a $extra --seed $s --tag $t; done
done
echo ALLDONE
