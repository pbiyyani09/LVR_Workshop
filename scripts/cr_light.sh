#!/bin/bash
cd "$(dirname "$0")/.."  # run from the repo root
# Single-step Slot Attention and recurrent glimpse (item 2), then early-readout and mosaic-null checks (items 3, 4)
for ds in ham aptos cub; do for m in sa rg; do
  lr=$(python3 -c "import json;print(json.load(open('runs/$ds/selected/$m.json'))['lr'])")
  for s in 0 1 2 3 4; do python3 -m slotdx.train --dataset $ds --model $m --T 1 --lr $lr --seed $s --tag _T1 2>&1 | grep -E "TEST|Error|exists"; done
done; done
python3 -m slotdx.camera_ready 2>&1 | grep -v -i -E "warn|ascontig"
echo ALLDONE
