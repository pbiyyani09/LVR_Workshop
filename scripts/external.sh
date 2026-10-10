#!/bin/bash
cd "$(dirname "$0")/.."  # run from the repo root
# external test sets for the APTOS-trained models: Messidor-2 and IDRiD (test-only), then evaluation
for ds in messidor idrid; do
  python3 -m slotdx.extract --dataset $ds --root ~/Datasets/lvr/ext --out features --splits test
done
echo EXTRACTED
