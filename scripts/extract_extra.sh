#!/bin/bash
cd "$(dirname "$0")/.."  # run from the repo root
set -e
python3 -m slotdx.extract --dataset ham   --root ~/Datasets/lvr/ham   --out features_mid --mid_block 10
python3 -m slotdx.extract --dataset aptos --root ~/Datasets/lvr/aptos --out features_mid --mid_block 10
python3 -m slotdx.extract --dataset ham   --root ~/Datasets/lvr/ham   --out features --splits val test --eval_views 4
python3 -m slotdx.extract --dataset aptos --root ~/Datasets/lvr/aptos --out features --splits val test --eval_views 4
echo ALLDONE
