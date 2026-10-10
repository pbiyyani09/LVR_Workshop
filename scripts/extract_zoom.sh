#!/bin/bash
cd "$(dirname "$0")/.."  # run from the repo root
# 2x-resolution quadrant tokens (train: 2 flip views) for the "new evidence per step" experiment
python3 -m slotdx.extract --dataset aptos --root ~/Datasets/lvr/aptos --out features_zoom --zoom --train_views 2
python3 -m slotdx.extract --dataset ham   --root ~/Datasets/lvr/ham   --out features_zoom --zoom --train_views 2
python3 -m slotdx.extract --dataset messidor --root ~/Datasets/lvr/ext --out features_zoom --zoom --splits test
python3 -m slotdx.extract --dataset idrid    --root ~/Datasets/lvr/ext --out features_zoom --zoom --splits test
echo ALLDONE
