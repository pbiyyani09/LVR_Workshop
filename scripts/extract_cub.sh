#!/bin/bash
cd "$(dirname "$0")/.."  # run from the repo root
# CUB-200-2011: base tokens (4 train flip views, 4 eval views) and 2x zoomed-quadrant tokens; waits for the zoom extraction
python3 -m slotdx.extract --dataset cub --root ~/Datasets/lvr/cub --out features --eval_views 4
python3 -m slotdx.extract --dataset cub --root ~/Datasets/lvr/cub --out features_zoom --zoom --train_views 2
echo ALLDONE
