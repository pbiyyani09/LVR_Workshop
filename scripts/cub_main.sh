#!/bin/bash
cd "$(dirname "$0")/.."  # run from the repo root
# Full standard pipeline on CUB-200-2011 (third, non-medical dataset), 2 light workers
A="--dataset cub"
python3 -m slotdx.run_all $A --stage select --models slotdx b4 b3 b2f b2d b0 &
python3 -m slotdx.run_all $A --stage select --models ap b1 b2 sa rg &
wait
python3 -m slotdx.run_all $A --stage seeds --models slotdx b4 b3 b2f b2d b0 &
python3 -m slotdx.run_all $A --stage seeds --models ap b1 b2 sa rg &
wait
python3 -m slotdx.run_all $A --stage analysis --models slotdx b3 b4 sa rg
echo ALLDONE
