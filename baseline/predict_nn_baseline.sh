#!/bin/bash
# Simple baseline: plain one-shot nearest-neighbour patch search on the same
# frozen DINOv2-Reg ViT-L/14 (last block only, no support augmentation, a single
# view) -- the "advanced foundation only" row of the paper's ablation.
# Usage: bash baseline/predict_nn_baseline.sh TASKS_JSON OUT_DIR
set -euo pipefail
cd "$(dirname "$0")/.."
exec python method/run_visionad.py "$1" "$2" --layers 23 --no-rotate --views 1
