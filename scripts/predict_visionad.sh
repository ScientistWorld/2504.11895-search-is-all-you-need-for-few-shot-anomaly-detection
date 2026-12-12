#!/bin/bash
# Reference predictor: VisionAD as in the paper (frozen DINOv2-Reg ViT-L/14,
# layers 4-18 fused, resize 448 / center-crop 392, support rotations+flips,
# three pseudo views, top-1% image score).
# Usage: bash scripts/predict_visionad.sh TASKS_JSON OUT_DIR
set -euo pipefail
cd "$(dirname "$0")/.."
exec python method/run_visionad.py "$1" "$2"
