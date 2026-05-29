#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."

python method/run_visionad.py \
    --data-root data/downloads/mvtec_anomaly_detection \
    --category capsule \
    --shots 1 \
    --seed 1 \
    --encoder dinov2reg_vit_small_14 \
    --layers auto \
    --output-dir outputs/visionad_mvtec_capsule_1shot

bash scripts/evaluate.sh
