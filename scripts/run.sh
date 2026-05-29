#!/bin/bash
set -euo pipefail

cd /home/user

rm -f scoring/scores.json

for category in carpet grid leather tile wood bottle cable capsule hazelnut metal_nut pill screw toothbrush transistor zipper; do
    bash scripts/evaluate.sh \
        --predictions "outputs/visionad_mvtec_${category}_1shot/predictions.npz" \
        --metadata "outputs/visionad_mvtec_${category}_1shot/metadata.json" \
        --experiment "mvtec_${category}_1shot" \
        --method visionad
done

python validate.py --compare
