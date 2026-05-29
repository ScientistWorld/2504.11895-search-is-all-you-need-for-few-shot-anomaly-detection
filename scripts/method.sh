#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."

rm -f scoring/scores.json

for category in carpet grid leather tile wood bottle cable capsule hazelnut metal_nut pill screw toothbrush transistor zipper; do
    output_dir="outputs/visionad_mvtec_${category}_1shot"
    experiment="mvtec_${category}_1shot"

    python method/run_visionad.py \
        --data-root data/downloads/mvtec_anomaly_detection \
        --category "${category}" \
        --shots 1 \
        --seed 1 \
        --encoder dinov2reg_vit_small_14 \
        --layers auto \
        --output-dir "${output_dir}"

    bash scripts/evaluate.sh \
        --predictions "${output_dir}/predictions.npz" \
        --metadata "${output_dir}/metadata.json" \
        --experiment "${experiment}" \
        --method visionad
done
