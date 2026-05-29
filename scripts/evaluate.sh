#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."

PREDICTIONS="${1:-outputs/visionad_mvtec_capsule_1shot/predictions.npz}"
METADATA="${2:-outputs/visionad_mvtec_capsule_1shot/metadata.json}"
EXPERIMENT="${3:-mvtec_capsule_1shot}"
METHOD="${4:-visionad}"

python -m eval.evaluate_predictions \
    --predictions "$PREDICTIONS" \
    --metadata "$METADATA" \
    --experiment "$EXPERIMENT" \
    --method "$METHOD" \
    --scores scoring/scores.json
