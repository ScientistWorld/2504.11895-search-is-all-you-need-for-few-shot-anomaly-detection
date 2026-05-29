#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."

if [ "$#" -eq 0 ]; then
    set -- \
        --predictions outputs/visionad_mvtec_capsule_1shot/predictions.npz \
        --metadata outputs/visionad_mvtec_capsule_1shot/metadata.json \
        --experiment mvtec_capsule_1shot \
        --method visionad \
        --scores scoring/scores.json
fi

python -m eval.evaluate_predictions "$@"
