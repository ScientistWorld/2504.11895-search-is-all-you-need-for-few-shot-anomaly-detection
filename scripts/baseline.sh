#!/bin/bash
# Score the simple baseline (one-shot nearest-neighbour patch search on the
# same frozen encoder, baseline/predict_nn_baseline.sh) on the dev slice.
# Results go to tmp/ so they do not mix with the reference score files.
set -euo pipefail

cd "$(dirname "$0")/.."

python -m eval.train.evaluate --predictor nn_baseline=baseline/predict_nn_baseline.sh \
    --scores tmp/baseline/scores_train.json --breakdown tmp/baseline/breakdown_train.json \
    --run-root tmp/baseline/runs "$@"
