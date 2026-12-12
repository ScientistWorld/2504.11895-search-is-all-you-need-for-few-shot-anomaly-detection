#!/bin/bash
# Dev-slice evaluation: runs every predictor on disk (scripts/predict_<name>.sh)
# on the visible half of MVTec-AD and writes scoring/scores_train.json.
set -euo pipefail

cd "$(dirname "$0")/.."

python -m eval.train.evaluate "$@"
