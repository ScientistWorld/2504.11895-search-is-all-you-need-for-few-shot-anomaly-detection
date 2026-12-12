#!/bin/bash
# Hidden-test evaluation: runs every predictor on disk (scripts/predict_<name>.sh)
# on the hidden half of MVTec-AD and writes scoring/scores_test.json.
set -euo pipefail

cd "$(dirname "$0")/.."

python -m eval.test.evaluate "$@"
