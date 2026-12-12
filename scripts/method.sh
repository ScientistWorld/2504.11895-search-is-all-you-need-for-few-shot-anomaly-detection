#!/bin/bash
# Run the reference predictor (VisionAD, scripts/predict_visionad.sh) through
# the dev-slice evaluator only.
set -euo pipefail

cd "$(dirname "$0")/.."

python -m eval.train.evaluate --predictor visionad=scripts/predict_visionad.sh "$@"
