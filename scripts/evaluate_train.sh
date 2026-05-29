#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."

python -m eval.train.evaluate_predictions "$@"
