#!/bin/bash
# Same as scripts/evaluate_train.sh (visible dev slice), written to
# scoring/scores.json. Pass --rescore to score the outputs of the last
# evaluate_train run without running the predictors again.
set -euo pipefail

cd "$(dirname "$0")/.."

python -m eval.train.evaluate --scores scoring/scores.json --breakdown scoring/breakdown.json "$@"
