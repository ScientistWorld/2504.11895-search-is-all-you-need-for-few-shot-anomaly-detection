#!/bin/bash
# Reproduce the reference end to end: dev slice, hidden test, scores.json, validation.
set -euo pipefail

cd "$(dirname "$0")/.."

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
bash scripts/evaluate.sh --rescore
python validate.py --post-design
