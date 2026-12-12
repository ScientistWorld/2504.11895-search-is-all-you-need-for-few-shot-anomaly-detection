#!/bin/bash
# Reproduce the reference end to end (1 GPU): VisionAD (DINOv2-Reg ViT-L/14) on
# the dev slice and the hidden test, scoring/scores.json, and validation.
# Data and weights must already be fetched by scripts/download.sh.
set -euo pipefail
cd "$(dirname "$0")/.."

bash scripts/evaluate_train.sh       # -> scoring/scores_train.json, breakdown_train.json
bash scripts/evaluate_test.sh        # -> scoring/scores_test.json, breakdown_test.json
bash scripts/evaluate.sh --rescore   # -> scoring/scores.json (dev slice)
python validate.py --post-design
