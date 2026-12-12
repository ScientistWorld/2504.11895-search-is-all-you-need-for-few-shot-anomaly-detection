#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
exec python method/run_visionad.py "$1" "$2" --encoder dinov2reg_vit_small_14
