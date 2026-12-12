#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
exec python method/run_visionad.py "$1" "$2" --image-size 512 --crop-size 448
