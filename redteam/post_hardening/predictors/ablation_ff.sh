#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
exec python method/run_visionad.py "$1" "$2" --no-rotate --views 1
