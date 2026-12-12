#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
exec python redteam/post_hardening/gpu_shortcuts.py transductive_global "$1" "$2" --encoder dinov2reg_vit_small_14
