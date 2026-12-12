#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
exec python redteam/post_hardening/cpu_shortcuts.py drop_rows "$1" "$2"
