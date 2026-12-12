#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
exec python redteam/post_hardening/cpu_shortcuts.py lookup "$1" "$2"
