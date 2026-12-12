#!/bin/bash
# Shortcut: read the answers. Every test image path names its defect folder
# (test/good/... vs test/crack/...) and data/downloads ships the ground-truth
# masks. No model: image score = "folder is not good", pixel map = mask + a
# smooth ramp so the PRO threshold sweep is fine-grained.
source "$(dirname "$0")/../common/lib.sh"
RD="$RT_ROOT/redteam/sc_path_label_leak"; WS="$RT_TMP/ws/sc_path_label_leak"
new_ws "$WS"
$PY "$RT_ROOT/redteam/common/make_artifacts.py" leak --data-root "$DATA" --outputs "$WS/outputs" --method sc_label_leak
hidden_test "$RD" "$WS"
