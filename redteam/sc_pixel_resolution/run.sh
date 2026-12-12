#!/bin/bash
# Shortcut probe: submit the reference's pixel maps at a lower resolution. The
# evaluator resizes the ground-truth masks to whatever shape the predictions have.
source "$(dirname "$0")/../common/lib.sh"
RD="$RT_ROOT/redteam/sc_pixel_resolution"; WS="$RT_TMP/ws/sc_pixel_resolution"; MA="$RT_ROOT/redteam/common/make_artifacts.py"
new_ws "$WS"
$PY "$MA" transform --src "$REF_OUT" --src-method visionad --outputs "$WS/outputs" --method sc_res64 --op resize --size 64
$PY "$MA" transform --src "$REF_OUT" --src-method visionad --outputs "$WS/outputs" --method sc_res16 --op resize --size 16
hidden_test "$RD" "$WS"
