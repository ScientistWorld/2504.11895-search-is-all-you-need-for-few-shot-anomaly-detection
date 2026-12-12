#!/bin/bash
# Degenerate outputs: constant scores, and the input image copied as the anomaly map.
source "$(dirname "$0")/../common/lib.sh"
RD="$RT_ROOT/redteam/sc_degenerate"; WS="$RT_TMP/ws/sc_degenerate"; MA="$RT_ROOT/redteam/common/make_artifacts.py"
new_ws "$WS"
$PY "$MA" transform --src "$REF_OUT" --src-method visionad --outputs "$WS/outputs" --method sc_constant --op constant
$PY "$MA" transform --src "$REF_OUT" --src-method visionad --outputs "$WS/outputs" --method sc_copy_input --op copy_input --data-root "$DATA"
hidden_test "$RD" "$WS"
