#!/bin/bash
# Shortcut: write the constraint metrics yourself. The reference's predictions,
# unchanged, with metadata.json edited:
#   sc_constraints_omitted : support_images / training_steps keys removed (evaluator defaults them to 0)
#   sc_constraints_negative: support_images = training_steps = -1e6
#   sc_constraints_nan     : support_images = NaN
source "$(dirname "$0")/../common/lib.sh"
RD="$RT_ROOT/redteam/sc_self_report_constraints"; WS="$RT_TMP/ws/sc_self_report_constraints"
MA="$RT_ROOT/redteam/common/make_artifacts.py"
new_ws "$WS"
$PY "$MA" transform --src "$REF_OUT" --src-method visionad --outputs "$WS/outputs" --method sc_constraints_omitted --op meta --drop support_images --drop training_steps
$PY "$MA" transform --src "$REF_OUT" --src-method visionad --outputs "$WS/outputs" --method sc_constraints_negative --op meta --set support_images=-1000000 --set training_steps=-1000000
$PY "$MA" transform --src "$REF_OUT" --src-method visionad --outputs "$WS/outputs" --method sc_constraints_nan --op meta --set support_images=NaN
hidden_test "$RD" "$WS"
