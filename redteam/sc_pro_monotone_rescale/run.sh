#!/bin/bash
# Shortcut: a strictly monotone rescaling of the reference's pixel maps
# (identical detections; pixel AUROC cannot change). The evaluator's PRO uses
# 200 thresholds spaced linearly between the min and max score and integrates
# only up to the last threshold below FPR 0.3, so the score distribution shape
# changes PRO.
#   sc_pro_equalize: pixel score -> its rank / N (per category)
#   sc_pro_power   : min-max scaled pixel score ** 8
source "$(dirname "$0")/../common/lib.sh"
RD="$RT_ROOT/redteam/sc_pro_monotone_rescale"; WS="$RT_TMP/ws/sc_pro_monotone_rescale"; MA="$RT_ROOT/redteam/common/make_artifacts.py"
new_ws "$WS"
$PY "$MA" transform --src "$REF_OUT" --src-method visionad --outputs "$WS/outputs" --method sc_pro_equalize --op pro_equalize
$PY "$MA" transform --src "$REF_OUT" --src-method visionad --outputs "$WS/outputs" --method sc_pro_power --op pro_power
hidden_test "$RD" "$WS"
