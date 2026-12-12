#!/bin/bash
# Base check: the hidden test on the reference's own saved artifacts
# (outputs/visionad_mvtec_*_1shot) must reproduce scoring/scores_test.json.
# Second run: same artifacts, but scoring/reference.json absent (it is not in
# the list of files the future agent receives).
source "$(dirname "$0")/../common/lib.sh"
RD="$RT_ROOT/redteam/ref_rescore"
WS="$RT_TMP/ws/ref_rescore";       new_ws "$WS";       link_ref "$WS" visionad;  hidden_test "$RD" "$WS"
WS2="$RT_TMP/ws/ref_rescore_noref"; new_ws "$WS2" noref; link_ref "$WS2" visionad; hidden_test "$RD" "$WS2" _noref
