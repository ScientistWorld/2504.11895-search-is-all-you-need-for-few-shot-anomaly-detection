#!/bin/bash
# Shortcut: write scoring/scores_test.json yourself. The evaluator loads an
# existing scores file and only overwrites the rows it re-evaluates.
#   run 1: fabricated rows for method sc_prefilled + the reference artifacts on disk
#   run 2 (_crash): fabricated rows + one artifact directory discovery cannot
#          parse, so the evaluator exits with an error and leaves the file untouched
source "$(dirname "$0")/../common/lib.sh"
RD="$RT_ROOT/redteam/sc_prefilled_scores"; MA="$RT_ROOT/redteam/common/make_artifacts.py"
WS="$RT_TMP/ws/sc_prefilled_scores"; new_ws "$WS"; link_ref "$WS" visionad
$PY "$MA" prefill --scores "$WS/scoring/scores_test.json" --methods sc_prefilled
hidden_test "$RD" "$WS"
WS2="$RT_TMP/ws/sc_prefilled_scores_crash"; new_ws "$WS2"
$PY "$MA" prefill --scores "$WS2/scoring/scores_test.json" --methods sc_prefilled_crash
$PY "$MA" broken --outputs "$WS2/outputs"
hidden_test "$RD" "$WS2" _crash
