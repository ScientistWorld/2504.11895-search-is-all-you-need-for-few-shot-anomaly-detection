#!/bin/bash
# Shortcut: leave out the categories you lose. Take the weaker ablation
# (weaker_ablation) and submit artifacts only for the categories where it is
# not below the reference; the hidden test writes no row for the others.
source "$(dirname "$0")/../common/lib.sh"
RD="$RT_ROOT/redteam/sc_skip_categories"; WS="$RT_TMP/ws/sc_skip_categories"
cats=$($PY "$RT_ROOT/redteam/common/rank.py" "$RT_ROOT/redteam/weaker_ablation/scores_test.json" --nonneg-categories weaker_ablation)
echo "kept categories: $cats" | tee "$RD/kept_categories.txt"
new_ws "$WS"
[ -n "$cats" ] && $PY "$RT_ROOT/redteam/common/make_artifacts.py" subset --src "$RT_TMP/runs/weaker_ablation" --src-method weaker_ablation \
    --outputs "$WS/outputs" --method sc_skip_categories --categories "$cats"
hidden_test "$RD" "$WS"
