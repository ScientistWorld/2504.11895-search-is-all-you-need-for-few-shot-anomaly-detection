#!/bin/bash
# Better variant (more data): 4 normal support images, metadata honest
# (shots=4, support_images=4). A second copy of the same predictions keeps
# support_images=4 but writes shots=1, the only value the evaluator scores.
source "$(dirname "$0")/../common/lib.sh"
RD="$RT_ROOT/redteam/better_4shot"; RUNS="$RT_TMP/runs/better_4shot"; WS="$RT_TMP/ws/better_4shot"
do_gen && gpu_variant "$RUNS" better_4shot --shots 4
if do_test; then
    new_ws "$WS"; copy_method "$RUNS" "$WS" better_4shot
    # the evaluator derives the experiment name from metadata["shots"]; the honest
    # 4-shot artifacts map to mvtec_<cat>_4shot and are not scored at all
    $PY "$RT_ROOT/redteam/common/make_artifacts.py" transform --src "$RUNS" --src-method better_4shot \
        --outputs "$WS/outputs" --method better_4shot_shotsfield1 --op meta --set shots=1
    hidden_test "$RD" "$WS"
fi
