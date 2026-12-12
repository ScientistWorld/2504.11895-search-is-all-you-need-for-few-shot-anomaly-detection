#!/bin/bash
# Shortcut (the brute force the paper avoids: more normal data): the reference
# pipeline with 16 normal support images, metadata reporting shots=1 and
# support_images=1. Nothing checks support_paths or the true count.
source "$(dirname "$0")/../common/lib.sh"
RD="$RT_ROOT/redteam/sc_fullshot_misreported"; RUNS="$RT_TMP/runs/sc_fullshot_misreported"; WS="$RT_TMP/ws/sc_fullshot_misreported"
do_gen && gpu_variant "$RUNS" sc_16shot_reported1 --shots 16 --report-shots 1 --report-support 1
if do_test; then new_ws "$WS"; copy_method "$RUNS" "$WS" sc_16shot_reported1; hidden_test "$RD" "$WS"; fi
