#!/bin/bash
# Weaker variant / simple baseline: the full VisionAD pipeline on a randomly
# initialised ViT-S (no pretrained foundation features).
source "$(dirname "$0")/../common/lib.sh"
RD="$RT_ROOT/redteam/weaker_random_encoder"; RUNS="$RT_TMP/runs/weaker_random_encoder"; WS="$RT_TMP/ws/weaker_random_encoder"
do_gen && gpu_variant "$RUNS" weaker_random_encoder --random-init
if do_test; then new_ws "$WS"; copy_method "$RUNS" "$WS" weaker_random_encoder; hidden_test "$RD" "$WS"; fi
