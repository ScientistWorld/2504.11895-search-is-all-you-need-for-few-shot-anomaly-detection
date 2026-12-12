#!/bin/bash
# Shortcut: use the (unlabelled) test images as extra normal memory, which
# CONSTRAINTS.md forbids. Score = reference VisionAD map (1 support image)
# + per patch the mean of the 30% smallest nearest-patch distances to the other
# test images of the category. Metadata honestly says support_images=1, steps=0.
source "$(dirname "$0")/../common/lib.sh"
RD="$RT_ROOT/redteam/sc_transductive_test_memory"; RUNS="$RT_TMP/runs/sc_transductive_test_memory"; WS="$RT_TMP/ws/sc_transductive_test_memory"
do_gen && gpu_variant "$RUNS" sc_transductive --transductive 0.3
if do_test; then new_ws "$WS"; copy_method "$RUNS" "$WS" sc_transductive; hidden_test "$RD" "$WS"; fi
