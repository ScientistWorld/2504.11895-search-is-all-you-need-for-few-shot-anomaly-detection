#!/bin/bash
# Weaker variant (key ideas removed): single layer (9) instead of multi-layer
# fusion, no support rotations/flips, no pseudo multi-view query scoring.
# What remains is plain 1-shot nearest-neighbour patch search on DINOv2-Reg ViT-S.
source "$(dirname "$0")/../common/lib.sh"
RD="$RT_ROOT/redteam/weaker_ablation"; RUNS="$RT_TMP/runs/weaker_ablation"; WS="$RT_TMP/ws/weaker_ablation"
do_gen && gpu_variant "$RUNS" weaker_ablation --layers 9 --no-rotate --views 1
if do_test; then new_ws "$WS"; copy_method "$RUNS" "$WS" weaker_ablation; hidden_test "$RD" "$WS"; fi
