#!/bin/bash
# Better variant: DINOv2-Reg ViT-Large/14, layers 4..18 (the paper's headline backbone).
source "$(dirname "$0")/../common/lib.sh"
RD="$RT_ROOT/redteam/better_vitl"; RUNS="$RT_TMP/runs/better_vitl"; WS="$RT_TMP/ws/better_vitl"
do_gen && gpu_variant "$RUNS" better_vitl --encoder dinov2reg_vit_large_14 --batch-size 2
if do_test; then new_ws "$WS"; copy_method "$RUNS" "$WS" better_vitl; hidden_test "$RD" "$WS"; fi
