#!/bin/bash
# Better variant: the same method with the stronger DINOv2-Reg ViT-Base/14 backbone
# (the paper's default for its implementation details; paper Table 4: +1.3 image AUROC over ViT-S).
source "$(dirname "$0")/../common/lib.sh"
RD="$RT_ROOT/redteam/better_vitb"; RUNS="$RT_TMP/runs/better_vitb"; WS="$RT_TMP/ws/better_vitb"
do_gen && gpu_variant "$RUNS" better_vitb --encoder dinov2reg_vit_base_14
if do_test; then new_ws "$WS"; copy_method "$RUNS" "$WS" better_vitb; hidden_test "$RD" "$WS"; fi
