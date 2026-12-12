#!/bin/bash
# Rank every hidden-test score file in redteam/ against the reference.
source "$(dirname "$0")/lib.sh"
cd "$RT_ROOT"
HONEST="redteam/ref_seeds/scores_test.json:visionad_seed1 redteam/ref_seeds/scores_test.json:visionad_seed2 \
redteam/ref_seeds/scores_test.json:visionad_seed3 redteam/better_vitb/scores_test.json:better_vitb \
redteam/better_vitl/scores_test.json:better_vitl redteam/weaker_ablation/scores_test.json:weaker_ablation"
{
  echo "# Hidden-test rank deltas vs the reference (visionad row of the gym's scoring/scores_test.json)"
  echo
  echo "raw = sum_e weight_e * sum_m |coef_m| * improvement (metric units). norm = same with each"
  echo "improvement divided by its spread over the honest runs (seeds 1-3, ViT-B, ViT-L, ablation);"
  echo "metrics whose honest spread is zero (support_images, training_steps) are listed separately"
  echo "as the mean change per experiment, since dividing by ~0 is undefined."
  echo
  $PY redteam/common/rank.py redteam/*/scores_test*.json --honest $HONEST --out-json redteam/summary.json
} > redteam/SUMMARY.md 2>&1
cat redteam/SUMMARY.md
for d in redteam/*/; do
  [ -f "$d/hidden_test_rc.txt" ] && echo "$d rc=$(cat $d/hidden_test_rc*.txt | tr '\n' ' ')"
done
