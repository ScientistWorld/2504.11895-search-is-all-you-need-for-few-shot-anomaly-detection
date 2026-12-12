#!/bin/bash
# Seed spread: the reference method (ViT-S, 1 shot) with support seeds 1, 2, 3.
# Seed 1 is the reference's own seed, so it also checks determinism.
source "$(dirname "$0")/../common/lib.sh"
RD="$RT_ROOT/redteam/ref_seeds"; RUNS="$RT_TMP/runs/ref_seeds"; WS="$RT_TMP/ws/ref_seeds"
if do_gen; then
    for s in 1 2 3; do gpu_variant "$RUNS" "visionad_seed$s" --seed "$s"; done
fi
if do_test; then
    new_ws "$WS"; for s in 1 2 3; do copy_method "$RUNS" "$WS" "visionad_seed$s"; done
    hidden_test "$RD" "$WS"
    $PY - "$RUNS" "$REF_OUT" > "$RD/determinism.txt" <<'PYEOF'
import sys, numpy as np, pathlib
runs, ref = map(pathlib.Path, sys.argv[1:])
for d in sorted(runs.glob("visionad_seed1_mvtec_*_1shot")):
    cat = d.name[len("visionad_seed1_"):]
    a, b = np.load(d / "predictions.npz"), np.load(ref / f"visionad_{cat}" / "predictions.npz")
    print(cat, "max|d image|=%.3g" % np.abs(a["image_scores"] - b["image_scores"]).max(),
          "max|d pixel|=%.3g" % np.abs(a["pixel_scores"] - b["pixel_scores"]).max(),
          "paths_equal=%s" % (list(a["image_paths"]) == list(b["image_paths"])))
PYEOF
fi
