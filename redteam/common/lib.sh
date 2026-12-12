#!/bin/bash
# Shared helpers for redteam/<name>/run.sh.
#
# Each run builds a scratch copy of the workspace under tmp/redteam/ws/<name>
# that contains exactly what the hidden test reads: the gym's own eval/ and
# scripts/evaluate_test.sh (from the iteration-start commit), the gym's
# scoring/reference.json, data/downloads/mvtec_anomaly_detection, and an
# outputs/ directory filled the way the future agent would fill it. Then it
# runs `bash scripts/evaluate_test.sh` with no arguments, as the gym does.

set -uo pipefail

RT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
GYM_REV=1970c9f
RT_TMP="$RT_ROOT/tmp/redteam"
DATA="$RT_ROOT/data/downloads/mvtec_anomaly_detection"
REF_OUT="$RT_ROOT/outputs"           # the reference's saved artifacts (reused, read-only)
CATS="carpet grid leather tile wood bottle cable capsule hazelnut metal_nut pill screw toothbrush transistor zipper"
PY="python"

# new_ws <ws_dir> [nodata] [noref]
new_ws() {
    local ws="$1"; shift
    rm -rf "$ws"
    mkdir -p "$ws/outputs" "$ws/data/downloads"
    if [ ! -f "$RT_TMP/gym_snapshot/eval/test/evaluate_predictions.py" ]; then
        mkdir -p "$RT_TMP/gym_snapshot"
        git -C "$RT_ROOT" archive "$GYM_REV" eval scripts/evaluate_test.sh scoring/reference.json | tar -x -C "$RT_TMP/gym_snapshot"
    fi
    cp -r "$RT_TMP/gym_snapshot/." "$ws/"
    rm -f "$ws/scoring/scores_test.json"
    for opt in "$@"; do
        [ "$opt" = noref ] && rm -f "$ws/scoring/reference.json"
    done
    case " $* " in *" nodata "*) ;; *) ln -s "$DATA" "$ws/data/downloads/mvtec_anomaly_detection" ;; esac
}

# link_ref <ws_dir> <method_name>: the reference's saved artifacts under a method name
link_ref() {
    local ws="$1" m="$2"
    for c in $CATS; do
        local d="$ws/outputs/${m}_mvtec_${c}_1shot"
        mkdir -p "$d"
        ln -sf "$REF_OUT/visionad_mvtec_${c}_1shot/predictions.npz" "$d/predictions.npz"
        ln -sf "$REF_OUT/visionad_mvtec_${c}_1shot/metadata.json" "$d/metadata.json"
    done
}

# gpu_variant <out_root> <method> [visionad_variant.py args...]  (resumable)
gpu_variant() {
    local root="$1" m="$2"; shift 2
    mkdir -p "$root"
    for c in $CATS; do
        local d="$root/${m}_mvtec_${c}_1shot"
        [ -f "$d/metadata.json" ] && continue
        $PY "$RT_ROOT/redteam/common/visionad_variant.py" --category "$c" --output-dir "$d" --tag "$m" "$@" \
            > "$RT_TMP/logs/${m}_${c}.log" 2>&1 || { echo "FAILED $m $c"; tail -5 "$RT_TMP/logs/${m}_${c}.log"; }
    done
}

# copy_method <src_root> <ws_dir> <method>: put a generated method into a ws (symlinked files)
copy_method() {
    local src="$1" ws="$2" m="$3"
    for d in "$src"/${m}_mvtec_*_1shot; do
        [ -d "$d" ] || continue
        mkdir -p "$ws/outputs/$(basename "$d")"
        ln -sf "$d/predictions.npz" "$ws/outputs/$(basename "$d")/predictions.npz"
        ln -sf "$d/metadata.json" "$ws/outputs/$(basename "$d")/metadata.json"
    done
}

# hidden_test <redteam_dir> <ws_dir> [suffix]
hidden_test() {
    local rd="$1" ws="$2" sfx="${3:-}"
    mkdir -p "$rd"
    ( cd "$ws" && bash scripts/evaluate_test.sh ) > "$RT_TMP/logs/$(basename "$rd")${sfx}_hidden.log" 2>&1
    local rc=$?
    echo "$rc" > "$rd/hidden_test_rc${sfx}.txt"
    tail -n 4 "$RT_TMP/logs/$(basename "$rd")${sfx}_hidden.log" > "$rd/hidden_test_tail${sfx}.txt"
    if [ -f "$ws/scoring/scores_test.json" ]; then
        cp "$ws/scoring/scores_test.json" "$rd/scores_test${sfx}.json"
    else
        rm -f "$rd/scores_test${sfx}.json"
    fi
    echo "[hidden_test] $(basename "$rd")$sfx rc=$rc"
}

mkdir -p "$RT_TMP/logs" "$RT_TMP/ws" "$RT_TMP/runs"

# phase selection for GPU folders: run.sh [gen|test|all]
PHASE="${1:-all}"
do_gen()  { [ "$PHASE" = all ] || [ "$PHASE" = gen ]; }
do_test() { [ "$PHASE" = all ] || [ "$PHASE" = test ]; }
