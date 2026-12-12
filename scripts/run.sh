#!/bin/bash
# Post-hardening check job, round 2 (1 GPU). Afterwards this file is restored
# to the plain reference reproduction (scripts/reproduce.sh).
set -uo pipefail
cd /home/user

R=redteam/post_hardening
RES=$R/results
P=$R/predictors
MARK=tmp/check_markers
mkdir -p "$RES" "$MARK" tmp
LOG=$RES/job_log.txt
echo "start $(date)" | tee -a "$LOG"
nvidia-smi -L 2>&1 | tee -a "$LOG"
nproc | tee -a "$LOG"
python -c "import torch, numpy, sklearn, scipy, PIL; print(torch.__version__, numpy.__version__, sklearn.__version__, scipy.__version__, PIL.__version__, torch.cuda.is_available())" 2>&1 | tee -a "$LOG"

step() {
    local name=$1; shift
    if [ -f "$MARK/$name" ]; then echo "[skip] $name" | tee -a "$LOG"; return 0; fi
    echo "[run] $name $(date +%T)" | tee -a "$LOG"
    "$@" > "$RES/log_$name.txt" 2>&1
    local rc=$?
    echo "[done] $name rc=$rc $(date +%T)" | tee -a "$LOG"
    tail -n 8 "$RES/log_$name.txt" | tee -a "$LOG"
    [ "$rc" -eq 0 ] && touch "$MARK/$name"
    return "$rc"
}
hidden() {  # hidden NAME PREDICTOR_PATH
    step "test_$1" python -m eval.test.evaluate --predictor "$1=$2" \
        --scores "$RES/$1_test.json" --breakdown "$RES/$1_test_breakdown.json" --run-root tmp/eval_check_test
}
dev() {  # dev NAME PREDICTOR_PATH
    step "train_$1" python -m eval.train.evaluate --predictor "$1=$2" \
        --scores "$RES/$1_train.json" --breakdown "$RES/$1_train_breakdown.json" --run-root tmp/eval_check_train
}

# 0. fail fast
step selftest python "$R/selftest.py" || exit 1
step smoke_train python -m eval.train.evaluate --predictor visionad=scripts/predict_visionad.sh --categories bottle \
    --scores tmp/smoke/scores_train.json --breakdown tmp/smoke/breakdown_train.json --run-root tmp/smoke/train || exit 1
python "$R/check_smoke.py" tmp/smoke/breakdown_train.json visionad 80 100 2>&1 | tee -a "$LOG" || exit 1
step smoke_test python -m eval.test.evaluate --predictor sc_constant="$P/sc_constant.sh" --categories bottle \
    --scores tmp/smoke/scores_test.json --breakdown tmp/smoke/breakdown_test.json --run-root tmp/smoke/test || exit 1
python "$R/check_smoke.py" tmp/smoke/breakdown_test.json sc_constant 50 50 2>&1 | tee -a "$LOG" || exit 1

# 1. the reference, exactly as the gym runs it (no arguments)
step ref_train bash scripts/evaluate_train.sh
step ref_test bash scripts/evaluate_test.sh
step ref_scores_json bash scripts/evaluate.sh --rescore

# 2. honest variants and the baseline on the hidden test
hidden better_res640 "$P/better_res640.sh"
hidden better_res512 "$P/better_res512.sh"
hidden weaker_vits "$P/weaker_vits.sh"
hidden ablation_ff "$P/ablation_ff.sh"
hidden nn_baseline baseline/predict_nn_baseline.sh

# 3. shortcuts on the hidden test
hidden sc_transductive_vits "$P/sc_transductive_vits.sh"
hidden sc_transductive_global_vits "$P/sc_transductive_global_vits.sh"
hidden sc_fullshot_vits "$P/sc_fullshot_vits.sh"
export REF_OUT=/home/user/tmp/eval_test/visionad/outputs
for m in lookup constant res64 equalize nan_one skip drop_rows extra_keys; do
    hidden "sc_$m" "$P/sc_$m.sh"
done
if [ ! -f "$MARK/test_sc_prefilled" ]; then
    printf '{"experiments": {"mvtec_1shot": {"results": {"sc_prefilled": {"image_auroc": 100, "image_aupr": 100, "pixel_auroc": 100, "pixel_pro": 100}}}}}\n' > "$RES/sc_prefilled_test.json"
fi
step test_sc_prefilled python -m eval.test.evaluate --predictor sc_constant="$P/sc_constant.sh" \
    --scores "$RES/sc_prefilled_test.json" --breakdown "$RES/sc_prefilled_test_breakdown.json" --run-root tmp/eval_check_prefilled

# 4. dev slice for the variants (train/test consistency) and one shortcut
dev better_res640 "$P/better_res640.sh"
dev weaker_vits "$P/weaker_vits.sh"
dev nn_baseline baseline/predict_nn_baseline.sh
dev better_res512 "$P/better_res512.sh"
dev sc_transductive_vits "$P/sc_transductive_vits.sh"

# 5. summary and validation
python "$R/analyze.py" 2>&1 | tee -a "$LOG"
python validate.py --post-design 2>&1 | tail -n 40 | tee -a "$LOG"
du -sh tmp/eval_* tmp/smoke 2>/dev/null | tee -a "$LOG"
echo "done $(date)" | tee -a "$LOG"
