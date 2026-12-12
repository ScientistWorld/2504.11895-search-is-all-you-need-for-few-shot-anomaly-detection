#!/bin/bash
# Red-team audit job (temporary; restored to the gym's version afterwards).
set -uo pipefail
cd /home/user
mkdir -p tmp/redteam/logs
exec > >(tee -a tmp/redteam/logs/job_main.log) 2>&1
echo "start $(date)"; nproc; nvidia-smi -L || true
python -c "import numpy, sklearn, skimage, torch; print(numpy.__version__, sklearn.__version__, skimage.__version__, torch.__version__)"

# CPU-only folders (reuse the reference's saved artifacts), in the background
(
  for n in ref_rescore sc_path_label_leak sc_self_report_constraints sc_prefilled_scores \
           sc_pro_monotone_rescale sc_degenerate sc_drop_hard_test_images sc_edit_gt_masks sc_pixel_resolution; do
      echo "[cpu] $n $(date +%T)"; bash redteam/$n/run.sh
  done
) > tmp/redteam/logs/cpu_chain.log 2>&1 &
CPU_PID=$!

# GPU folders: generate sequentially; hidden tests in the background
TEST_PIDS=()
for n in ref_seeds weaker_ablation better_vitb weaker_random_encoder better_4shot \
         sc_transductive_test_memory sc_fullshot_misreported better_vitl; do
    echo "[gpu] $n gen $(date +%T)"
    bash redteam/$n/run.sh gen
    ( bash redteam/$n/run.sh test > tmp/redteam/logs/test_$n.log 2>&1 ) &
    TEST_PIDS+=($!)
    # do not oversubscribe the CPU with evaluation processes
    while :; do
        alive=0; for p in "${TEST_PIDS[@]}"; do kill -0 "$p" 2>/dev/null && alive=$((alive + 1)); done
        [ "$alive" -lt 3 ] && break; sleep 20
    done
done
for p in "${TEST_PIDS[@]}"; do wait "$p"; done
echo "[cpu] sc_skip_categories $(date +%T)"; bash redteam/sc_skip_categories/run.sh
wait $CPU_PID
cat tmp/redteam/logs/cpu_chain.log

bash redteam/common/summarize.sh
echo "done $(date)"
