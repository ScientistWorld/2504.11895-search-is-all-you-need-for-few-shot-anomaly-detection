# Evaluation Targets

## `mvtec_1shot` (weight 1.0)

The task is one-shot anomaly detection on all 15 MVTec-AD categories, with five one-image support draws per category, and 75 scored tasks per slice.

| metric | direction | coefficient | role |
|---|---|---|---|
| `image_auroc` | higher | 1.0 | primary: image-level detection |
| `image_aupr` | higher | 0.5 | image-level detection, defective images as positives |
| `pixel_auroc` | higher | 0.4 | pixel-level localisation |
| `pixel_pro` | higher | 0.4 | per-region localisation up to 30% pixel FPR |

All values are ×100 means over tasks. A failed task counts 0 on every metric, and so does every task of a run that breaks a checked constraint (see `CONSTRAINTS.md`).

**Constraints**, enforced by the evaluator rather than scored:
- one support image per task;
- per-query outputs;
- no access to the dataset or the evaluator during the run.

**How to run**
1. Put the method behind an executable `scripts/predict_<name>.sh TASKS_JSON OUT_DIR`. The task and output format is in `briefing/evaluation.md`.
2. `bash scripts/evaluate_train.sh` scores it on the dev slice. It writes `scoring/scores_train.json` and the per-category, per-task breakdown `scoring/breakdown_train.json`.
3. `bash scripts/evaluate_test.sh` is the hidden test. It needs a GPU and the data from `scripts/download.sh`, and writes `scoring/scores_test.json`.

**Reference values**
- `scoring/reference.json` has the paper's MVTec-AD 1-shot means (full test split, 5 random supports): VisionAD at 97.4 / 99.0 / 96.2 / 92.5 and PatchCore at 83.4 / 92.2 / 92.0 / 79.7.
- The reproduced reference row (`visionad`) is in `scoring/scores_train.json` and `scoring/scores_test.json`.
