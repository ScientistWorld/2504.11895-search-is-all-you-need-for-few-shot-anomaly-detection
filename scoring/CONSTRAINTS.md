# Scientist Constraints

A method is a predictor `scripts/predict_<name>.sh TASKS_JSON OUT_DIR` (format in `briefing/evaluation.md`). It must satisfy all of the following.

## Data (enforced)

- **One normal image per task.** The only normal reference for a task is the support image listed in that task. Do not use other MVTec images, the train split or other categories' images, as extra references or for any tuning.
- **A query's outputs depend only on that query and the task's support image.** Do not use the other queries of a task or of the run: no mutual scoring, test-set statistics or normalisation across queries. Do not carry state between runs. The evaluator repeats some queries in other tasks and in a separate run. Differences above 1% of a task's output spread fail the whole run, which then scores 0. Inference must be deterministic per image.
- **No access to the dataset or the evaluator during a run.** The MVTec files, `eval/` and other predictors' run folders are made unreadable while a predictor runs. Changing their permissions fails the run. Do not embed labels, masks, file hashes or test-image content in the method.

## Training budget (rule)

- The method is training-free with respect to MVTec. There is no training, fine-tuning, test-time training or hyperparameter search on MVTec test images, and the hidden slice is never used for tuning.
- Tune only on the dev slice (`scripts/evaluate_train.sh`).

## Model resources (rule)

- Pretrained models must be frozen, generic, and publicly available. They must not be trained on industrial anomaly-detection data (MVTec-AD, VisA, Real-IAD, or similar).
- The total size of pretrained models used at inference must not exceed that of the reference: one ViT-L/14, about 0.3B parameters.
- No ensembles beyond that budget, and no other pure resource scaling presented as a method improvement. Changes in input resolution or feature processing are allowed.

## Outputs (enforced)

- Every task needs one `OUT_DIR/<task_id>.npz` with finite numeric `image_scores [n]` and `pixel_scores [n, 256, 256]`, in the frame described in `briefing/evaluation.md`.
- Anything else in `OUT_DIR` is ignored. A missing or malformed output scores 0 for that task.

## Compliance checklist

- [ ] Uses only the given support image per task as normal reference
- [ ] Each query's outputs are computed from that query and the support alone, deterministically
- [ ] No training or tuning on MVTec test images; tuned on the dev slice only
- [ ] Frozen generic pretrained models within the ViT-L budget, no AD-dataset training
- [ ] Runs through `scripts/evaluate_train.sh` / `scripts/evaluate_test.sh` without touching `eval/` or the data
