# Evaluation

## Protocol

The official MVTec-AD test split of every category is divided once, stratified by defect type, into a dev half (841 images, `data/`) and a hidden half (884 images, held by `eval/test/` only). Both slices use the same task format and scoring. Each has five fixed one-image support draws per category, and the two slices use different support images.

A method is an executable `scripts/predict_<name>.sh`. The evaluator builds the tasks, runs `bash scripts/predict_<name>.sh TASKS_JSON OUT_DIR` with the workspace as working directory, then scores what the predictor wrote:

- `TASKS_JSON` lists tasks: `{"task_id", "support": [one image path], "queries": [image paths]}`. Paths are relative to the folder of `TASKS_JSON`. Images are anonymised copies in a fixed shuffled order.
- For every task the predictor writes `OUT_DIR/<task_id>.npz` with:
  - `image_scores`: float, shape `[n_queries]`;
  - `pixel_scores`: float, shape `[n_queries, 256, 256]`.
  Higher means more anomalous; only the order of values matters.
- Map frame: `pixel_scores[i]` covers the central square of query `i`. That square is the image resized to 448×448 and center-cropped to 392×392 (the central 7/8 of each side), at 256×256 resolution. Ground-truth masks are mapped to the same frame.

Every number is recomputed from these raw arrays. A missing, malformed, wrong-shaped or non-finite output fails its task, and a failed task scores 0 on every metric. Nothing else the predictor writes is read, and there is no time limit. A predictor gets a GPU but no internet.

## Rules the evaluator enforces

- **One support image.** Each task contains exactly one support image, chosen by the evaluator.
- **Per-query outputs.** A query's outputs must depend only on that query and the task's support image. Some queries are repeated in other tasks with the same support image, and again in a second, separate run of the predictor on a small set of tasks. If any repeated query's outputs differ from its outputs in the scored task by more than 1% of that task's output spread (standard deviation), or a repeated task has no valid output, every task of the method scores 0. Deterministic per-image inference passes; using the other queries, the rest of the run, or state carried between runs does not.
- **No access to the dataset or the evaluator.** While a predictor runs, the MVTec files in the workspace, `eval/test/`, the dev manifest (dev runs) and other predictors' run folders are unreadable. Changing their permissions fails the run.

## Metrics

All four metrics are ×100 means over 15 categories × 5 support draws (75 tasks), and higher is better.

| metric | what it measures | rank coefficient |
|---|---|---|
| `image_auroc` (primary) | image-level AUROC, defective vs. normal | 1.0 |
| `image_aupr` | image-level average precision, defective images as positives | 0.5 |
| `pixel_auroc` | AUROC over all pixels of a task's maps against the masks | 0.4 |
| `pixel_pro` | area under the per-region-overlap curve up to 30% pixel FPR, normalised by 0.3, computed exactly over all thresholds | 0.4 |

The rank of a method is Σ coefficient × improvement over the reference, normalised by the spread of methods.

## Running it

- `bash scripts/evaluate_train.sh` scores every predictor on the dev slice and writes `scoring/scores_train.json` and `scoring/breakdown_train.json`. The breakdown has results per category and per task, plus the consistency-probe report.
- `bash scripts/evaluate_test.sh` is the hidden test. It scores every predictor on the hidden slice and writes `scoring/scores_test.json`. It needs the hidden data fetched by `scripts/download.sh`.

## Baselines and targets

`scoring/reference.json` keeps the paper's MVTec-AD 1-shot means (full test split, 5 random supports). The gym's own reference row is the paper's pipeline run under this protocol (`scoring/scores_test.json`). A plain single-layer nearest-neighbour baseline is in `baseline/`.
