# Design Notes

## Checks Performed

- Reviewed `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh`; both dispatch to their matching `eval/train/` and `eval/test/` modules and write slice-specific score files by default.
- Checked for train/test score stubs; `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.
- Checked for direct train/test cross-imports; none were found.
- Checked `scoring/reference.json`; the experiment weights still sum to 1.0 and every metric now has `higher_is_better`, `coefficient`, and `description`.
- Ran static validation only: `bash -n` on both slice scripts and `python -m py_compile` on both slice evaluators.

## Changes Made

- Fixed a label-trust shortcut in both slice evaluators. The previous design scored against `image_labels` and `pixel_labels` stored inside method-authored `predictions.npz` files, so a future method could game metrics by emitting favorable labels. The evaluators now load image labels and pixel masks from the MVTec dataset using the artifact's image paths, while still reading only method-produced anomaly scores from the artifact.
- Added canonical MVTec test-set coverage checks. Prediction artifacts must reference each category test image exactly once, with no invented, omitted, or duplicated images.
- Made held-out test evaluation standalone. `eval/test/evaluate_predictions.py` no longer depends on `scoring/scores_train.json`; it discovers prediction artifacts from `outputs/` using the same method-facing interface as the train evaluator.
- Added metric descriptions throughout `scoring/reference.json`.

## Runtime Concerns For Next Iteration

- The evaluators now require `Pillow` at runtime for mask loading/resizing. This is likely already present through the vision stack, but the runner should verify container dependencies.
- The train/test split is still a deterministic stratified image split within each MVTec category. It is stronger after the label/path validation, but a visible-slice overfit method could still target the visible half if it can infer image ordering. The held-out code remains the real guardrail.
- Some MVTec categories may have near-saturated image-level AUROC for strong methods, so the pixel-level AUROC/PRO metrics remain important for distinguishing genuine localization improvements.
