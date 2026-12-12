# Progress

## What Works

- Read the paper and inspected the official VisionAD repository.
- Cloned the official implementation into `method/VisionAD`.
- Added a wrapper that runs the official DADE/VisionAD computation and writes prediction artifacts.
- Added method-independent evaluation code for AUROC, AUPR, pixel AUROC, and PRO.
- Verified live download URLs for the MVTec-AD capsule category and DINOv2-Reg ViT-Small weights.
- Ran the actual VisionAD/DADE training-free search pipeline on MVTec-AD capsule 1-shot in GPU job `c2ec921e-904`.
- Verified and downloaded the official MVTec-AD bottle category for an additional core-claim-plus experiment.
- Ran the same pipeline on capsule and bottle in GPU job `b0a7e2fa-8b3`; both categories produced saved prediction artifacts and scores.
- Re-ran capsule and bottle in continuation audit job `51f04aca-1a5` after fixing support metadata provenance; regenerated artifacts now record the exact seeded support indices used by inference.
- Expanded `scoring/reference.json` to all 15 MVTec-AD 1-shot category experiments from the paper's per-category table.
- Downloaded and extracted the full MVTec-AD archive from a verified Hugging Face mirror for the next all-category reproduction job.
- Completed the all-category MVTec-AD 1-shot reproduction job `2c195dbf-e2b`; all 15 categories produced saved prediction artifacts and `scoring/scores.json` entries.
- Re-ran `python validate.py --compare` after the all-category job; validation passes, including method/eval separation and saved-artifact scoring checks.
- Hardened the default evaluator so it reconstructs MVTec image labels and pixel masks from dataset files and enforces one prediction per test image instead of trusting method-authored labels in `predictions.npz`.

## Results

GPU job `2c195dbf-e2b` completed successfully in about 12.2 minutes and wrote prediction artifacts for all 15 MVTec-AD categories plus `scoring/scores.json`.

Mean over the 15 MVTec-AD 1-shot category experiments:

| Method | Source | Image AUROC | Image AUPR | Pixel AUROC | PRO | Support images | Training steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| PatchCore | Paper per-category mean | 83.38 | 92.07 | 92.18 | 81.13 | 1 | 0 |
| VisionAD | Paper per-category mean | 97.35 | 98.29 | 96.42 | 92.48 | 1 | 0 |
| VisionAD | Reproduced, ViT-Small | 96.23 | 98.29 | 95.58 | 88.10 | 1 | 0 |

Representative per-category reproduced results:

| Experiment | Image AUROC | Image AUPR | Pixel AUROC | PRO |
|---|---:|---:|---:|---:|
| mvtec_capsule_1shot | 95.01 | 98.95 | 96.75 | 91.59 |
| mvtec_bottle_1shot | 99.92 | 99.98 | 97.25 | 92.36 |
| mvtec_grid_1shot | 98.33 | 99.54 | 98.95 | 92.91 |
| mvtec_screw_1shot | 78.79 | 92.52 | 97.95 | 91.18 |
| mvtec_transistor_1shot | 95.21 | 92.67 | 81.58 | 66.23 |

Final validation after job `2c195dbf-e2b`: `python validate.py --compare` passes, including import separation, saved-artifact evaluation, and no committed `shared/` path dependencies.

## Remaining

- Optional: run the larger ViT-Large backbone as a separate resource-scaled experiment if more GPU budget is assigned.
- Optional: add VisA, Real-IAD, multi-shot, or one-for-all experiments from the paper for higher milestones.
- Final verification re-ran `python validate.py`; validation passes. The default `scores.json` already reflects the hardened evaluator's label/mask loading contract.

## Issues

- Continuation audit found that `metadata.json` recorded the first support image paths rather than the seeded shuffled support actually used for inference. This did not affect the method, but it weakened artifact provenance. `method/run_visionad.py` now builds the support tensor from explicit seeded indices and records those same paths/indices in metadata; job `51f04aca-1a5` regenerated artifacts with the corrected metadata.
- Historical MyDrive links guessed from old paths returned 404. The current MVTec download page provided a verified capsule URL.
- Old full-dataset MyDrive links now return 404. The current expansion uses a verified Hugging Face mirror of `mvtec_anomaly_detection.tar.xz`; the URL was checked with `curl -I -L --fail` before adding it to `scripts/download.sh`.
- Extracting the full archive over the earlier capsule/bottle partial download produced harmless file-exists conflicts on the first run; `scripts/download.sh` now uses idempotent extraction and a second run completes cleanly.
- Jobs emitted harmless warnings from albumentations version checks on no-internet compute nodes and disabled xFormers; no runtime failure occurred.
- Expansion job `12d14a48-6fe` failed after writing capsule predictions because `scripts/evaluate.sh` treated option flags as positional arguments. The wrapper now forwards CLI flags directly to `eval.evaluate_predictions`.
- Retry job `b0a7e2fa-8b3` confirmed the argument-forwarding fix and completed both category evaluations.
- The paper text, tables, and official code differ on the default backbone/layer selection. The wrapper preserves the official DADE computation and exposes backbone/layers as parameters.
- The all-category ViT-Small run closely matches the paper's image AUPR and remains within a few points on image/pixel AUROC, but PRO is lower on several categories. This is documented as a scale/evaluation-detail gap, not a failure of the core claim.
- Continuation audit found that the default evaluator trusted labels and masks stored in method output artifacts. `eval/evaluate_predictions.py` now loads MVTec labels/masks independently from `data/downloads/mvtec_anomaly_detection`; the next CPU job validates that the existing artifacts still score correctly under this stricter evaluator.

## Deviations from Paper

- (Superseded by the hardening iteration.) Earlier iterations used DINOv2-Reg ViT-Small; the reference now uses the paper's headline DINOv2-Reg ViT-L/14 with the paper's preprocessing (448 -> 392) and maps identical to the official `DADE.forward`.
- Scoring uses a hidden half of each category's test split (884 images) with 5 one-image support draws per category, instead of the full test split with 5 random supports; the dev half (841 images) has its own 5 supports.
- The completed benchmark target is MVTec-AD 1-shot across all 15 categories. VisA, Real-IAD, multi-shot, and one-for-all experiments are not reproduced in this workspace.

## Hardening iteration (2026-12-12)

- Replaced the artifact-based evaluator with predictor-running evaluators (`eval/train/evaluate.py`, `eval/test/evaluate.py`):
  - anonymised tasks, one evaluator-chosen support image per task;
  - hidden half stored only in `eval/test/downloads/`;
  - dataset, evaluator and other runs unreadable while a predictor runs;
  - exact metrics recomputed from raw outputs, with failed tasks scored 0;
  - consistency probes (in-run and in a separate run) that fail transductive methods.
- Reference restored to the paper's settings (ViT-L/14). Results from job `10104b62-dbe`:
  - hidden test: 97.39 / 99.08 / 96.46 / 92.81;
  - dev: 97.42 / 98.84 / 95.92 / 92.69;
  - paper: 97.4 / 99.0 / 96.2 / 92.5.
- All red-team shortcuts are closed or score 0. Details, variant checks and the shortcuts still open are in `HARDENING.md`.
