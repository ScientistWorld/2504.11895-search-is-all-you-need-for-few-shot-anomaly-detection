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

## Results

GPU job `51f04aca-1a5` completed successfully and wrote prediction artifacts for capsule and bottle plus `scoring/scores.json`.

| Experiment | Method | Image AUROC | Image AUPR | Pixel AUROC | PRO | Support images | Training steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| mvtec_capsule_1shot | PatchCore paper baseline | 67.80 | 89.40 | 95.60 | 83.90 | 1 | 0 |
| mvtec_capsule_1shot | VisionAD paper | 95.40 | 99.00 | 97.50 | 96.20 | 1 | 0 |
| mvtec_capsule_1shot | VisionAD reproduced | 95.01 | 98.95 | 96.75 | 91.59 | 1 | 0 |
| mvtec_bottle_1shot | PatchCore paper baseline | 99.40 | 99.80 | 97.90 | 93.50 | 1 | 0 |
| mvtec_bottle_1shot | VisionAD paper | 97.30 | 88.30 | 96.60 | 93.30 | 1 | 0 |
| mvtec_bottle_1shot | VisionAD reproduced | 99.92 | 99.98 | 97.25 | 92.36 | 1 | 0 |

Final validation after job `51f04aca-1a5`: `python validate.py --compare` passes, including import separation, saved-artifact evaluation, and no committed `shared/` path dependencies.

## Next Submitted Job

- Run the same VisionAD 1-shot pipeline across all 15 MVTec-AD categories and regenerate `scoring/scores.json` from saved prediction artifacts.

## Remaining

- Complete the all-category expansion job and compare reproduced means against the paper's MVTec 1-shot table.
- Optional: run the larger ViT-Large backbone as a separate resource-scaled experiment.

## Issues

- Continuation audit found that `metadata.json` recorded the first support image paths rather than the seeded shuffled support actually used for inference. This did not affect the method, but it weakened artifact provenance. `method/run_visionad.py` now builds the support tensor from explicit seeded indices and records those same paths/indices in metadata; job `51f04aca-1a5` regenerated artifacts with the corrected metadata.
- Historical MyDrive links guessed from old paths returned 404. The current MVTec download page provided a verified capsule URL.
- Old full-dataset MyDrive links now return 404. The current expansion uses a verified Hugging Face mirror of `mvtec_anomaly_detection.tar.xz`; the URL was checked with `curl -I -L --fail` before adding it to `scripts/download.sh`.
- Extracting the full archive over the earlier capsule/bottle partial download produced harmless file-exists conflicts on the first run; `scripts/download.sh` now uses idempotent extraction and a second run completes cleanly.
- The initial job emitted harmless warnings from albumentations version checks and disabled xFormers; no runtime failure occurred.
- Expansion job `12d14a48-6fe` failed after writing capsule predictions because `scripts/evaluate.sh` treated option flags as positional arguments. The wrapper now forwards CLI flags directly to `eval.evaluate_predictions`.
- Retry job `b0a7e2fa-8b3` confirmed the argument-forwarding fix and completed both category evaluations.
- The paper text, tables, and official code differ on the default backbone/layer selection. The wrapper preserves the official DADE computation and exposes backbone/layers as parameters.

## Deviations from Paper

- The initial reproduction uses DINOv2-Reg ViT-Small rather than the paper's headline ViT-Large setting to keep the first GPU job small. This is a scale reduction only: the frozen-backbone, multi-layer feature fusion, support augmentation, pseudo multi-view scoring, nearest-neighbor patch search, and top-1% image scoring procedure are preserved.
- The first completed benchmark targets are MVTec-AD capsule and bottle. The current job submission expands the same procedure to all 15 MVTec-AD categories using the full dataset archive.
