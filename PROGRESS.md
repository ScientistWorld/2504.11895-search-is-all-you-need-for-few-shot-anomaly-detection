# Progress

## What Works

- Read the paper and inspected the official VisionAD repository.
- Cloned the official implementation into `method/VisionAD`.
- Added a wrapper that runs the official DADE/VisionAD computation and writes prediction artifacts.
- Added method-independent evaluation code for AUROC, AUPR, pixel AUROC, and PRO.
- Verified live download URLs for the MVTec-AD capsule category and DINOv2-Reg ViT-Small weights.
- Ran the actual VisionAD/DADE training-free search pipeline on MVTec-AD capsule 1-shot in GPU job `c2ec921e-904`.
- Verified and downloaded the official MVTec-AD bottle category for an additional core-claim-plus experiment.

## Results

GPU job `c2ec921e-904` completed successfully in about one minute and wrote `outputs/visionad_mvtec_capsule_1shot/predictions.npz` plus `scoring/scores.json`.

| Experiment | Method | Image AUROC | Image AUPR | Pixel AUROC | PRO | Support images | Training steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| mvtec_capsule_1shot | PatchCore paper baseline | 67.80 | 89.40 | 95.60 | 83.90 | 1 | 0 |
| mvtec_capsule_1shot | VisionAD paper | 95.40 | 99.00 | 97.50 | 96.20 | 1 | 0 |
| mvtec_capsule_1shot | VisionAD reproduced | 91.90 | 98.21 | 97.06 | 91.15 | 1 | 0 |

## Remaining

- Run the bottle expansion job and inspect the resulting metrics.
- If bottle metrics are unexpectedly poor, diagnose support selection and category-specific preprocessing before claiming `core_claim_plus`.
- Consider running the larger ViT-Large backbone or more MVTec categories if budget remains.

## Issues

- Historical MyDrive links guessed from old paths returned 404. The current MVTec download page provided a verified capsule URL.
- The initial job emitted harmless warnings from albumentations version checks and disabled xFormers; no runtime failure occurred.
- Expansion job `12d14a48-6fe` failed after writing capsule predictions because `scripts/evaluate.sh` treated option flags as positional arguments. The wrapper now forwards CLI flags directly to `eval.evaluate_predictions`.
- The paper text, tables, and official code differ on the default backbone/layer selection. The wrapper preserves the official DADE computation and exposes backbone/layers as parameters.

## Deviations from Paper

- The initial reproduction uses DINOv2-Reg ViT-Small rather than the paper's headline ViT-Large setting to keep the first GPU job small. This is a scale reduction only: the frozen-backbone, multi-layer feature fusion, support augmentation, pseudo multi-view scoring, nearest-neighbor patch search, and top-1% image scoring procedure are preserved.
- The first benchmark targets are MVTec-AD capsule and bottle rather than the full 15-class mean. Both are real paper-reported categories with independently downloadable data; capsule validates the main gap over PatchCore and bottle broadens coverage to a second object category.
