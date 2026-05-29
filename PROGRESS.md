# Progress

## What Works

- Read the paper and inspected the official VisionAD repository.
- Cloned the official implementation into `method/VisionAD`.
- Added a wrapper that runs the official DADE/VisionAD computation and writes prediction artifacts.
- Added method-independent evaluation code for AUROC, AUPR, pixel AUROC, and PRO.
- Verified live download URLs for the MVTec-AD capsule category and DINOv2-Reg ViT-Small weights.

## Results

No reproduced scores are available yet. The next submitted GPU job will run `scripts/reproduce.sh`, write `scoring/scores.json`, and compare it against `scoring/reference.json`.

## Remaining

- Run the GPU smoke/core job and inspect the resulting metrics.
- If the method executes but metrics are poor, diagnose support selection, preprocessing, layer selection, and backbone scale before claiming `core_claim`.
- Expand beyond capsule or run the larger backbone if budget remains after the core claim.

## Issues

- Historical MyDrive links guessed from old paths returned 404. The current MVTec download page provided a verified capsule URL.
- The paper text, tables, and official code differ on the default backbone/layer selection. The wrapper preserves the official DADE computation and exposes backbone/layers as parameters.

## Deviations from Paper

- The initial reproduction uses DINOv2-Reg ViT-Small rather than the paper's headline ViT-Large setting to keep the first GPU job small. This is a scale reduction only: the frozen-backbone, multi-layer feature fusion, support augmentation, pseudo multi-view scoring, nearest-neighbor patch search, and top-1% image scoring procedure are preserved.
- The first benchmark target is the MVTec-AD capsule category rather than the full 15-class mean. Capsule is a real paper-reported category with independently downloadable data and a large reported gap over PatchCore, making it suitable for a core-claim experiment.
