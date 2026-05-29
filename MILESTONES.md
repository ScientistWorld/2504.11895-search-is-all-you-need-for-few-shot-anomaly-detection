# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-29 02:05] - method_runs
- Cloned and wrapped the official VisionAD implementation.
- Ran the actual training-free DADE/VisionAD nearest-neighbor patch-search pipeline on MVTec-AD capsule.

### [2026-05-29 02:09] - core_claim
- Evaluated VisionAD on the MVTec-AD capsule 1-shot target.
- Reproduced strong image- and pixel-level anomaly detection while preserving one support image and zero training steps.

### [2026-05-29 02:18] - core_claim_plus
- Extended the same pipeline to MVTec-AD bottle 1-shot.
- `python validate.py --compare` passes with saved prediction-artifact evaluation and method/eval import separation.

## Stop Justification
- Completed at milestone `core_claim_plus`. The environment packages the actual paper method, reusable evaluation, two real MVTec-AD category targets, reproduced scores, and validated scoring metadata.
