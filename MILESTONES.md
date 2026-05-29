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

### [2026-05-29 02:35] - core_claim
- Continued from a reset audit starting at `core_claim`.
- Found and fixed support metadata provenance so saved metadata records the same seeded one-shot support indices used by the method.

### [2026-05-29 02:41] - core_claim_plus
- Job `51f04aca-1a5` regenerated capsule and bottle prediction artifacts after the support metadata fix.
- Validation passed with capsule image AUROC 95.01 and bottle image AUROC 99.92 under one-shot, zero-training VisionAD.

## Stop Justification
- Completed at milestone `core_claim_plus`. The audited environment packages the actual VisionAD method, reusable evaluation, two real MVTec-AD category targets, regenerated scores, and validated scoring metadata.
