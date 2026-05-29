# Reproduction Milestones

**Current: core_claim_plus**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

### [2026-05-29 01:55] - none
- Read the paper, identified VisionAD as a training-free DINOv2-Reg feature search method, and cloned the official implementation.
- Added a runnable wrapper around the official DADE algorithm plus a separate evaluator for saved prediction artifacts.
- Prepared MVTec-AD capsule 1-shot as the first core experiment and started downloading the required data/model resources.

### [2026-05-29 02:14] - core_claim
- GPU job `c2ec921e-904` ran the actual VisionAD/DADE training-free search pipeline end-to-end on MVTec-AD capsule 1-shot.
- Reproduced capsule scores: image AUROC 91.90, image AUPR 98.21, pixel AUROC 97.06, PRO 91.15 with one support image and zero training steps.
- The reproduction beats the paper's PatchCore capsule baseline on the primary image metric and localization metrics, supporting the central claim at reduced backbone scale.

### [2026-05-29 02:23] - core_claim_plus
- GPU job `b0a7e2fa-8b3` reran capsule and added MVTec-AD bottle under the same 1-shot, zero-training protocol.
- Reproduced bottle scores: image AUROC 97.38, image AUPR 99.28, pixel AUROC 96.53, PRO 91.63 with one support image and zero training steps.
- The reproduction now covers two real paper-reported MVTec-AD categories with saved artifacts and method-independent scoring.

## Stop Justification
- Reproduction is packaged at `core_claim_plus`. Additional work would mainly broaden category coverage or scale the backbone.
