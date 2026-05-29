# Reproduction Milestones

**Current: none**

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

## Stop Justification
- Not stopped. Next action is a GPU test job for `method_runs`.
