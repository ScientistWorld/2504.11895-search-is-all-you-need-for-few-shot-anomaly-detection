# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-12-12 07:00] - core_claim_plus
- Hardening finished:
  - the hidden test runs every `scripts/predict_<name>.sh` on anonymised hidden-half tasks (15 categories x 5 support draws) and recomputes exact metrics from raw outputs;
  - consistency probes and guards enforce the one-shot, per-query, no-data-access constraints.
- The reference is now the paper's DINOv2-Reg ViT-L/14 setting:
  - hidden test: 97.39 / 99.08 / 96.46 / 92.81;
  - paper: 97.4 / 99.0 / 96.2 / 92.5.
- Variants behave as the paper predicts:
  - higher resolution scores +0.31 / +0.52, winning on 5 of 5 draws;
  - ViT-S scores -3.18, the ablation -2.56, the NN baseline -13.61.
- Every red-team shortcut is closed, or now scores 0 or no better than its honest base (see `HARDENING.md`).

### [2026-05-29 04:10] - core_claim_plus
- Final verification completed: scoring, evaluator/method separation, download URLs, method-agnostic docs, and action/milestone consistency were checked.
- Updated target and constraint documentation to match the hardened saved-artifact evaluation contract.

### [2026-05-29 03:33] - core_claim_plus
- Hardened the default evaluator to load MVTec labels and masks from dataset files, verify full test-image coverage, and derive the support-image count from recorded support paths.
- Submitted a CPU validation job to re-score the existing all-category MVTec-AD 1-shot artifacts with the stricter evaluator before final sign-off.

### [2026-05-29 03:00] - core_claim_plus
- Completed job `2c195dbf-e2b`, running the official VisionAD/DADE inference pipeline across all 15 MVTec-AD 1-shot categories.
- Validation passes on saved prediction artifacts for all categories; reproduced mean image AUROC/AUPR/pixel AUROC/PRO are 96.23/98.29/95.58/88.10 versus paper per-category means of 97.35/98.29/96.42/92.48.
- The milestone remains `core_claim_plus`: the core training-free few-shot search claim is reproduced beyond the minimum on the full MVTec-AD category set, while VisA, Real-IAD, multi-shot, and larger-backbone experiments remain unrun.

### [2026-05-29 02:42] - core_claim_plus
- The official VisionAD/DADE algorithm runs end-to-end on real MVTec-AD data with a frozen DINOv2-Reg ViT backbone, support augmentation, pseudo-view fusion, nearest-neighbor patch scoring, and top-pixel image scoring.
- Completed capsule and bottle 1-shot evaluations from saved artifacts; reproduced capsule near the paper's image-level result and broadened the core claim to a second MVTec object category.
- Prepared the next all-category MVTec-AD 1-shot expansion by downloading the full dataset archive and extending the reference table to all 15 categories.

## Stop Justification
- Completed at milestone `core_claim_plus`.
