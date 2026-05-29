# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-29 02:42] - core_claim_plus
- The official VisionAD/DADE algorithm runs end-to-end on real MVTec-AD data with a frozen DINOv2-Reg ViT backbone, support augmentation, pseudo-view fusion, nearest-neighbor patch scoring, and top-pixel image scoring.
- Completed capsule and bottle 1-shot evaluations from saved artifacts; reproduced capsule near the paper's image-level result and broadened the core claim to a second MVTec object category.
- Prepared the next all-category MVTec-AD 1-shot expansion by downloading the full dataset archive and extending the reference table to all 15 categories.

## Stop Justification
- Not stopped. The next submitted job expands coverage from two MVTec-AD categories to all 15 categories.
