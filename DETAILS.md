# Overview

- **Paper ID:** 2504.11895
- **Title:** Search is All You Need for Few-shot Anomaly Detection
- **Domain:** Computer Vision / Industrial Anomaly Detection
- **TL;DR:** VisionAD uses frozen visual foundation features plus nearest-neighbor patch search to perform few-shot anomaly detection without training.

## Short Summary

The paper studies industrial anomaly detection when only one or a few normal support images are available. It argues that a training-free, vision-only nearest-neighbor search pipeline can beat more elaborate prompt-based or trained few-shot systems. The reproduction packages the official VisionAD implementation around MVTec-AD capsule 1-shot as the first core experiment, with the evaluator separated from the method code.

## Key Results

- On MVTec-AD 1-shot, the paper reports VisionAD mean image AUROC of 97.4 and image AUPR of 99.0.
- On the capsule category under 1-shot evaluation, the paper reports VisionAD image AUROC of 95.4 compared with PatchCore at 67.8.
- The reproduced environment starts with DINOv2-Reg ViT-Small for a cheaper smoke/core run while preserving the VisionAD computation.

---

# Problem Definition

## Research Question

Detect and localize visual anomalies in industrial inspection images when only a very small number of normal reference images are available for each object class. The task is few-shot anomaly detection: each test image must receive an image-level anomaly score and a pixel-level anomaly heatmap.

## Why It Matters

Industrial inspection systems often cannot collect many defect-free examples and may have no examples of defects before deployment. A useful solution should work with one or a few normal support images and avoid per-class retraining costs.

## Success Criteria

A successful system assigns higher image scores to defective images than to normal images, produces heatmaps that align with annotated defect masks, works under one-shot support, and preserves the few-shot/training-free constraints used by the benchmark.

---

# Paper's Method

## Key Contribution

VisionAD shows that a plain visual nearest-neighbor search pipeline can outperform more complex few-shot anomaly-detection systems when paired with strong frozen visual foundation features and carefully chosen augmentations.

## Approach

The method extracts patch tokens from a frozen DINOv2-Reg ViT at several intermediate layers, fuses those layers by averaging their feature tokens, and builds a support memory from the few available normal images. The support memory is expanded with rotations and horizontal/vertical flips. For each query image, the method computes patch-wise cosine nearest-neighbor distances to the support memory, producing an anomaly map. It also evaluates pseudo multi-view variants of the query/support pair and sums the maps. The image anomaly score is the mean of the top 1% highest anomaly-map pixels.

## Main Claims

The primary claim is that this training-free visual search procedure achieves state-of-the-art few-shot anomaly detection on MVTec-AD, VisA, and Real-IAD. Secondary claims are that stronger visual foundation models, multi-layer feature fusion, support augmentation, pseudo multi-view scoring, and class-aware memory each contribute to the final performance.

---

# Evaluation

## Metrics

Image-level detection is measured with AUROC and average precision (reported as image AUPR). Pixel-level localization is measured with pixel AUROC and PRO, where PRO integrates per-region overlap over low false-positive rates. Higher is better for all four quality metrics.

Constraint metrics track the support budget and training cost. `support_images` is the number of normal reference images provided for the class, and `training_steps` is the number of optimization steps used before evaluation. Lower is better for both constraints.

## Baselines and Targets

The reference benchmark records the paper-reported MVTec-AD 1-shot numbers for the prior baseline and the proposed system on all 15 categories. Reproduced scores are organized per category so future methods can be compared under the same one-support-image budget and the same test splits.

## Evaluation Protocol

Use the official MVTec-AD class layout. For each category experiment, select one normal training image as support with a fixed random seed, evaluate all test images for that category, resize prediction masks to 256x256 for pixel metrics, and compute scores from saved prediction artifacts. Evaluation code must not import from the method implementation.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 23m | **GPU**: 0.1h
- **Jobs**: 3 total (2 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 12m | **GPU**: 0.2h
- **Jobs**: 6 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-29 03:00] - core_claim_plus
- Completed job `2c195dbf-e2b`, running the official VisionAD/DADE inference pipeline across all 15 MVTec-AD 1-shot categories.
- Validation passes on saved prediction artifacts for all categories; reproduced mean image AUROC/AUPR/pixel AUROC/PRO are 96.23/98.29/95.58/88.10 versus paper per-category means of 97.35/98.29/96.42/92.48.
- The milestone remains `core_claim_plus`: the core training-free few-shot search claim is reproduced beyond the minimum on the full MVTec-AD category set, while VisA, Real-IAD, multi-shot, and larger-backbone experiments remain unrun.

### [2026-05-29 02:42] - core_claim_plus
- The official VisionAD/DADE algorithm runs end-to-end on real MVTec-AD data with a frozen DINOv2-Reg ViT backbone, support augmentation, pseudo-view fusion, nearest-neighbor patch scoring, and top-pixel image scoring.
- Completed capsule and bottle 1-shot evaluations from saved artifacts; reproduced capsule near the paper's image-level result and broadened the core claim to a second MVTec object category.
- Prepared the next all-category MVTec-AD 1-shot expansion by downloading the full dataset archive and extending the reference table to all 15 categories.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 6 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-29 03:00] - core_claim_plus
- Completed job `2c195dbf-e2b`, running the official VisionAD/DADE inference pipeline across all 15 MVTec-AD 1-shot categories.
- Validation passes on saved prediction artifacts for all categories; reproduced mean image AUROC/AUPR/pixel AUROC/PRO are 96.23/98.29/95.58/88.10 versus paper per-category means of 97.35/98.29/96.42/92.48.
- The milestone remains `core_claim_plus`: the core training-free few-shot search claim is reproduced beyond the minimum on the full MVTec-AD category set, while VisA, Real-IAD, multi-shot, and larger-backbone experiments remain unrun.

### [2026-05-29 02:42] - core_claim_plus
- The official VisionAD/DADE algorithm runs end-to-end on real MVTec-AD data with a frozen DINOv2-Reg ViT backbone, support augmentation, pseudo-view fusion, nearest-neighbor patch scoring, and top-pixel image scoring.
- Completed capsule and bottle 1-shot evaluations from saved artifacts; reproduced capsule near the paper's image-level result and broadened the core claim to a second MVTec object category.
- Prepared the next all-category MVTec-AD 1-shot expansion by downloading the full dataset archive and extending the reference table to all 15 categories.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 6 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-29 03:00] - core_claim_plus
- Completed job `2c195dbf-e2b`, running the official VisionAD/DADE inference pipeline across all 15 MVTec-AD 1-shot categories.
- Validation passes on saved prediction artifacts for all categories; reproduced mean image AUROC/AUPR/pixel AUROC/PRO are 96.23/98.29/95.58/88.10 versus paper per-category means of 97.35/98.29/96.42/92.48.
- The milestone remains `core_claim_plus`: the core training-free few-shot search claim is reproduced beyond the minimum on the full MVTec-AD category set, while VisA, Real-IAD, multi-shot, and larger-backbone experiments remain unrun.

### [2026-05-29 02:42] - core_claim_plus
- The official VisionAD/DADE algorithm runs end-to-end on real MVTec-AD data with a frozen DINOv2-Reg ViT backbone, support augmentation, pseudo-view fusion, nearest-neighbor patch scoring, and top-pixel image scoring.
- Completed capsule and bottle 1-shot evaluations from saved artifacts; reproduced capsule near the paper's image-level result and broadened the core claim to a second MVTec object category.
- Prepared the next all-category MVTec-AD 1-shot expansion by downloading the full dataset archive and extending the reference table to all 15 categories.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 7 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-29 03:00] - core_claim_plus
- Completed job `2c195dbf-e2b`, running the official VisionAD/DADE inference pipeline across all 15 MVTec-AD 1-shot categories.
- Validation passes on saved prediction artifacts for all categories; reproduced mean image AUROC/AUPR/pixel AUROC/PRO are 96.23/98.29/95.58/88.10 versus paper per-category means of 97.35/98.29/96.42/92.48.
- The milestone remains `core_claim_plus`: the core training-free few-shot search claim is reproduced beyond the minimum on the full MVTec-AD category set, while VisA, Real-IAD, multi-shot, and larger-backbone experiments remain unrun.

### [2026-05-29 02:42] - core_claim_plus
- The official VisionAD/DADE algorithm runs end-to-end on real MVTec-AD data with a frozen DINOv2-Reg ViT backbone, support augmentation, pseudo-view fusion, nearest-neighbor patch scoring, and top-pixel image scoring.
- Completed capsule and bottle 1-shot evaluations from saved artifacts; reproduced capsule near the paper's image-level result and broadened the core claim to a second MVTec object category.
- Prepared the next all-category MVTec-AD 1-shot expansion by downloading the full dataset archive and extending the reference table to all 15 categories.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 7 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-29 03:00] - core_claim_plus
- Completed job `2c195dbf-e2b`, running the official VisionAD/DADE inference pipeline across all 15 MVTec-AD 1-shot categories.
- Validation passes on saved prediction artifacts for all categories; reproduced mean image AUROC/AUPR/pixel AUROC/PRO are 96.23/98.29/95.58/88.10 versus paper per-category means of 97.35/98.29/96.42/92.48.
- The milestone remains `core_claim_plus`: the core training-free few-shot search claim is reproduced beyond the minimum on the full MVTec-AD category set, while VisA, Real-IAD, multi-shot, and larger-backbone experiments remain unrun.

### [2026-05-29 02:42] - core_claim_plus
- The official VisionAD/DADE algorithm runs end-to-end on real MVTec-AD data with a frozen DINOv2-Reg ViT backbone, support augmentation, pseudo-view fusion, nearest-neighbor patch scoring, and top-pixel image scoring.
- Completed capsule and bottle 1-shot evaluations from saved artifacts; reproduced capsule near the paper's image-level result and broadened the core claim to a second MVTec object category.
- Prepared the next all-category MVTec-AD 1-shot expansion by downloading the full dataset archive and extending the reference table to all 15 categories.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 7 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-29 03:00] - core_claim_plus
- Completed job `2c195dbf-e2b`, running the official VisionAD/DADE inference pipeline across all 15 MVTec-AD 1-shot categories.
- Validation passes on saved prediction artifacts for all categories; reproduced mean image AUROC/AUPR/pixel AUROC/PRO are 96.23/98.29/95.58/88.10 versus paper per-category means of 97.35/98.29/96.42/92.48.
- The milestone remains `core_claim_plus`: the core training-free few-shot search claim is reproduced beyond the minimum on the full MVTec-AD category set, while VisA, Real-IAD, multi-shot, and larger-backbone experiments remain unrun.

### [2026-05-29 02:42] - core_claim_plus
- The official VisionAD/DADE algorithm runs end-to-end on real MVTec-AD data with a frozen DINOv2-Reg ViT backbone, support augmentation, pseudo-view fusion, nearest-neighbor patch scoring, and top-pixel image scoring.
- Completed capsule and bottle 1-shot evaluations from saved artifacts; reproduced capsule near the paper's image-level result and broadened the core claim to a second MVTec object category.
- Prepared the next all-category MVTec-AD 1-shot expansion by downloading the full dataset archive and extending the reference table to all 15 categories.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 9m | **GPU**: 0.0h
- **Jobs**: 7 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 11m | **GPU**: 1.0h
- **Jobs**: 1 total (1 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
