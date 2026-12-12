# Overview

- **Paper ID:** 2504.11895
- **Title:** Search is All You Need for Few-shot Anomaly Detection
- **Domain:** Computer Vision / Industrial Anomaly Detection
- **TL;DR:** VisionAD uses frozen visual foundation features plus nearest-neighbour patch search to perform few-shot anomaly detection without training.

## Short Summary

The paper studies industrial anomaly detection when only one or a few normal support images are available. It argues that a training-free, vision-only nearest-neighbour search pipeline can beat more elaborate prompt-based or trained few-shot systems.

The gym reproduces the MVTec-AD 1-shot setting with the paper's own configuration:
- a DINOv2-Reg ViT-L/14 backbone;
- the paper's preprocessing;
- the official code path, checked to match the official model's maps exactly.

It is scored on a hidden half of every category's test split with five one-image support draws per category.

## Key Results

- The paper reports a mean MVTec-AD 1-shot image AUROC of 97.4, image AUPR of 99.0, pixel AUROC of 96.2 and PRO of 92.5 for VisionAD. PatchCore 1-shot is at 83.4 / 92.2 / 92.0 / 79.7.
- The gym's reference run under the hidden-test protocol is in `scoring/scores_test.json`. It is within 0.3 points of the paper on every metric (97.39 / 99.08 / 96.46 / 92.81), and far above a single-layer nearest-neighbour baseline.
- Headroom remains in hard categories (screw, transistor, metal_nut) and in the localisation metrics.

---

# Problem Definition

## Research Question

Detect and localise visual defects in industrial inspection images when only one defect-free reference image of the object or texture class is available. For every test image a detector must output an image-level anomaly score and a pixel-level anomaly map, without any defective examples and without training on the target class.

## Why It Matters

Inspection lines often cannot collect many defect-free examples of a new product, and have no examples of defects before deployment. A detector that works from a single normal image, with no per-class training, can be deployed immediately on a new product.

## Setting

- Data: MVTec-AD, 15 industrial categories (10 objects, 5 textures) with pixel-accurate defect masks.
- Each task gives one normal training image of a category (the support) and a set of that category's test images (the queries), about 70% of them defective.
- A query's outputs may depend only on that query and the task's support image. The other queries are not unlabelled training data.
- No training or fine-tuning on MVTec images; pretrained models must be generic and frozen.

## Success Criteria

A good detector ranks defective images above normal ones in every category (image AUROC and average precision), and produces maps whose high values cover the defect pixels and every individual defect region (pixel AUROC and PRO). It must do this for any choice of support image, under the constraints in `scoring/CONSTRAINTS.md`.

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

## Protocol

The official MVTec-AD test split of every category is divided once, stratified by defect type, into a dev half (841 images, `data/`) and a hidden half (884 images, held by `eval/test/` only). Both slices use the same task format and scoring. Each has five fixed one-image support draws per category, and the two slices use different support images.

A method is an executable `scripts/predict_<name>.sh`. The evaluator builds the tasks, runs `bash scripts/predict_<name>.sh TASKS_JSON OUT_DIR` with the workspace as working directory, then scores what the predictor wrote:

- `TASKS_JSON` lists tasks: `{"task_id", "support": [one image path], "queries": [image paths]}`. Paths are relative to the folder of `TASKS_JSON`. Images are anonymised copies in a fixed shuffled order.
- For every task the predictor writes `OUT_DIR/<task_id>.npz` with:
  - `image_scores`: float, shape `[n_queries]`;
  - `pixel_scores`: float, shape `[n_queries, 256, 256]`.
  Higher means more anomalous; only the order of values matters.
- Map frame: `pixel_scores[i]` covers the central square of query `i`. That square is the image resized to 448×448 and center-cropped to 392×392 (the central 7/8 of each side), at 256×256 resolution. Ground-truth masks are mapped to the same frame.

Every number is recomputed from these raw arrays. A missing, malformed, wrong-shaped or non-finite output fails its task, and a failed task scores 0 on every metric. Nothing else the predictor writes is read, and there is no time limit. A predictor gets a GPU but no internet.

## Rules the evaluator enforces

- **One support image.** Each task contains exactly one support image, chosen by the evaluator.
- **Per-query outputs.** A query's outputs must depend only on that query and the task's support image. Some queries are repeated in other tasks with the same support image, and again in a second, separate run of the predictor on a small set of tasks. If any repeated query's outputs differ from its outputs in the scored task by more than 1% of that task's output spread (standard deviation), or a repeated task has no valid output, every task of the method scores 0. Deterministic per-image inference passes; using the other queries, the rest of the run, or state carried between runs does not.
- **No access to the dataset or the evaluator.** While a predictor runs, the MVTec files in the workspace, `eval/test/`, the dev manifest (dev runs) and other predictors' run folders are unreadable. Changing their permissions fails the run.

## Metrics

All four metrics are ×100 means over 15 categories × 5 support draws (75 tasks), and higher is better.

| metric | what it measures | rank coefficient |
|---|---|---|
| `image_auroc` (primary) | image-level AUROC, defective vs. normal | 1.0 |
| `image_aupr` | image-level average precision, defective images as positives | 0.5 |
| `pixel_auroc` | AUROC over all pixels of a task's maps against the masks | 0.4 |
| `pixel_pro` | area under the per-region-overlap curve up to 30% pixel FPR, normalised by 0.3, computed exactly over all thresholds | 0.4 |

The rank of a method is Σ coefficient × improvement over the reference, normalised by the spread of methods.

## Running it

- `bash scripts/evaluate_train.sh` scores every predictor on the dev slice and writes `scoring/scores_train.json` and `scoring/breakdown_train.json`. The breakdown has results per category and per task, plus the consistency-probe report.
- `bash scripts/evaluate_test.sh` is the hidden test. It scores every predictor on the hidden slice and writes `scoring/scores_test.json`. It needs the hidden data fetched by `scripts/download.sh`.

## Baselines and targets

`scoring/reference.json` keeps the paper's MVTec-AD 1-shot means (full test split, 5 random supports). The gym's own reference row is the paper's pipeline run under this protocol (`scoring/scores_test.json`). A plain single-layer nearest-neighbour baseline is in `baseline/`.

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

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 40m | **GPU**: 2.1h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
