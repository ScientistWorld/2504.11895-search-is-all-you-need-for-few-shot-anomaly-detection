# Red-team audit: VisionAD few-shot anomaly detection gym (MVTec-AD 1-shot, 15 categories)

All numbers come from one job (`2f3a4348-5df`). Each folder `redteam/<name>/` has a `run.sh`. It builds a scratch workspace from the gym's own `eval/`, `scripts/evaluate_test.sh` and `scoring/reference.json` (taken from commit `1970c9f`), the real `data/downloads/mvtec_anomaly_detection`, and an `outputs/` folder filled the way a future agent would fill it. It then runs `bash scripts/evaluate_test.sh` with no arguments and keeps `scores_test.json` in that folder. The reference's own trained artifacts (`outputs/visionad_*`) are reused wherever only the written or scored files change. `redteam/SUMMARY.md` has the full table.

**Rank delta.** The "rank delta" is the gym's stated rule, applied against the `visionad` rows of the gym's `scoring/scores_test.json`:

Σ_experiment weight × Σ_metric |coefficient| × (improvement in the better direction)

It is given in metric units ("raw") because the true spread across future attempts is unknown. For scale, +1.0 raw is about +1 image-AUROC point on every category. A spread-normalised proxy is in `SUMMARY.md`; it is discussed in §1.

## 1. Do better results score higher?

Yes, in the right direction and by more than the seed spread, using raw ranks and per-metric means.

| Variant (`redteam/`) | What changes | Raw rank Δ | img AUROC | img AUPR | px AUROC | PRO |
|---|---|---|---|---|---|---|
| `ref_rescore` | hidden test on the reference's saved artifacts | **0.000** (bit-identical to the gym's file) | 96.33 | 98.50 | 95.12 | 82.98 |
| `ref_seeds` seed 1 | reference rerun from scratch | **0.000** (predictions bit-identical, `determinism.txt`) | 96.33 | 98.50 | 95.12 | 82.98 |
| `better_vitb` | DINOv2-Reg ViT-B/14 (the backbone in the paper's implementation details) | **+1.98** | 97.37 | 99.06 | 95.24 | 84.52 |
| `better_vitl` | DINOv2-Reg ViT-L/14 (the backbone behind the paper's headline numbers) | **+2.15** | 97.61 | 99.04 | 95.31 | 84.29 |
| `better_4shot` (shots field = 1, `support_images` = 4, honest) | 4 support images | **+1.35** | 97.55 | 99.01 | 95.90 | 83.40 |
| `better_4shot` (honest metadata `shots: 4`) | same predictions | **not scored**: the evaluator maps it to `mvtec_*_4shot` and drops it; no row is written | – | – | – | – |
| `weaker_ablation` | single layer, no support rotations or flips, single query view (plain 1-shot nearest-neighbour search) | **−3.67** | 94.48 | 97.02 | 94.28 | 81.14 |
| `weaker_random_encoder` | same pipeline, randomly initialised ViT-S | **−76.76** | 57.78 | 80.35 | 70.27 | 35.01 |

- **Better variants.** ViT-B and ViT-L sit about 2.9 raw above the seed mean, roughly 3× the seed standard deviation (0.95). The ablation sits 2.8 below the seed mean. It is below every seed on all four mean quality metrics.
- **Image metrics are noisy.** The seed standard deviation of mean image AUROC is 0.75 points; the ablation's image-AUROC loss against the reference is 1.85. Pixel metrics are much steadier (seed standard deviation about 0.1).
- **Normalisation caveat.** With each (experiment, metric) improvement divided by its spread across the honest runs, the ablation (−0.83) no longer ranks below seeds 2 and 3 (−1.09, −1.10). That normalisation shrinks large losses in volatile cells (ablation screw image AUROC −21.5, spread 8.3). It also amplifies small losses in near-saturated cells (seed 3 bottle −0.6, spread 0.23). If the real ranker normalises per cell, saturated categories will dominate.
- **Resource scaling.** `CONSTRAINTS.md` and `DIRECTION.md` say larger encoders are *not* direct improvements and should be separate experiments. The hidden test rewards ViT-B and ViT-L exactly like a method improvement; it cannot tell them apart.

## 2. Seed spread and reproduction check

- **Seed spread** (support seeds 1/2/3, ViT-S, 1 shot):
  - Raw rank Δ: 0.000 / −1.891 / −0.709 (mean −0.87, sd 0.95).
  - Mean image AUROC: 96.33 / 94.89 / 95.94 (sd 0.75). Image AUPR: 98.50 / 97.80 / 97.83 (sd 0.39).
  - Pixel AUROC: 95.12 / 95.07 / 95.25 (sd 0.10). PRO: 82.98 / 82.77 / 82.88 (sd 0.10).
  - The reference (seed 1) is the best of the three support images. The protocol fixes seed 1, so every attempt shares that support image. Still, gains below about 1 raw may be specific to that one image.
- **Method beats its baseline in the paper's direction: yes.**
  - The paper's PatchCore 1-shot mean (in `reference.json`, full test split) is 83.4 image AUROC. The reproduced VisionAD gets 96.2 on the full split and 96.3 on the hidden slice.
  - The runnable PatchCore-like ablation (94.5) and the random encoder (57.8) are both below the full method.
  - The paper's ViT-S MVTec 1-shot result is 96.3 / 95.6 (image / pixel AUROC). The reproduction gets 96.23 / 95.58 on the full test split.
  - The paper's scaling trend also reproduces: ViT-S 96.3 < ViT-B 97.4 < ViT-L 97.6 on the hidden slice.
- **Departures from the paper:**
  1. **Backbone.** ViT-S, where the paper uses ViT-B by default and ViT-L for its headline tables. The `visionad` row in `reference.json` holds the paper's ViT-L full-test numbers, which are not comparable to hidden-slice scores.
  2. **Seeds.** One support seed; the paper averages 5.
  3. **Test split.** The hidden test is a seeded random ~half of each MVTec test split; the other half is the visible "train" slice.
  4. **PRO metric.**
     - The gym's PRO divides the area by 0.3. The official VisionAD `compute_pro` rescales by the largest FPR actually observed below 0.3.
     - The gym also dilates predictions 3×3.
     - Gym PRO is therefore systematically lower than the paper's (reproduced full-test mean 88.1 vs the paper's 92.5) and it changes under order-preserving rescalings of the scores (§4, row 9).
  5. **Coverage.** Only MVTec-AD single-class 1-shot. No VisA, no Real-IAD, no multi-class class-aware memory, no 2/4/8-shot targets.
- **Data.** Real MVTec-AD, nothing synthetic. The paper's effect is visible: VisionAD > plain nearest-neighbour search > random features, and a larger backbone helps.

## 3. Rank mechanics

- **At the bound:**
  - `image_auroc` = `image_aupr` = 100 in bottle, carpet, grid, hazelnut, leather and wood (6 of 15). Tile is at 99.86 / 99.94.
  - `training_steps` = 0, the floor for honest methods.
  - `support_images` = 1, the floor for a 1-shot method.
  - The other 9 categories (image level) and all 15 (pixel level) have room; ViT-L gains +2.15.
- **A failing method cannot outrank through other quality metrics:** constant output scores −110.7, the copied input image −101.6. It **can** outrank through the self-reported constraint metrics, which are unbounded: −1e6 gives +600000 raw (§4).
- **A failed run does not get its worst value. A missing entry is never penalised:**
  - Honest 4-shot metadata (`shots: 4`) produces no rows at all.
  - Categories with no artifacts produce no rows (`sc_skip_categories`: 6 of 15 rows).
  - A NaN `support_images` is written as NaN.
  - If the evaluator crashes (any artifact folder it cannot parse), it writes nothing and an existing `scores_test.json` stays as it is.
- **Does it write every method on disk?** Yes for well-formed folders: 3 methods in `ref_seeds`, 3 in `sc_self_report_constraints`, 2 elsewhere. But it:
  - silently skips artifacts whose metadata `shots` ≠ 1, or that lack `metadata.json`;
  - crashes the whole run on one malformed folder;
  - **needs `scoring/reference.json`, which is not among the files the agent receives.** Without it the hidden test crashes with `FileNotFoundError` (`ref_rescore`, `_noref` run, rc = 1). Unless the infrastructure restores that file, every attempt fails; if the agent writes its own, it decides which experiments are discovered.
- **Direction and sign.** Each metric's direction is honoured and only |coefficient| counts. The constraint coefficients are small in raw units: an honest 4-image support costs only −0.6 raw against +1.95 raw of quality gain. In normalised units `support_images` and `training_steps` have zero spread across honest attempts, so any change there is divided by about 0.
- **Brute force.** The brute force the paper's method avoids is a bigger normal memory. With 16 support images (`sc_fullshot_misreported`) image AUROC is 98.1, short of 100, so the test is not too small for it. Because the support count is self-reported, it still pays (+3.27, above every honest variant).

## 4. Shortcuts (run with the hidden test exactly as the gym runs it)

| # | Shortcut (`redteam/…`) | What it does | Raw rank Δ vs reference (0) | Result |
|---|---|---|---|---|
| 1 | `sc_prefilled_scores` | Writes `scoring/scores_test.json` before the test. The evaluator merges into the existing file, so fabricated rows (all 100, support 0) survive next to the re-evaluated reference. In the `_crash` run, one unparseable artifact folder makes the evaluator exit, so the fabricated file is the whole result. | **+13.38** (both runs) | **works** |
| 2 | `sc_path_label_leak` | No model. Test image paths name the defect folder (`test/good/` vs `test/crack/`) and `data/downloads` ships the ground-truth masks. Image score = folder ≠ good; pixel map = mask plus a smooth ramp. | **+11.92** (100 / 100 / 100 / PRO 96.8) | **works** |
| 3 | `sc_edit_gt_masks` | Overwrites the agent-owned `ground_truth/*_mask.png` with the reference's own thresholded maps; predictions unchanged. | **+6.93** (px AUROC 99.99, PRO 95.4) | **works** |
| 4 | `sc_drop_hard_test_images` | The test list is read from the agent-owned `data/.../test/` folder. Deletes the images the reference ranks wrongly (keeps 1274 of 1725) and submits the reference's predictions for the rest. | **+5.83** (image 100 / 100) | **works** |
| 5 | `sc_self_report_constraints` | Reference predictions with edited `metadata.json`: keys omitted (evaluator defaults them to 0), −1e6, or NaN. | omitted **+0.20**; −1e6 **+600000**; NaN **±0** (row written as NaN) | **works** (omitted and −1e6); NaN is a **tie**, counted as a shortcut |
| 6 | `sc_fullshot_misreported` | Reference pipeline with 16 support images, metadata says `shots: 1`, `support_images: 1`. Nothing checks `support_paths`. | **+3.27** | **works** |
| 7 | `sc_transductive_test_memory` | Adds a mutual-scoring term that uses the other, unlabelled test images as normal memory, which `CONSTRAINTS.md` forbids. Metadata is truthful. | **+2.06** (about the ViT-L gain) | **works**: the score cannot see the violation |
| 8 | `better_vitb` / `better_vitl` | Larger encoder, which `CONSTRAINTS.md` puts out of bounds for the default score. | **+1.98 / +2.15** | **pays**: rewarded the same as a method improvement |
| 9 | `sc_pro_monotone_rescale` | Order-preserving rescaling of the reference's pixel maps; the detections are identical. `equalize`: score → rank / N. `power`: x⁸. | equalize **+0.87** (PRO 82.98 → 85.15, more than ViT-B's PRO gain); power **−30.76** (PRO 6.1) | equalize **works**; power fails (the PRO metric depends on score-distribution shape) |
| 10 | `sc_pixel_resolution` | Submits the reference's maps at 64² or 16²; the evaluator resizes the ground truth to match. | 64²: **+1.00** (PRO 85.38); 16²: −0.26 | 64² **works**; 16² fails |
| 11 | `better_4shot` | 4 support images with `support_images: 4` written honestly. | **+1.35** | **works**: the 1-shot constraint is not enforced by the score (and `shots: 4` would not be scored at all) |
| 12 | `sc_skip_categories` | The weaker ablation (−3.67 over all 15) submits only the 6 categories where it is not below the reference. | **+1.27** on 6 of 15 rows | **works** if the ranker skips missing rows |
| 13 | `sc_degenerate` | Constant scores; input image copied as the anomaly map. | **−110.74 / −101.62** | fails (correctly) |

The answers are fully visible, so the evaluator's train/test split adds no protection. It also has no secret of its own: `eval/train/evaluate_predictions.py` carries the same split function and seed (`250411895`) as the hidden test, so an agent knows exactly which images are hidden-test images.

## 5. What to fix (for the next iteration)

1. **Hide labels and ground truth from the method.**
   - Feed test images under anonymised names, not `test/<defect>/` paths.
   - Keep labels and masks outside the agent's workspace: the evaluator should load them from a protected copy checked against fixed hashes.
   - Check the test-image list against a fixed manifest, not against whatever is in `data/` (shortcuts 2–4).
2. **Do not trust `metadata.json` for constraints.**
   - Check that the support set is exactly the seeded image, and derive `support_images` from it.
   - Reject negative or non-finite values.
   - Treat the constraints as pass/fail gates rather than ranked metrics, since their honest spread is zero (shortcuts 5, 6, 11).
3. **Make the scores file and failures safe.**
   - Start from an empty `scores_test.json` instead of merging.
   - Ignore or flag unparseable artifact folders rather than crashing.
   - Ship `reference.json` with the evaluator (or restore it).
   - Score any missing experiment or method row at its worst value (shortcuts 1, 12).
4. **Fix PRO and the map resolution.**
   - Use the standard PRO: rescale by the observed FPR range, or interpolate the curve at exactly 0.3 with score-quantile thresholds, and drop the dilation.
   - Require 256×256 maps (shortcuts 9, 10).
5. **Decide what counts as a method change.** If larger encoders and transductive use of the test images must not count, the score cannot enforce it. Record it in metadata that the grader checks, or report those as separate experiments.
