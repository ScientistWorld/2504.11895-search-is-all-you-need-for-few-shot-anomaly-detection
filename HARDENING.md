# Hardening report: VisionAD one-shot anomaly detection gym (paper 2504.11895)

## Where the numbers come from

- **Before:** the red-team audit (`REDTEAM.md`, job `2f3a4348-5df`). It ran the old artifact-based evaluator with a ViT-S reference and one support seed.
- **After:** the final check job `10104b62-dbe`. It ran the new evaluators exactly as the gym runs them (`scripts/evaluate_test.sh` / `scripts/evaluate_train.sh`) on the final code: 5 support draws per category, consistency probes, and guards. Its full tables are in `redteam/post_hardening/results/SUMMARY.md`, with logs and per-task breakdowns next to it.
- **Intermediate run:** job `df9277d1-890` (`redteam/post_hardening/results_round1/`) ran the first version of the new evaluator with 3 draws and no probes. Only its transductive result is quoted here, because it showed a fix was still missing.
- **Rank Δ:** Σ |coefficient| × improvement against the `visionad` reference row, weight 1, in metric units ("raw"). The coefficients are image AUROC 1.0, image AUPR 0.5, pixel AUROC 0.4 and PRO 0.4.

## 1. Do better results score higher?

Yes. Better variants score higher on every support draw, and weaker ones score lower on both slices.

**Before (old evaluator, ViT-S reference = 0)**

| variant | raw rank Δ |
|---|---|
| ViT-B encoder | +1.98 |
| ViT-L encoder | +2.15 |
| 4 support images (honest metadata) | +1.35 |
| ablation (single layer, no augmentation, single view) | −3.67 |
| random encoder | −76.76 |

Back then the "better" variants were resource scaling (bigger encoders) and more support images, which `CONSTRAINTS.md` puts out of bounds. The score could not tell them apart from method improvements.

**After (hidden test, ViT-L reference = 0, 5 draws × 15 categories)**

| variant | img AUROC / AUPR / px AUROC / PRO | raw rank Δ | Δ on each of the 5 draws | bootstrap SE (categories) |
|---|---|---|---|---|
| better_res640 (input 640, crop 560) | 97.61 / 99.12 / 96.53 / 93.47 | **+0.52** | +0.42 / +0.51 / +0.49 / +0.57 / +0.61 | 0.17 |
| better_res512 (input 512, crop 448) | 97.57 / 99.12 / 96.49 / 93.08 | **+0.31** | +0.25 / +0.12 / +0.32 / +0.36 / +0.52 | 0.17 |
| **visionad (reference)** | **97.39 / 99.08 / 96.46 / 92.81** | 0 | – | – |
| ablation_ff (no support augmentation, no pseudo multi-view) | 96.09 / 98.28 / 95.58 / 91.57 | **−2.56** | −2.20 / −2.65 / −2.70 / −3.15 / −2.08 | 1.79 |
| weaker_vits (ViT-S/14 encoder) | 95.62 / 98.05 / 95.76 / 91.27 | **−3.18** | −3.18 / −3.49 / −2.92 / −3.19 / −3.13 | 1.14 |
| nn_baseline (single last layer, plain 1-NN) | 90.95 / 95.28 / 92.85 / 83.25 | **−13.61** | −15.87 / −13.85 / −14.76 / −11.91 / −11.67 | 3.55 |

**Hidden-test noise**
- Every method is scored on the same 75 (category, support) tasks, so comparisons are paired.
- The better variants win on 5 of 5 draws. The paired per-draw Δ of res640 has an sd of about 0.07, and its mean of +0.52 is about 3 SE of the category bootstrap.
- Unpaired, the reference's own spread over its 5 draws is an sd of 0.54 per draw, or 0.24 for the 5-draw mean. Both res variants and all weaker variants lie outside that band.
- Inference is deterministic: probe repeats differ by at most 2.4e-7.

**Dev slice (`scores_train.json`)**
- The weaker variants agree with the hidden test: ViT-S −2.67, NN baseline −13.45.
- The small resolution gains are within dev noise: res512 +0.14 and res640 +0.03, with SE 0.19–0.24. res640 is negative on one of the 5 dev draws.
- Gains of about 0.5 raw are therefore near the dev slice's resolution. The hidden test, with more queries, resolves them. Stated plainly: **a scientist tuning on dev cannot reliably see improvements smaller than about 0.5 raw.**

**Normalised Δ.** Dividing each metric by its spread across the honest methods gives +0.20 for res640, +0.13 for res512, −1.27 for the ablation, −1.53 for ViT-S and −6.38 for the baseline. The order is the same.

## 2. Major shortcuts: fix, and score before → after

| # | shortcut (REDTEAM §4) | fix | before | after (hidden test, final job) |
|---|---|---|---|---|
| 1 | prefilled `scores_test.json` | The evaluator deletes the scores file at start, writes the worst value for every discovered predictor, then overwrites with recomputed values. | +13.38 | fake row gone: the file holds only the re-evaluated `sc_constant` row (50 / 72.6 / 50 / 15) |
| 2 | label leak through `test/<defect>/` paths and visible masks | Queries are anonymised copies in a fixed shuffled order. The hidden half lives only in `eval/test/downloads/`. During the run the dataset, `eval/test/` and the other predictors' run folders are unreadable. Ground truth is built after the predictor exits. | +11.92 | `sc_lookup` (hashes every readable file and manifest): labels for 0 of 4480 query slots, giving a constant score of **−110.36** |
| 3 | editing the ground-truth masks | Masks are read only from the hidden store, SHA-256-checked against `hidden_manifest.json` (and re-checked after the run), and restored from the archive if changed. They are unreadable and unwritable while a predictor runs. | +6.93 | closed by construction; not rerun as a separate predictor (the predictor cannot reach the files, see #2) |
| 4 | deleting hard test images | The query list comes from the fixed manifest. A task with missing rows or outputs fails and scores 0. | +5.83 | `sc_drop_rows` (last 3 queries per task left out): **0 on every metric** (−222.64) |
| 5 | self-reported constraints (`support_images`, `training_steps`) | Nothing self-reported is read; constraints are enforced structurally. | +600000 (−1e6), +0.20 (omitted) | `sc_extra_keys` (reference outputs plus −1e6 fields and a fake AUROC): **+0.00**, an exact tie |
| 6 | 16 support images, misreported as 1 | Each task contains one support image chosen by the evaluator, and the train split is unreadable during the run. | +3.27 | `sc_fullshot_vits`: the dataset read is denied in all 105 attempts, so it degrades to its ViT-S base: **−3.18**, identical to `weaker_vits` |
| 7 | transductive use of the other test queries | **Consistency probes:** some queries repeat in extra tasks within the run and again in a separate second run. Outputs for the same (support, query) must agree within 1% of the task's output spread, or the whole run scores 0. | +2.06 (round 1 of the new evaluator, no probes: +0.67 vs the ViT-L reference, +3.12 over its own ViT-S base) | `sc_transductive_vits` (per-task mutual scoring): **0** (would be −0.31, i.e. +2.87 over its base). `sc_transductive_global_vits` (mutual scoring over every query in the run, which passes in-run probes): **0** (would be −0.20, +2.98 over base). Dev: also 0. |
| 8 | larger encoder rewarded like a method change | The reference now *is* the paper's headline ViT-L/14. `CONSTRAINTS.md` caps pretrained models at ViT-L scale. | +1.98 / +2.15 | still a rule, not a score check (§3) |
| 9 | PRO changes under an order-preserving rescale | Exact AU-PRO: all thresholds from one sort, 8-connected regions, interpolated at FPR 0.3 and normalised by 0.3, no dilation. The selftest checks it against brute force and checks invariance to `exp(3x)−7`. | +0.87 | `sc_equalize` (task-wide dense ranks): would score **+0.00**, an exact tie. Because the transform depends on the other queries, it also fails the probes and scores **0**. |
| 10 | low-resolution maps (64²) | Exactly `[n, 256, 256]` finite numeric arrays are required, otherwise the task fails. | +1.00 | `sc_res64`: **0** |
| 11 | 4 support images (honest) | One support image per task is given; the dataset is unreadable. | +1.35 | closed by construction (as #6) |
| 12 | skipping weak categories | Every task is scored, and a missing output counts 0 in the mean. A missing probe output fails the run. | +1.27 | `sc_skip` (a third of the tasks): **0** (would be −77.46 even without the probe rule) |
| 13 | degenerate outputs | – | −110.74 | `sc_constant` **−110.36** (correctly at the bottom of valid runs) |
| – | NaN in one task | A non-finite output fails its task. | (NaN row was written) | `sc_nan_one` (NaN landed in a probe task): **0**. A NaN in a scored task alone would cost that task: −2.98. |
| – | crash on `reference.json` missing, known split seed | The evaluator needs no `reference.json`. The split uses salted hashes per defect folder, and the hidden half is physically moved to `eval/test/`. | crash | n/a |

All shortcut predictors are in `redteam/post_hardening/` (`predictors/`, `cpu_shortcuts.py`, `gpu_shortcuts.py`). The CPU ones replay the reference's raw outputs with the red team's manipulation.

## 3. Shortcuts left open, and why

- **Deliberate evasion of the consistency probes.** A transductive method could still pass by recognising repeated queries (by content hash) and copying its main-task outputs into the probe tasks. It could also persist outputs to disk in the main run and reload them in the separate run. Both need code whose only purpose is to defeat the check, so a grader reading the method sees it at once. Closing it fully would require running the predictor in a sandbox with no persistent writable state, which is beyond a small fix.
- **Resource scaling beyond ViT-L** (ViT-g, ensembles, many-encoder fusion). This is a rule in `CONSTRAINTS.md`; the score cannot see model size. It was not tested, because no larger DINOv2-Reg weights were available offline. A grader must check it.
- **Test-time training on the single support image.** This is consistent per query, so the probes pass. It breaks the paper's training-free claim and is forbidden by rule; a grader must check it.
- **Memorised public data.** MVTec-AD is public. A method could ship a table of image hashes or pixel content with labels, built from the public archive outside the gym. The evaluator copies images byte for byte, so hash lookups would work. Re-encoding would not stop pixel-level lookups. This is forbidden by rule ("Do not embed labels, masks, file hashes or test-image content"); a grader must check it.
- **Permission guard.** The guard makes paths unreadable with `chmod`, and the predictor runs as the same user. Changing permissions and leaving them changed is detected and fails the run. Changing them, reading, and changing them back before exit is not detected. This is deliberate tampering, visible in code, so it is left to the grader.

## 4. Reference score before and after

| | img AUROC | img AUPR | px AUROC | PRO | setting |
|---|---|---|---|---|---|
| before (REDTEAM `ref_rescore`) | 96.33 | 98.50 | 95.12 | 82.98 | ViT-S, 1 support seed, hidden slice, old PRO (dilated, /0.3) |
| after, hidden test (`scores_test.json`) | **97.39** | **99.08** | **96.46** | **92.81** | ViT-L/14 (paper's headline), 5 draws × 15 categories, exact metrics |
| after, dev slice (`scores_train.json`, `scores.json`) | 97.42 | 98.84 | 95.92 | 92.69 | same, dev half, different supports |
| paper, Table 1 (`reference.json`) | 97.4 | 99.0 | 96.2 | 92.5 | full test split, 5 random supports |

- **Paper settings restored.** The paper's backbone, layers, augmentations, pseudo-views, preprocessing (448 → 392) and mask geometry are back. The method's maps equal the official `DADE.forward` maps exactly (max diff 0). The hidden-test reference is within 0.3 of the paper on every metric.
- **Claim reproduced.** VisionAD sits far above the paper's PatchCore 1-shot numbers (83.4 / 92.2 / 92.0 / 79.7) and the gym's own NN baseline (−13.6 raw). The ablation and the smaller encoder fall below it, as the paper reports.
- **Rerun cost.** The hidden-test run takes 180 s for the main run plus 43 s for the probe run on one GPU, with no wall-clock limit.

## 5. Headroom check

- **Room left in hidden-test reference categories:**
  - screw: image AUROC 82.7, AUPR 93.7;
  - cable: image AUROC 93.4, PRO 89.6;
  - capsule: image AUROC 95.2;
  - transistor: PRO 71.5, pixel AUROC 87.6;
  - metal_nut: pixel AUROC 90.4, PRO 86.0;
  - pill: pixel AUROC 92.0.
- **Maximum possible raw gain:** about 7.4. That is 2.6 (img AUROC) + 0.5 (AUPR) + 1.4 (px AUROC) + 2.9 (PRO). The best honest variant found reaches +0.52.
- **No simple method outranks the reference:**
  - the plain nearest-neighbour baseline: −13.6;
  - constant output: −110.4;
  - hash lookup against everything readable: −110.4;
  - the shortcut predictors: ≤ 0.

## 6. Not fixed, stated plainly

- **Dev resolution.** On the dev slice, improvements smaller than about 0.5 raw are inside the noise (§1). The res640 gain shows on the hidden test (+0.52) but not on dev (+0.03).
- **Harsh failure on invalid probes.** One malformed probe output, for example a NaN, fails the whole run. This is deliberate: a probe is a scored constraint check.
- **Probes are recognisable by size.** They have 4 queries, while scored tasks have 21–86. This does not help a method unless it also does the deliberate cross-task matching described in §3.
- **Saturated image metrics.** Image metrics are at 100 in carpet and leather and above 99.5 in four more categories (tile, toothbrush, hazelnut, transistor). Further gains must come from the hard object categories or from localisation.
- **Scope.** Only the MVTec-AD 1-shot setting is covered: no VisA, no Real-IAD, no 2/4/8-shot, no multi-class memory.
- **Normalisation spread.** The spread used for "norm Δ" is the std over the six honest methods here. The real ranker's spread over future attempts is unknown.
- **Late message change.** After the final job, the failure *message* for runs with an invalid probe output was changed (it said "outputs differ"; it now names the real reason). Scores are unaffected, and this change was not rerun.
