# Reproduction Checklist

## Briefing
- [x] `briefing/problem.md` (method-agnostic)
- [x] `briefing/evaluation.md` (method-agnostic)
- [x] `briefing/method.md`
- [x] `briefing/overview.md`

## Scoring
- [x] `scoring/reference.json` — paper's reported numbers
- [x] Workspace validated via `python validate.py`
- [x] `scoring/scores_train.json` / `scores_test.json` (and `scores.json`) — reproduced reference on the dev and hidden slices
- [x] `scoring/EXPERIMENTS.md`
- [x] `scoring/TARGETS.md`
- [x] `scoring/CONSTRAINTS.md`
- [x] `scoring/DIRECTION.md`

## Code
- [x] Evaluation code in `eval/`
- [x] Method implementation in `method/`
- [x] Baseline implementation in `baseline/` (single-layer nearest-neighbour predictor; PatchCore numbers from the paper)

## Scripts
- [x] `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, `scripts/evaluate.sh`
- [x] `scripts/reproduce.sh`
- [x] `scripts/download.sh`
- [x] `scripts/baseline.sh`

## Environment
- [x] `environment/container.def` + `environment/setup.sh`

## Data
- [x] Dataset acquired for capsule core experiment
- [x] Dataset acquired for bottle expansion experiment
- [x] Full MVTec-AD archive acquired for all-category expansion
- [x] Pretrained DINOv2-Reg ViT-L/14 (reference) and ViT-S/14 weights fetched by `scripts/download.sh`

## Milestones
- [x] `method_runs`
- [x] `core_claim`
- [x] `core_claim_plus`
- [ ] `secondary_claims`
- [ ] `majority`
- [ ] `near_complete`
- [ ] `full`
