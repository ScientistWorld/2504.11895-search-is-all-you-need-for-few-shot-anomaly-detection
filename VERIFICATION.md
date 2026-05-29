# Verification Report

## Initial Assessment

The workspace started at milestone `core_claim_plus`. That milestone is justified: the official implementation path has been run on saved MVTec-AD 1-shot artifacts for all 15 categories, and `scoring/scores.json` records reproduced image-level and pixel-level metrics against paper-reported references.

## Issues Found

- Minor: several method-agnostic or method-safe documents contained stale two-category wording or explicit method/resource details that would leak solution information to from-scratch agents.
- Minor: `eval/__init__.py` named the reproduced method even though `eval/` should describe generic prediction artifacts.
- Minor: `python validate.py --compare` reports warnings for `eval/train/` and `eval/test/` because they use a deterministic RNG for train/test slicing. Manual inspection confirms these evaluators read saved prediction artifacts and do not import or rerun the method.
- Local environment limitation: `scripts/evaluate.sh` could not be executed in the login-node Python because `numpy` is not installed there. The container setup installs `numpy`, `scipy`, `scikit-learn`, and `scikit-image` through `environment/setup.sh`, so this is not expected to affect job/container execution.

## Fixes Applied

- Removed method names, architecture/resource details, and stale capsule/bottle-only wording from `briefing/evaluation.md`, `scoring/EXPERIMENTS.md`, `scoring/CONSTRAINTS.md`, and `scoring/DIRECTION.md`.
- Made the `eval/` package docstring method-agnostic.
- Verified that both URLs in `scripts/download.sh` resolve with HTTP 200:
  - MVTec-AD archive from Hugging Face
  - pretrained image-encoder weights from `dl.fbaipublicfiles.com`
- Re-ran `python validate.py --compare`; all checks pass, with only the noted train/test RNG warnings.
- Removed generated `__pycache__` directories from the workspace.

## Final Judgment

The workspace is ready to serve as a research gym. The problem/evaluation documents are method-agnostic, the scoring suite covers all 15 reproduced MVTec-AD 1-shot category experiments, the evaluator reads saved artifacts rather than importing `method/`, and the download script is self-contained and free of `shared/` paths.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: only the MVTec-AD 1-shot category suite is reproduced; VisA, Real-IAD, multi-shot, and larger-resource experiments remain unrun.
