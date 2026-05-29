# Verification Report

## Initial Assessment

The workspace started at milestone `core_claim_plus`. That milestone remains justified: the saved MVTec-AD 1-shot artifacts cover all 15 categories, `scoring/scores.json` contains reproduced image-level and pixel-level metrics, and the active method path implements the paper's training-free few-shot anomaly detection procedure rather than a surrogate.

## Issues Found

- Minor: `scoring/TARGETS.md` used method-specific example output paths, which was unnecessary leakage for from-scratch users.
- Minor: `scoring/CONSTRAINTS.md` still described the old prediction artifact contract with method-authored labels and masks. The hardened evaluator now derives labels and masks from the MVTec files and only needs scores, maps, image paths, and metadata.
- Infrastructure: tracked root files `README.md` and `manifest.json` are mounted as read-only character devices, and `trajectory/` is mounted read-only with tracked log files absent. `git restore` cannot fix these because the paths are active mounts. This affects local `git status`, but not the benchmark code, evaluator, scoring files, scripts, data contract, or committed gym source.

## Fixes Applied

- Rewrote the target run example to use generic `<method>` output paths.
- Updated the constraints document to match the hardened evaluator's artifact contract.
- Verified that `scripts/download.sh` is self-contained, has no `shared/` references, and both external URLs resolve with HTTP 200:
  - MVTec-AD archive from Hugging Face
  - DINOv2-Reg ViT-Small weights from `dl.fbaipublicfiles.com`
- Re-ran `python validate.py`; all checks pass. The only warnings are heuristic train/test warnings caused by deterministic split RNG; manual inspection confirms those evaluators still read saved prediction artifacts.

## Final Judgment

The workspace is ready to serve as a research gym. The problem-facing documents are method-agnostic, the scoring suite covers the reproduced 15-category MVTec-AD 1-shot suite, evaluation reads saved prediction artifacts without importing `method/`, and the download path is portable. The live filesystem has uneditable mounted root artifacts, but those are outside the benchmark implementation and are documented above.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: only the MVTec-AD 1-shot category suite is reproduced; VisA, Real-IAD, multi-shot, one-for-all, and larger-backbone experiments remain unrun.
