# Experiment Overview

## `mvtec_1shot`: one-shot anomaly detection and localisation on MVTec-AD

**Question.** Given a single defect-free image of an industrial object or texture, can a detector:
- tell defective test images of that class from normal ones;
- mark where the defects are?

It must do this with no defective examples, no training on the class, and nothing to learn from beyond the one reference image.

**Coverage.** The experiment covers all 15 MVTec-AD categories: 10 rigid or deformable objects and 5 textures. Defect types range from large structural damage to small surface flaws. Each category is tested with five different reference images, so a result reflects robustness to which normal image happens to be available, not one lucky draw. The scored images are a hidden half of the official test split.

**Benefit side.** Four quality measures, all to be maximised:
- image-level ranking quality: AUROC, the primary metric;
- image-level average precision;
- pixel-level ranking quality: pixel AUROC;
- per-defect-region coverage at low false-positive rates: PRO. A method cannot do well on PRO by finding only the largest defects.

**Constraint side.** The paper's claim is high quality while staying one-shot and training-free. The evaluator enforces the constraint by construction rather than as a scored number:
- each task contains exactly one reference image;
- a test image's outputs must not depend on the other test images;
- the dataset and the evaluator are unreadable while a method runs.

The remaining limits are rules in `CONSTRAINTS.md`: no training on MVTec, frozen generic pretrained models, and the reference model scale. A method that breaks a checked constraint scores 0.

**What a better score means.** A higher rank means better detection and localisation from one normal image, at the same data budget and model scale as the reference.
