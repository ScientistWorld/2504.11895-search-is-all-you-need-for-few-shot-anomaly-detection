# Evaluation

## Metrics

Image-level detection is measured with AUROC and average precision (reported as image AUPR). Pixel-level localization is measured with pixel AUROC and PRO, where PRO integrates per-region overlap over low false-positive rates. Higher is better for all four quality metrics.

Constraint metrics track the support budget and training cost. `support_images` is the number of normal reference images provided for the class, and `training_steps` is the number of optimization steps used before evaluation. Lower is better for both constraints.

## Baselines and Targets

The reference benchmark records the paper's reported MVTec-AD 1-shot numbers for PatchCore and VisionAD on capsule and bottle. Capsule is the first core target because the paper reports a large image-level gap there; bottle adds a second independently downloadable category to check that the same evaluation pipeline covers another object class.

## Evaluation Protocol

Use the official MVTec-AD class layout. For each category experiment, select one normal training image as support with a fixed random seed, evaluate all test images for that category, resize prediction masks to 256x256 for pixel metrics, and compute scores from saved prediction artifacts. Evaluation code must not import from the method implementation.
