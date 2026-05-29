# Evaluation Targets

## Primary: mvtec_capsule_1shot

Tests whether a method can detect anomalous capsule images and localize capsule defects in the one-shot MVTec-AD setting.

- **Primary metric:** `image_auroc` (higher is better)
- **Secondary quality metrics:** `image_aupr`, `pixel_auroc`, `pixel_pro` (higher is better)
- **Constraint metrics:** `support_images`, `training_steps` (lower is better)
- **How to run:** generate prediction artifacts in `outputs/visionad_mvtec_capsule_1shot/`, then run `bash scripts/evaluate.sh`
