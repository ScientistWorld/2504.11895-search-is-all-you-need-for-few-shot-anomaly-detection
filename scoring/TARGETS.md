# Evaluation Targets

## Primary: mvtec_capsule_1shot

Tests whether a method can detect anomalous capsule images and localize capsule defects in the one-shot MVTec-AD setting.

- **Primary metric:** `image_auroc` (higher is better)
- **Secondary quality metrics:** `image_aupr`, `pixel_auroc`, `pixel_pro` (higher is better)
- **Constraint metrics:** `support_images`, `training_steps` (lower is better)
- **How to run:** generate prediction artifacts in `outputs/visionad_mvtec_capsule_1shot/`, then run `bash scripts/evaluate.sh`

## Additional: mvtec_bottle_1shot

Tests the same one-shot industrial inspection target on a second MVTec-AD object category, with an easier image-level split but still meaningful localization metrics.

- **Primary metric:** `image_auroc` (higher is better)
- **Secondary quality metrics:** `image_aupr`, `pixel_auroc`, `pixel_pro` (higher is better)
- **Constraint metrics:** `support_images`, `training_steps` (lower is better)
- **How to run:** generate prediction artifacts in `outputs/visionad_mvtec_bottle_1shot/`, then run `bash scripts/evaluate.sh --predictions outputs/visionad_mvtec_bottle_1shot/predictions.npz --metadata outputs/visionad_mvtec_bottle_1shot/metadata.json --experiment mvtec_bottle_1shot`
