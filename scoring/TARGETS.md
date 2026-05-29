# Evaluation Targets

## MVTec-AD 1-Shot Category Suite

The benchmark evaluates one-shot industrial anomaly detection on all 15 MVTec-AD categories reported in the paper's per-category 1-shot table:

`mvtec_carpet_1shot`, `mvtec_grid_1shot`, `mvtec_leather_1shot`, `mvtec_tile_1shot`, `mvtec_wood_1shot`, `mvtec_bottle_1shot`, `mvtec_cable_1shot`, `mvtec_capsule_1shot`, `mvtec_hazelnut_1shot`, `mvtec_metal_nut_1shot`, `mvtec_pill_1shot`, `mvtec_screw_1shot`, `mvtec_toothbrush_1shot`, `mvtec_transistor_1shot`, and `mvtec_zipper_1shot`.

For each category:

- **Primary metric:** `pixel_pro` (higher is better)
- **Secondary quality metrics:** `image_auroc`, `image_aupr`, `pixel_auroc` (higher is better)
- **Constraint metrics:** `support_images`, `training_steps` (lower is better)
- **How to run:** generate prediction artifacts under `outputs/<method>_mvtec_<category>_1shot/`, then run `bash scripts/evaluate.sh --predictions outputs/<method>_mvtec_<category>_1shot/predictions.npz --metadata outputs/<method>_mvtec_<category>_1shot/metadata.json --experiment mvtec_<category>_1shot --method <method>`

The constraint metrics are part of the score because the paper's central claim is not only high detection quality, but high quality while remaining few-shot and training-free.
