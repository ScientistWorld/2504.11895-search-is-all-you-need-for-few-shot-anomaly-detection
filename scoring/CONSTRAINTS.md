# Scientist Constraints

## Data

Use the provided MVTec-AD category data in `data/downloads/mvtec_anomaly_detection/`. Category test splits must not be used as support data, for threshold tuning, or for any optimization loop. The support budget for each benchmark target is exactly one normal training image selected by the fixed seed used in the reproduction scripts.

## Training Budget

The target setting is training-free few-shot anomaly detection. `training_steps` must remain zero for methods submitted to the default `mvtec_<category>_1shot` scores unless a new experiment is explicitly added with a different constraint.

## Model Resources

For direct comparison against the default score, use the same packaged pretrained image-encoder resource scale. Larger encoders, ensembles, extra pretraining data, or other substantial resource increases should be reported as separate experiments because resource scaling is not a direct methodological improvement under this benchmark target.

## Evaluation

Evaluation must use `scripts/evaluate.sh` on saved prediction artifacts. Do not edit labels, masks, or evaluator code to improve results. Prediction artifacts must include image-level anomaly scores, pixel-level anomaly maps, and image paths for the full test split of each evaluated category. The evaluator derives labels and masks from the dataset files rather than trusting method-authored labels.

## Compliance Checklist

- [ ] Uses only the provided MVTec-AD train/test data for the default targets
- [ ] Uses exactly one normal support image for each 1-shot experiment
- [ ] Does not train or tune on the category test splits
- [ ] Reports `training_steps` truthfully
- [ ] Evaluates through `scripts/evaluate.sh` without importing from `method/`
