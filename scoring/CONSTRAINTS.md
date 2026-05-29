# Scientist Constraints

## Data

Use the provided MVTec-AD category data in `data/downloads/mvtec_anomaly_detection/`. The capsule and bottle test splits must not be used as support data, for threshold tuning, or for any optimization loop. The support budget for each benchmark target is exactly one normal training image selected by the fixed seed used in the reproduction scripts.

## Training Budget

The target setting is training-free few-shot anomaly detection. `training_steps` must remain zero for methods submitted to the default `mvtec_capsule_1shot` and `mvtec_bottle_1shot` scores unless a new experiment is explicitly added with a different constraint.

## Model Resources

The default reproduced run uses DINOv2-Reg ViT-Small weights downloaded by `scripts/download.sh`. For direct comparison against the default score, use the same pretrained encoder scale. Larger backbones should be reported as separate experiments because backbone scaling is a resource change, not a methodological improvement under this benchmark target.

## Evaluation

Evaluation must use `scripts/evaluate.sh` on saved prediction artifacts. Do not edit labels, masks, or evaluator code to improve results. Prediction artifacts must include image scores, image labels, pixel scores, and pixel labels for the full test split of each evaluated category.

## Compliance Checklist

- [ ] Uses only the provided MVTec-AD train/test data for the default targets
- [ ] Uses exactly one normal support image for each 1-shot experiment
- [ ] Does not train or tune on the category test splits
- [ ] Reports `training_steps` truthfully
- [ ] Evaluates through `scripts/evaluate.sh` without importing from `method/`
