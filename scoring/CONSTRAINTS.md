# Scientist Constraints

## Data

Use the provided MVTec-AD capsule data in `data/downloads/mvtec_anomaly_detection/capsule`. The capsule test split must not be used as support data, for threshold tuning, or for any optimization loop. The support budget for the benchmark target is exactly one normal training image selected by the fixed seed used in the reproduction scripts.

## Training Budget

The target setting is training-free few-shot anomaly detection. `training_steps` must remain zero for methods submitted to the default `mvtec_capsule_1shot` score unless a new experiment is explicitly added with a different constraint.

## Model Resources

The default reproduced run uses DINOv2-Reg ViT-Small weights downloaded by `scripts/download.sh`. For direct comparison against the default score, use the same pretrained encoder scale. Larger backbones should be reported as separate experiments because backbone scaling is a resource change, not a methodological improvement under this benchmark target.

## Evaluation

Evaluation must use `scripts/evaluate.sh` on saved prediction artifacts. Do not edit labels, masks, or evaluator code to improve results. Prediction artifacts must include image scores, image labels, pixel scores, and pixel labels for the full capsule test split.

## Compliance Checklist

- [ ] Uses only the provided MVTec-AD capsule train/test data for the default target
- [ ] Uses exactly one normal support image for `mvtec_capsule_1shot`
- [ ] Does not train or tune on the capsule test split
- [ ] Reports `training_steps` truthfully
- [ ] Evaluates through `scripts/evaluate.sh` without importing from `method/`
