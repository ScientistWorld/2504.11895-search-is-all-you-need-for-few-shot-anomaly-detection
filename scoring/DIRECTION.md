# Research Direction

## Research Problem

The problem is few-shot visual anomaly detection for industrial inspection: identify and localise defects in images of a product class, given one defect-free reference image and no defective examples.

## Core Direction

Improve detection and localisation in the one-shot, training-free, per-query setting. Promising directions:
- make better use of the single reference image;
- find better representations for comparing a query to it, within the model-size budget;
- improve how local evidence becomes image scores and maps;
- improve robustness across object and texture categories and across the choice of reference image.

The weakest categories and the localisation metrics leave the most headroom (see `scoring/breakdown_train.json`).

## Approach Scope

In scope is any change to how a predictor turns a task's support image and each query into an anomaly score and map, as long as it satisfies `scoring/CONSTRAINTS.md`. That includes:
- preprocessing;
- feature extraction from frozen generic models;
- matching;
- scoring and aggregation;
- post-processing of each map.

## Out of Bounds

- More reference images, including the train split or other categories.
- Using the other test images: transductive or batch statistics, or state carried across runs.
- Training or fine-tuning on MVTec, or test-time training.
- Models trained on industrial anomaly data.
- Larger backbones or ensembles beyond the reference scale.
- Reading the dataset, labels, masks or evaluator.
