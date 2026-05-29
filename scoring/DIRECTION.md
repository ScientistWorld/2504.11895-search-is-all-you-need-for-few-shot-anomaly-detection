# Research Direction

## Research Problem

This benchmark concerns few-shot visual anomaly detection for industrial inspection. The question is how to identify and localize defects when only a tiny number of normal reference images are available and anomalous examples are unavailable during setup.

## Core Contribution

The paper's contribution is a training-free visual search approach for anomaly detection. Future improvements should work within the same problem setting: using normal visual references to score test images and produce localization maps under strict support constraints.

## Approach Scope

In-bounds work may change feature aggregation, reference selection, visual memory construction, augmentation, distance scoring, normalization, or map/image-score aggregation, as long as the method remains a few-shot visual anomaly detector evaluated under the same support and data protocol.

## Out of Bounds

Switching to supervised anomaly classifiers trained on defect labels is out of scope for the default target. Using more support images, external labeled defect data, or the test set for tuning is also out of scope. Larger backbones or ensembles should be reported as separate resource-scaled experiments rather than as direct improvements on the default score.
