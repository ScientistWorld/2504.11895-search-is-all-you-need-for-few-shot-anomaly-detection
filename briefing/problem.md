# Problem Definition

## Research Question

Detect and localize visual anomalies in industrial inspection images when only a very small number of normal reference images are available for each object class. The task is few-shot anomaly detection: each test image must receive an image-level anomaly score and a pixel-level anomaly heatmap.

## Why It Matters

Industrial inspection systems often cannot collect many defect-free examples and may have no examples of defects before deployment. A useful solution should work with one or a few normal support images and avoid per-class retraining costs.

## Success Criteria

A successful system assigns higher image scores to defective images than to normal images, produces heatmaps that align with annotated defect masks, works under one-shot support, and preserves the few-shot/training-free constraints used by the benchmark.
