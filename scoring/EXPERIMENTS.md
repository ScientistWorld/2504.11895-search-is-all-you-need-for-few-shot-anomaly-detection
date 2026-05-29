# Experiment Overview

## MVTec-AD 1-Shot Category Suite

This suite tests few-shot industrial inspection on each of the 15 MVTec-AD categories: carpet, grid, leather, tile, wood, bottle, cable, capsule, hazelnut, metal_nut, pill, screw, toothbrush, transistor, and zipper. Each experiment gives a method a single normal reference image from the category and evaluates on that category's full test split.

The suite measures both image-level anomaly detection and pixel-level defect localization. It also records the support-image budget and training-step count so that future improvements cannot come from using more normal examples or adding supervised training.

The individual experiment keys are `mvtec_<category>_1shot`, matching `scoring/reference.json` and the expected prediction-artifact directories under `outputs/`.
