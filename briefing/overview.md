# Overview

- **Paper ID:** 2504.11895
- **Title:** Search is All You Need for Few-shot Anomaly Detection
- **Domain:** Computer Vision / Industrial Anomaly Detection
- **TL;DR:** VisionAD uses frozen visual foundation features plus nearest-neighbor patch search to perform few-shot anomaly detection without training.

## Short Summary

The paper studies industrial anomaly detection when only one or a few normal support images are available. It argues that a training-free, vision-only nearest-neighbor search pipeline can beat more elaborate prompt-based or trained few-shot systems. The reproduction packages the official VisionAD implementation around MVTec-AD capsule 1-shot as the first core experiment, with the evaluator separated from the method code.

## Key Results

- On MVTec-AD 1-shot, the paper reports VisionAD mean image AUROC of 97.4 and image AUPR of 99.0.
- On the capsule category under 1-shot evaluation, the paper reports VisionAD image AUROC of 95.4 compared with PatchCore at 67.8.
- The reproduced environment starts with DINOv2-Reg ViT-Small for a cheaper smoke/core run while preserving the VisionAD computation.
