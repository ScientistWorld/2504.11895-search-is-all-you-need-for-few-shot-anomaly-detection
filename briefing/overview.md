# Overview

- **Paper ID:** 2504.11895
- **Title:** Search is All You Need for Few-shot Anomaly Detection
- **Domain:** Computer Vision / Industrial Anomaly Detection
- **TL;DR:** VisionAD uses frozen visual foundation features plus nearest-neighbour patch search to perform few-shot anomaly detection without training.

## Short Summary

The paper studies industrial anomaly detection when only one or a few normal support images are available. It argues that a training-free, vision-only nearest-neighbour search pipeline can beat more elaborate prompt-based or trained few-shot systems.

The gym reproduces the MVTec-AD 1-shot setting with the paper's own configuration:
- a DINOv2-Reg ViT-L/14 backbone;
- the paper's preprocessing;
- the official code path, checked to match the official model's maps exactly.

It is scored on a hidden half of every category's test split with five one-image support draws per category.

## Key Results

- The paper reports a mean MVTec-AD 1-shot image AUROC of 97.4, image AUPR of 99.0, pixel AUROC of 96.2 and PRO of 92.5 for VisionAD. PatchCore 1-shot is at 83.4 / 92.2 / 92.0 / 79.7.
- The gym's reference run under the hidden-test protocol is in `scoring/scores_test.json`. It is within 0.3 points of the paper on every metric (97.39 / 99.08 / 96.46 / 92.81), and far above a single-layer nearest-neighbour baseline.
- Headroom remains in hard categories (screw, transistor, metal_nut) and in the localisation metrics.
