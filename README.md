# Search is All You Need for Few-shot Anomaly Detection

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2504.11895"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2504.11895-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2504.11895](https://arxiv.org/abs/2504.11895) |
|:---|:---|
| **Domain** | Computer Vision / Industrial Anomaly Detection |
| **TL;DR** | VisionAD uses frozen visual foundation features plus nearest-neighbor patch search to perform few-shot anomaly detection without training. |

## Summary

The paper studies industrial anomaly detection when only one or a few normal support images are available. It argues that a training-free, vision-only nearest-neighbor search pipeline can beat more elaborate prompt-based or trained few-shot systems. The reproduction packages the official VisionAD implementation around MVTec-AD capsule 1-shot as the first core experiment, with the evaluator separated from the method code.

## Problem

Detect and localize visual anomalies in industrial inspection images when only a very small number of normal reference images are available for each object class. The task is few-shot anomaly detection: each test image must receive an image-level anomaly score and a pixel-level anomaly heatmap.

## The paper's method

VisionAD shows that a plain visual nearest-neighbor search pipeline can outperform more complex few-shot anomaly-detection systems when paired with strong frozen visual foundation features and carefully chosen augmentations.

## Key results of the paper

- On MVTec-AD 1-shot, the paper reports VisionAD mean image AUROC of 97.4 and image AUPR of 99.0.
- On the capsule category under 1-shot evaluation, the paper reports VisionAD image AUROC of 95.4 compared with PatchCore at 67.8.
- The reproduced environment starts with DINOv2-Reg ViT-Small for a cheaper smoke/core run while preserving the VisionAD computation.

## Run it

```bash
pip install sciworld
sw research 2504.11895 --mode innovate --agent claude-code
sw evaluate 2504.11895
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

