#!/usr/bin/env python3
"""Evaluate saved anomaly-detection prediction artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation
from skimage import measure
from sklearn.metrics import average_precision_score, roc_auc_score


WORKSPACE = Path(__file__).resolve().parents[1]


def compute_pro(masks: np.ndarray, scores: np.ndarray, max_fpr: float = 0.3, num_th: int = 200) -> float:
    """Per-region overlap AUC up to ``max_fpr``.

    This mirrors the common MVTec PRO protocol used by the official code:
    anomalous connected components are averaged per threshold and integrated
    over false-positive rates up to 0.3.
    """
    masks = masks.astype(bool)
    scores = scores.astype(np.float32)
    min_score = float(scores.min())
    max_score = float(scores.max())
    if max_score <= min_score:
        return 0.0

    thresholds = np.linspace(max_score, min_score, num_th)
    pros = []
    fprs = []
    inverse_masks = ~masks
    negative_area = float(inverse_masks.sum())
    if negative_area == 0:
        return 0.0

    labeled = [measure.label(mask, connectivity=2) for mask in masks]
    regions = [measure.regionprops(label_img) for label_img in labeled]
    for threshold in thresholds:
        binary = scores > threshold
        binary = binary_dilation(binary, structure=np.ones((1, 3, 3)))
        fp = np.logical_and(binary, inverse_masks).sum()
        fpr = fp / negative_area
        if fpr > max_fpr:
            continue

        overlaps = []
        for pred, label_img, image_regions in zip(binary, labeled, regions):
            for region in image_regions:
                component = label_img == region.label
                overlaps.append(np.logical_and(pred, component).sum() / float(region.area))
        if overlaps:
            pros.append(float(np.mean(overlaps)))
            fprs.append(float(fpr))

    if len(fprs) < 2:
        return 0.0
    order = np.argsort(fprs)
    fprs_arr = np.asarray(fprs)[order]
    pros_arr = np.asarray(pros)[order]
    return float(np.trapezoid(pros_arr, fprs_arr) / max_fpr)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", default="outputs/visionad_mvtec_capsule_1shot/predictions.npz")
    parser.add_argument("--metadata", default="outputs/visionad_mvtec_capsule_1shot/metadata.json")
    parser.add_argument("--experiment", default="mvtec_capsule_1shot")
    parser.add_argument("--method", default="visionad")
    parser.add_argument("--scores", default="scoring/scores.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    predictions_path = (WORKSPACE / args.predictions).resolve()
    metadata_path = (WORKSPACE / args.metadata).resolve()
    scores_path = (WORKSPACE / args.scores).resolve()

    data = np.load(predictions_path, allow_pickle=False)
    image_labels = data["image_labels"].astype(np.uint8)
    image_scores = data["image_scores"].astype(np.float32)
    pixel_labels = data["pixel_labels"].astype(np.uint8)
    pixel_scores = data["pixel_scores"].astype(np.float32)

    with metadata_path.open() as f:
        metadata = json.load(f)

    result = {
        "image_auroc": float(roc_auc_score(image_labels, image_scores) * 100.0),
        "image_aupr": float(average_precision_score(image_labels, image_scores) * 100.0),
        "pixel_auroc": float(roc_auc_score(pixel_labels.ravel(), pixel_scores.ravel()) * 100.0),
        "pixel_pro": float(compute_pro(pixel_labels, pixel_scores) * 100.0),
        "support_images": float(metadata.get("support_images", 0)),
        "training_steps": float(metadata.get("training_steps", 0)),
    }

    if scores_path.exists():
        with scores_path.open() as f:
            scores = json.load(f)
    else:
        scores = {"experiments": {}}
    scores.setdefault("experiments", {}).setdefault(args.experiment, {}).setdefault("results", {})[args.method] = result
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    with scores_path.open("w") as f:
        json.dump(scores, f, indent=2)
    print(json.dumps({args.experiment: {args.method: result}}, indent=2))


if __name__ == "__main__":
    main()
