#!/usr/bin/env python3
"""Evaluate saved anomaly-detection prediction artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation
from skimage import measure
from sklearn.metrics import average_precision_score, roc_auc_score


WORKSPACE = Path(__file__).resolve().parents[1]
IMAGE_SUFFIXES = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}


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
    parser.add_argument("--data-root", default="data/downloads/mvtec_anomaly_detection")
    return parser.parse_args()


def image_path_to_str(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def canonical_test_images(category_root: Path) -> set[str]:
    test_root = category_root / "test"
    if not test_root.exists():
        raise FileNotFoundError(f"missing MVTec test directory: {test_root}")
    return {
        path.relative_to(test_root).as_posix()
        for path in sorted(test_root.glob("*/*"))
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    }


def relative_test_image_path(image_path: Path, category_root: Path) -> str:
    test_root = category_root / "test"
    try:
        return image_path.resolve().relative_to(test_root.resolve()).as_posix()
    except ValueError:
        if len(image_path.parts) < 2:
            raise ValueError(f"image path must include defect type and file name: {image_path}") from None
        return Path(image_path.parts[-2], image_path.name).as_posix()


def load_mvtec_ground_truth(
    image_paths: np.ndarray,
    metadata: dict[str, object],
    data_root: Path,
    mask_shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Load labels from MVTec files instead of trusting method-authored labels."""
    if metadata.get("dataset") != "MVTec-AD":
        raise ValueError(f"unsupported dataset in metadata: {metadata.get('dataset')!r}")
    category = metadata.get("category")
    if not category:
        raise ValueError("metadata must include an MVTec category")

    category_root = data_root / str(category)
    height, width = mask_shape
    expected_images = canonical_test_images(category_root)
    seen_images: list[str] = []
    image_labels: list[int] = []
    pixel_labels: list[np.ndarray] = []

    for raw_path in image_paths:
        image_path = Path(image_path_to_str(raw_path))
        relative_image = relative_test_image_path(image_path, category_root)
        if relative_image not in expected_images:
            raise ValueError(f"prediction artifact references non-MVTec test image: {image_path}")
        seen_images.append(relative_image)

        defect_type = Path(relative_image).parent.name
        if defect_type == "good":
            image_labels.append(0)
            pixel_labels.append(np.zeros((height, width), dtype=np.uint8))
            continue

        mask_path = category_root / "ground_truth" / defect_type / f"{Path(relative_image).stem}_mask.png"
        if not mask_path.exists():
            raise FileNotFoundError(f"missing MVTec ground-truth mask for {image_path}: {mask_path}")
        with Image.open(mask_path) as mask_image:
            mask = mask_image.convert("L").resize((width, height), Image.Resampling.NEAREST)
            pixel_labels.append((np.asarray(mask) > 0).astype(np.uint8))
        image_labels.append(1)

    seen_set = set(seen_images)
    if len(seen_images) != len(seen_set):
        raise ValueError("prediction artifact contains duplicate MVTec test images")
    if seen_set != expected_images:
        missing = sorted(expected_images - seen_set)[:5]
        extra = sorted(seen_set - expected_images)[:5]
        raise ValueError(
            "prediction artifact must cover each MVTec category test image exactly once; "
            f"missing examples={missing}, extra examples={extra}"
        )

    return np.asarray(image_labels, dtype=np.uint8), np.stack(pixel_labels, axis=0)


def support_count(metadata: dict[str, object], data_root: Path) -> float:
    category = metadata.get("category")
    if not category:
        raise ValueError("metadata must include category for support validation")
    shots = int(metadata.get("shots", 0))
    support_paths = metadata.get("support_paths")
    if not isinstance(support_paths, list) or not support_paths:
        raise ValueError("metadata must include non-empty support_paths")
    if len(support_paths) != shots:
        raise ValueError(f"metadata support_paths count {len(support_paths)} does not match shots={shots}")

    train_root = (data_root / str(category) / "train" / "good").resolve()
    for raw_path in support_paths:
        path = Path(str(raw_path)).resolve()
        try:
            path.relative_to(train_root)
        except ValueError:
            raise ValueError(f"support image is not under the category train/good split: {path}") from None
        if not path.exists():
            raise FileNotFoundError(f"support image recorded in metadata does not exist: {path}")
    return float(len(support_paths))


def main() -> None:
    args = parse_args()
    predictions_path = (WORKSPACE / args.predictions).resolve()
    metadata_path = (WORKSPACE / args.metadata).resolve()
    scores_path = (WORKSPACE / args.scores).resolve()
    data_root = (WORKSPACE / args.data_root).resolve()

    data = np.load(predictions_path, allow_pickle=False)
    image_scores = data["image_scores"].astype(np.float32)
    pixel_scores = data["pixel_scores"].astype(np.float32)
    image_paths = data["image_paths"]

    with metadata_path.open() as f:
        metadata = json.load(f)
    image_labels, pixel_labels = load_mvtec_ground_truth(
        image_paths,
        metadata,
        data_root,
        tuple(pixel_scores.shape[-2:]),
    )
    if len(image_labels) != len(image_scores) or len(pixel_labels) != len(pixel_scores):
        raise ValueError(
            f"prediction and ground-truth counts differ for {predictions_path}: "
            f"{len(image_scores)} scores vs {len(image_labels)} labels"
        )

    result = {
        "image_auroc": float(roc_auc_score(image_labels, image_scores) * 100.0),
        "image_aupr": float(average_precision_score(image_labels, image_scores) * 100.0),
        "pixel_auroc": float(roc_auc_score(pixel_labels.ravel(), pixel_scores.ravel()) * 100.0),
        "pixel_pro": float(compute_pro(pixel_labels, pixel_scores) * 100.0),
        "support_images": support_count(metadata, data_root),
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
