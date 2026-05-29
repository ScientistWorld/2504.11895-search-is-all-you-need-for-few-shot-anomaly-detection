#!/usr/bin/env python3
"""Evaluate the held-out test slice of saved anomaly-detection predictions."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.ndimage import binary_dilation
from skimage import measure
from sklearn.metrics import average_precision_score, roc_auc_score


WORKSPACE = Path(__file__).resolve().parents[2]
SLICE = "test"
DEFAULT_SCORES = f"scoring/scores_{SLICE}.json"
DEFAULT_TRAIN_SCORES = "scoring/scores_train.json"
DEFAULT_SPLIT_SEED = 250411895


@dataclass(frozen=True)
class Artifact:
    predictions: Path
    metadata: Path
    experiment: str
    method: str


def compute_pro(masks: np.ndarray, scores: np.ndarray, max_fpr: float = 0.3, num_th: int = 200) -> float:
    """Per-region overlap AUC up to ``max_fpr``."""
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
    parser.add_argument("--predictions")
    parser.add_argument("--metadata")
    parser.add_argument("--experiment")
    parser.add_argument("--method")
    parser.add_argument("--scores", default=DEFAULT_SCORES)
    parser.add_argument("--outputs-root", default="outputs")
    parser.add_argument("--reference", default="scoring/reference.json")
    parser.add_argument("--train-scores", default=DEFAULT_TRAIN_SCORES)
    parser.add_argument("--split-seed", type=int, default=DEFAULT_SPLIT_SEED)
    return parser.parse_args()


def load_reference_experiments(reference_path: Path) -> set[str]:
    with reference_path.open() as f:
        reference = json.load(f)
    return set(reference.get("experiments", {}))


def experiment_from_metadata(metadata: dict[str, object]) -> str:
    if metadata.get("dataset") != "MVTec-AD":
        raise ValueError(f"unsupported dataset in metadata: {metadata.get('dataset')!r}")
    category = metadata.get("category")
    shots = metadata.get("shots", 1)
    return f"mvtec_{category}_{shots}shot"


def parse_method_name(output_dir: Path, experiment: str) -> str:
    suffix = f"_{experiment}"
    if output_dir.name.endswith(suffix):
        method = output_dir.name[: -len(suffix)]
        if method:
            return method
    raise ValueError(
        f"cannot infer method name from {output_dir}; expected directory name like <method>_{experiment}"
    )


def discover_artifacts(outputs_root: Path, reference_experiments: set[str]) -> dict[tuple[str, str], Artifact]:
    artifacts: dict[tuple[str, str], Artifact] = {}
    for predictions in sorted(outputs_root.glob("*/predictions.npz")):
        metadata_path = predictions.with_name("metadata.json")
        if not metadata_path.exists():
            continue
        with metadata_path.open() as f:
            metadata = json.load(f)
        experiment = experiment_from_metadata(metadata)
        if experiment not in reference_experiments:
            continue
        method = parse_method_name(predictions.parent, experiment)
        artifacts[(experiment, method)] = Artifact(predictions, metadata_path, experiment, method)
    return artifacts


def explicit_artifact(args: argparse.Namespace) -> Artifact | None:
    fields = [args.predictions, args.metadata, args.experiment, args.method]
    if not any(fields):
        return None
    if not all(fields):
        raise ValueError("--predictions, --metadata, --experiment, and --method must be provided together")
    return Artifact(
        (WORKSPACE / args.predictions).resolve(),
        (WORKSPACE / args.metadata).resolve(),
        args.experiment,
        args.method,
    )


def artifacts_from_train_scores(
    train_scores_path: Path, outputs_root: Path, reference_experiments: set[str]
) -> list[Artifact]:
    if not train_scores_path.exists():
        raise FileNotFoundError(
            f"{train_scores_path} does not exist; run scripts/evaluate_train.sh before the held-out test pass"
        )
    with train_scores_path.open() as f:
        train_scores = json.load(f)

    available = discover_artifacts(outputs_root, reference_experiments)
    requested: list[Artifact] = []
    missing: list[str] = []
    for experiment, experiment_payload in sorted(train_scores.get("experiments", {}).items()):
        for method in sorted(experiment_payload.get("results", {})):
            artifact = available.get((experiment, method))
            if artifact is None:
                missing.append(f"{experiment}/{method}")
            else:
                requested.append(artifact)

    if missing:
        raise FileNotFoundError(
            "missing prediction artifacts for train-scored method entries: " + ", ".join(missing)
        )
    if not requested:
        raise ValueError(f"no method entries found in {train_scores_path}")
    return requested


def stable_seed(seed: int, experiment: str) -> int:
    digest = hashlib.sha256(f"{seed}:{experiment}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def split_indices(labels: np.ndarray, split: str, seed: int, experiment: str) -> np.ndarray:
    rng = np.random.default_rng(stable_seed(seed, experiment))
    selected: list[np.ndarray] = []
    for label in sorted(np.unique(labels).tolist()):
        indices = np.flatnonzero(labels == label)
        rng.shuffle(indices)
        if len(indices) <= 1:
            raise ValueError(f"cannot split class {label!r} for {experiment}: only {len(indices)} example")
        train_count = max(1, min(len(indices) - 1, len(indices) // 2))
        if split == "train":
            selected.append(np.sort(indices[:train_count]))
        elif split == "test":
            selected.append(np.sort(indices[train_count:]))
        else:
            raise ValueError(f"unknown split {split!r}")
    return np.sort(np.concatenate(selected))


def evaluate_artifact(artifact: Artifact, split_seed: int) -> dict[str, float]:
    data = np.load(artifact.predictions, allow_pickle=False)
    image_labels = data["image_labels"].astype(np.uint8)
    image_scores = data["image_scores"].astype(np.float32)
    pixel_labels = data["pixel_labels"].astype(np.uint8)
    pixel_scores = data["pixel_scores"].astype(np.float32)

    indices = split_indices(image_labels, SLICE, split_seed, artifact.experiment)
    with artifact.metadata.open() as f:
        metadata = json.load(f)

    return {
        "image_auroc": float(roc_auc_score(image_labels[indices], image_scores[indices]) * 100.0),
        "image_aupr": float(average_precision_score(image_labels[indices], image_scores[indices]) * 100.0),
        "pixel_auroc": float(roc_auc_score(pixel_labels[indices].ravel(), pixel_scores[indices].ravel()) * 100.0),
        "pixel_pro": float(compute_pro(pixel_labels[indices], pixel_scores[indices]) * 100.0),
        "support_images": float(metadata.get("support_images", 0)),
        "training_steps": float(metadata.get("training_steps", 0)),
    }


def write_scores(scores_path: Path, rows: Iterable[tuple[Artifact, dict[str, float]]]) -> None:
    if scores_path.exists():
        with scores_path.open() as f:
            scores = json.load(f)
    else:
        scores = {"experiments": {}}

    for artifact, result in rows:
        scores.setdefault("experiments", {}).setdefault(artifact.experiment, {}).setdefault("results", {})[
            artifact.method
        ] = result

    scores_path.parent.mkdir(parents=True, exist_ok=True)
    with scores_path.open("w") as f:
        json.dump(scores, f, indent=2)


def main() -> None:
    args = parse_args()
    explicit = explicit_artifact(args)
    if explicit is None:
        reference_path = (WORKSPACE / args.reference).resolve()
        outputs_root = (WORKSPACE / args.outputs_root).resolve()
        train_scores_path = (WORKSPACE / args.train_scores).resolve()
        artifacts = artifacts_from_train_scores(
            train_scores_path, outputs_root, load_reference_experiments(reference_path)
        )
    else:
        artifacts = [explicit]

    rows = [(artifact, evaluate_artifact(artifact, args.split_seed)) for artifact in artifacts]
    scores_path = (WORKSPACE / args.scores).resolve()
    write_scores(scores_path, rows)
    print(json.dumps({artifact.experiment: {artifact.method: result} for artifact, result in rows}, indent=2))


if __name__ == "__main__":
    main()
