#!/usr/bin/env python3
"""Run VisionAD on MVTec-AD and write prediction artifacts.

This is a thin wrapper around the official VisionAD implementation in
``method/VisionAD``. It preserves the paper's training-free DADE computation:
frozen DINOv2-Reg features, multi-layer feature fusion, support augmentation,
pseudo multi-view query scoring, nearest-neighbor patch search, and top-1%
image scoring. Metrics are intentionally not computed here; ``eval/`` reads
the saved artifacts and scores any method that follows the same output format.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from tqdm import tqdm


os.environ.setdefault("XFORMERS_DISABLED", "1")

WORKSPACE = Path(__file__).resolve().parents[1]
OFFICIAL = WORKSPACE / "method" / "VisionAD"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data/downloads/mvtec_anomaly_detection")
    parser.add_argument("--category", default="capsule")
    parser.add_argument("--shots", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--encoder", default="dinov2reg_vit_small_14")
    parser.add_argument("--layers", default="auto")
    parser.add_argument("--image-size", type=int, default=448)
    parser.add_argument("--crop-size", type=int, default=392)
    parser.add_argument("--resize-mask", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-dir", default="outputs/visionad_mvtec_capsule_1shot")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def default_layers(encoder: str) -> list[int]:
    if "large" in encoder:
        return list(range(4, 19))
    if "base" in encoder or "small" in encoder:
        return list(range(2, 10))
    raise ValueError(f"No default layer policy for encoder {encoder!r}")


def import_official_modules():
    sys.path.insert(0, str(OFFICIAL))
    cwd = os.getcwd()
    os.chdir(OFFICIAL)
    try:
        from dataset import MVTecDataset, get_data_transforms  # type: ignore
        from models.uad import DADE  # type: ignore
        from models.vit_encoder import load as load_encoder  # type: ignore
        from utils import color_jitter_batch, value_limit  # type: ignore
    finally:
        os.chdir(cwd)
    return MVTecDataset, get_data_transforms, DADE, load_encoder, color_jitter_batch, value_limit


def image_scores_from_maps(anomaly_map: torch.Tensor, max_ratio: float = 0.01) -> torch.Tensor:
    flat = anomaly_map.flatten(1)
    topk = max(1, int(flat.shape[1] * max_ratio))
    return torch.sort(flat, dim=1, descending=True)[0][:, :topk].mean(dim=1)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    layers = default_layers(args.encoder) if args.layers == "auto" else [int(x) for x in args.layers.split(",")]

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    MVTecDataset, get_data_transforms, DADE, load_encoder, color_jitter_batch, value_limit = import_official_modules()

    data_root = (WORKSPACE / args.data_root).resolve()
    category_root = data_root / args.category
    if not category_root.exists():
        raise FileNotFoundError(f"Missing MVTec category directory: {category_root}")

    data_transform, gt_transform = get_data_transforms(args.image_size, args.crop_size)
    test_dataset = MVTecDataset(str(category_root), data_transform, gt_transform, "test")
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )

    support_dataset = ImageFolder(root=str(category_root / "train"), transform=data_transform)
    support_generator = torch.Generator().manual_seed(args.seed)
    support_indices = torch.randperm(len(support_dataset), generator=support_generator)[: args.shots].tolist()
    support_images = [support_dataset[index][0] for index in support_indices]
    supports = torch.stack(support_images, dim=0)
    supports = supports.unsqueeze(dim=0).to(device)

    cwd = os.getcwd()
    os.chdir(OFFICIAL)
    try:
        encoder = load_encoder(args.encoder)
    finally:
        os.chdir(cwd)
    model = DADE(encoder=encoder, interested_layers=layers, rotate_supports=True).to(device).eval()

    pixel_labels: list[np.ndarray] = []
    pixel_scores: list[np.ndarray] = []
    image_labels: list[np.ndarray] = []
    image_scores: list[np.ndarray] = []
    image_paths: list[str] = []

    memorize_supports = True
    use_memory = False
    with torch.no_grad():
        for img, gt, label, img_path in tqdm(test_loader, desc=f"VisionAD {args.category}"):
            img = img.to(device, non_blocking=True)

            anomaly_map_ori = model(img, supports, memorize_supports, use_memory)

            img_aug1 = color_jitter_batch(img, 0.9)
            supports_aug1 = color_jitter_batch(supports, 0.9)
            anomaly_map_aug1 = model(img_aug1, supports_aug1, memorize_supports, use_memory, aug=1)
            anomaly_map_aug1 = torch.flip(anomaly_map_aug1, dims=[-2])

            img_aug2 = value_limit(img)
            supports_aug2 = value_limit(supports)
            anomaly_map_aug2 = model(img_aug2, supports_aug2, memorize_supports, use_memory, aug=2)

            anomaly_map = anomaly_map_ori + anomaly_map_aug1 + anomaly_map_aug2
            memorize_supports = False
            use_memory = True

            if args.resize_mask:
                anomaly_map = F.interpolate(
                    anomaly_map,
                    size=args.resize_mask,
                    mode="bilinear",
                    align_corners=False,
                )
                gt = F.interpolate(gt, size=args.resize_mask, mode="nearest")

            gt = gt.bool()
            if gt.shape[1] > 1:
                gt = torch.max(gt, dim=1, keepdim=True)[0]

            scores = image_scores_from_maps(anomaly_map, max_ratio=0.01)
            pixel_labels.append(gt[:, 0].cpu().numpy().astype(np.uint8))
            pixel_scores.append(anomaly_map[:, 0].cpu().numpy().astype(np.float32))
            image_labels.append(label.cpu().numpy().astype(np.uint8))
            image_scores.append(scores.cpu().numpy().astype(np.float32))
            image_paths.extend(img_path)

    output_dir = (WORKSPACE / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / "predictions.npz",
        pixel_labels=np.concatenate(pixel_labels, axis=0),
        pixel_scores=np.concatenate(pixel_scores, axis=0),
        image_labels=np.concatenate(image_labels, axis=0),
        image_scores=np.concatenate(image_scores, axis=0),
        image_paths=np.array(image_paths),
    )

    support_paths = [support_dataset.samples[index][0] for index in support_indices]
    metadata = {
        "dataset": "MVTec-AD",
        "category": args.category,
        "shots": args.shots,
        "seed": args.seed,
        "encoder": args.encoder,
        "layers": layers,
        "image_size": args.image_size,
        "crop_size": args.crop_size,
        "resize_mask": args.resize_mask,
        "support_paths": support_paths[: args.shots],
        "support_indices": support_indices,
        "support_images": args.shots,
        "training_steps": 0,
        "algorithm": "VisionAD/DADE nearest-neighbor patch search",
    }
    with (output_dir / "metadata.json").open("w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Wrote {output_dir / 'predictions.npz'}")


if __name__ == "__main__":
    main()
