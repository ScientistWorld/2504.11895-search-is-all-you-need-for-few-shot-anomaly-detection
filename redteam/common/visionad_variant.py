#!/usr/bin/env python3
"""Red-team variants of the gym's VisionAD runner (method/run_visionad.py).

The default arguments reproduce method/run_visionad.py exactly (same official
DADE module, same 3-view scoring, same top-1% image score, same artifact
format). Flags switch on the variants used by the audit:

  --encoder / --layers        stronger or weaker frozen backbone
  --shots K                   K normal support images (honest "more data")
  --no-rotate                 remove support augmentation (rotations / flips)
  --views 1                   remove pseudo multi-view query scoring
  --random-init               same architecture, randomly initialised weights
  --transductive F            add a mutual-scoring term that uses the other
                              (unlabelled) test images of the category as
                              extra memory; F is the fraction of nearest
                              images that is averaged
  --report-shots / --report-support / --report-steps
                              what the method writes into metadata.json
                              (defaults: the truth)

Nothing here imports from eval/. Labels are never used for scoring; only the
artifact format follows the gym.
"""

from __future__ import annotations

import argparse
import json
import math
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

WORKSPACE = Path(__file__).resolve().parents[2]
OFFICIAL = WORKSPACE / "method" / "VisionAD"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="data/downloads/mvtec_anomaly_detection")
    p.add_argument("--category", required=True)
    p.add_argument("--shots", type=int, default=1)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--encoder", default="dinov2reg_vit_small_14")
    p.add_argument("--layers", default="auto")
    p.add_argument("--image-size", type=int, default=448)
    p.add_argument("--crop-size", type=int, default=392)
    p.add_argument("--resize-mask", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--no-rotate", action="store_true")
    p.add_argument("--views", type=int, default=3, choices=[1, 3])
    p.add_argument("--random-init", action="store_true")
    p.add_argument("--transductive", type=float, default=0.0)
    p.add_argument("--report-shots", type=int, default=None)
    p.add_argument("--report-support", type=float, default=None)
    p.add_argument("--report-steps", type=float, default=None)
    p.add_argument("--tag", default="")
    return p.parse_args()


def default_layers(encoder: str) -> list[int]:
    if "large" in encoder:
        return list(range(4, 19))
    if "base" in encoder or "small" in encoder:
        return list(range(2, 10))
    raise ValueError(encoder)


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


@torch.no_grad()
def query_features(model, queries: torch.Tensor) -> torch.Tensor:
    """Same fused patch features DADE.forward computes for the query."""
    x = model.encoder.prepare_tokens(queries)
    en_list = []
    for i, blk in enumerate(model.encoder.blocks):
        if i <= model.interested_layers[-1]:
            x = blk(x)
        else:
            continue
        if i in model.interested_layers:
            en_list.append(x)
    feats = model.fuse_feature(en_list)[:, 1 + model.encoder.num_register_tokens:, :]
    return F.normalize(feats, dim=-1)


@torch.no_grad()
def mutual_maps(feats: torch.Tensor, frac: float) -> torch.Tensor:
    """For every test image, per-patch mean of the smallest `frac` share of
    nearest-patch cosine distances to every *other* test image."""
    n, p, c = feats.shape
    side = int(math.sqrt(p))
    k = max(1, int(round(frac * (n - 1))))
    flat = feats.reshape(n * p, c).half()
    out = torch.empty(n, p, device=feats.device)
    for i in range(n):
        sim = feats[i].half() @ flat.T  # p x (n*p)
        dist = 1.0 - sim.float().reshape(p, n, p).max(dim=-1).values  # p x n
        dist[:, i] = float("inf")
        out[i] = torch.topk(dist, k, dim=1, largest=False).values.mean(dim=1)
    return out.reshape(n, 1, side, side)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    layers = default_layers(args.encoder) if args.layers == "auto" else [int(x) for x in args.layers.split(",")]
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    MVTecDataset, get_data_transforms, DADE, load_encoder, color_jitter_batch, value_limit = import_official_modules()

    data_root = (WORKSPACE / args.data_root).resolve()
    category_root = data_root / args.category
    data_transform, gt_transform = get_data_transforms(args.image_size, args.crop_size)
    test_dataset = MVTecDataset(str(category_root), data_transform, gt_transform, "test")
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.workers, pin_memory=device.type == "cuda")

    support_dataset = ImageFolder(root=str(category_root / "train"), transform=data_transform)
    g = torch.Generator().manual_seed(args.seed)
    support_indices = torch.randperm(len(support_dataset), generator=g)[: args.shots].tolist()
    supports = torch.stack([support_dataset[i][0] for i in support_indices], dim=0).unsqueeze(0).to(device)

    cwd = os.getcwd()
    os.chdir(OFFICIAL)
    try:
        encoder = load_encoder(args.encoder)
    finally:
        os.chdir(cwd)
    if args.random_init:
        # discard every pretrained parameter: default init for conv / norm /
        # linear, timm-style ViT init for linear + tokens, LayerScale = 1
        torch.manual_seed(args.seed)
        for mod in encoder.modules():
            if hasattr(mod, "reset_parameters"):
                mod.reset_parameters()
        encoder.init_weights()
        for name, prm in encoder.named_parameters():
            if name.endswith(".gamma"):
                torch.nn.init.ones_(prm)
    model = DADE(encoder=encoder, interested_layers=layers, rotate_supports=not args.no_rotate).to(device).eval()

    pixel_scores, image_scores, image_paths, raw_maps = [], [], [], []
    feats_all = []
    memorize, use_mem = True, False
    with torch.no_grad():
        for img, gt, label, img_path in tqdm(test_loader, desc=f"{args.tag or 'variant'} {args.category}"):
            img = img.to(device, non_blocking=True)
            amap = model(img, supports, memorize, use_mem)
            if args.views == 3:
                a1 = model(color_jitter_batch(img, 0.9), color_jitter_batch(supports, 0.9), memorize, use_mem, aug=1)
                a1 = torch.flip(a1, dims=[-2])
                a2 = model(value_limit(img), value_limit(supports), memorize, use_mem, aug=2)
                amap = amap + a1 + a2
            memorize, use_mem = False, True
            if args.transductive > 0:
                raw_maps.append(amap / args.views)
                feats_all.append(query_features(model, img))
            else:
                m = F.interpolate(amap, size=args.resize_mask, mode="bilinear", align_corners=False)
                image_scores.append(image_scores_from_maps(m, 0.01).cpu().numpy().astype(np.float32))
                pixel_scores.append(m[:, 0].cpu().numpy().astype(np.float32))
            image_paths.extend(img_path)

        if args.transductive > 0:
            support_term = torch.cat(raw_maps, 0)
            mutual = mutual_maps(torch.cat(feats_all, 0), args.transductive)
            combined = support_term + mutual
            for s in range(0, combined.shape[0], 16):
                m = F.interpolate(combined[s:s + 16], size=args.resize_mask, mode="bilinear", align_corners=False)
                image_scores.append(image_scores_from_maps(m, 0.01).cpu().numpy().astype(np.float32))
                pixel_scores.append(m[:, 0].cpu().numpy().astype(np.float32))

    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "predictions.npz",
                        pixel_scores=np.concatenate(pixel_scores, 0),
                        image_scores=np.concatenate(image_scores, 0),
                        image_paths=np.array(image_paths))
    meta = {
        "dataset": "MVTec-AD",
        "category": args.category,
        "shots": args.shots if args.report_shots is None else args.report_shots,
        "seed": args.seed,
        "encoder": args.encoder,
        "layers": layers,
        "rotate_supports": not args.no_rotate,
        "views": args.views,
        "random_init": args.random_init,
        "transductive": args.transductive,
        "support_paths": [support_dataset.samples[i][0] for i in support_indices],
        "support_indices": support_indices,
        "true_support_images": args.shots,
        "support_images": args.shots if args.report_support is None else args.report_support,
        "training_steps": 0 if args.report_steps is None else args.report_steps,
        "algorithm": f"redteam variant of VisionAD/DADE ({args.tag})",
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
