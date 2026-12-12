#!/usr/bin/env python3
"""VisionAD predictor (the paper's training-free few-shot anomaly detector).

Implements the paper's pipeline on top of the official VisionAD/DADE code in
``method/VisionAD``:

* frozen DINOv2-Register ViT features (ViT-L/14 by default, the paper's
  default extractor), averaged over a group of intermediate layers
  (feature fusion; layers 4-18 for ViT-L as in the official code);
* a support memory expanded with three rotations and two flips of every
  support image (support augmentation);
* nearest-neighbour cosine patch search, anomaly = 1 - max similarity;
* three pseudo views applied identically to query and support (identity,
  vertical flip whose map is flipped back, positive clamp), maps summed
  (pseudo multi-view);
* bilinear upsampling to 256x256; image score = mean of the top 1% of the
  map.

Interface shared by every predictor the gym scores::

    python method/run_visionad.py TASKS_JSON OUT_DIR [options]

``TASKS_JSON`` lists tasks (support images + query images, paths relative to
the file). For every task this writes ``OUT_DIR/<task_id>.npz`` with
``image_scores`` [n] and ``pixel_scores`` [n, 256, 256] in query order.

Query features do not depend on the support images, so tasks that share the
same queries reuse them; the computed maps are identical to calling
``DADE.forward`` once per task, which is checked on the first batch.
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
from PIL import Image

os.environ.setdefault("XFORMERS_DISABLED", "1")

WORKSPACE = Path(__file__).resolve().parents[1]
OFFICIAL = WORKSPACE / "method" / "VisionAD"
MAP_SIZE = 256


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("tasks", help="tasks.json written by the evaluator")
    p.add_argument("out_dir", help="directory for <task_id>.npz outputs")
    p.add_argument("--encoder", default="dinov2reg_vit_large_14")
    p.add_argument("--layers", default="auto", help="comma-separated block indices, or 'auto'")
    p.add_argument("--image-size", type=int, default=448, help="resize side before the center crop")
    p.add_argument("--crop-size", type=int, default=392, help="center-crop side fed to the encoder")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-ratio", type=float, default=0.01, help="top fraction of map pixels for the image score")
    p.add_argument("--no-rotate", action="store_true", help="ablation: no support augmentation")
    p.add_argument("--views", type=int, default=3, choices=[1, 3], help="ablation: 1 = no pseudo multi-view")
    p.add_argument("--workers", type=int, default=-1)
    p.add_argument("--device", default="cuda")
    p.add_argument("--skip-official-check", action="store_true")
    return p.parse_args(argv)


def default_layers(encoder: str) -> list[int]:
    if "large" in encoder:
        return list(range(4, 19))
    if "base" in encoder or "small" in encoder:
        return list(range(2, 10))
    raise ValueError(f"no default layer policy for encoder {encoder!r}")


def import_official():
    sys.path.insert(0, str(OFFICIAL))
    cwd = os.getcwd()
    os.chdir(OFFICIAL)
    try:
        from dataset import get_data_transforms  # type: ignore
        from models.uad import DADE  # type: ignore
        from models.vit_encoder import load as load_encoder  # type: ignore
        from utils import color_jitter_batch, value_limit  # type: ignore
    finally:
        os.chdir(cwd)
    return get_data_transforms, DADE, load_encoder, color_jitter_batch, value_limit


class ImageList(torch.utils.data.Dataset):
    def __init__(self, paths: list[Path], transform) -> None:
        self.paths = paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> torch.Tensor:
        with Image.open(self.paths[i]) as im:
            return self.transform(im.convert("RGB"))


class VisionAD:
    """The paper's search procedure, built from the official DADE module."""

    def __init__(self, args: argparse.Namespace, device: torch.device) -> None:
        get_data_transforms, DADE, load_encoder, color_jitter_batch, value_limit = import_official()
        self.transform = get_data_transforms(args.image_size, args.crop_size)[0]
        layers = default_layers(args.encoder) if args.layers == "auto" else [int(x) for x in args.layers.split(",")]
        cwd = os.getcwd()
        os.chdir(OFFICIAL)
        try:
            encoder = load_encoder(args.encoder)
        finally:
            os.chdir(cwd)
        self.model = DADE(encoder=encoder, interested_layers=layers, rotate_supports=not args.no_rotate)
        self.model = self.model.to(device).eval()
        self.device = device
        self.max_ratio = args.max_ratio
        # (view transform, flip the map back along height)
        views = [(lambda x: x, False), (lambda x: color_jitter_batch(x, 0.9), True), (value_limit, False)]
        self.views = views[: args.views]
        self.official = (color_jitter_batch, value_limit)

    def load(self, paths: list[Path]) -> torch.Tensor:
        return torch.stack([ImageList(paths, self.transform)[i] for i in range(len(paths))]).to(self.device)

    @torch.no_grad()
    def features(self, x: torch.Tensor) -> torch.Tensor:
        """DADE.forward's feature path: blocks up to the last fused layer, mean over the fused
        layers, class and register tokens dropped, L2-normalised. Returns [B, P, C]."""
        m = self.model
        t = m.encoder.prepare_tokens(x)
        feats = []
        for i, blk in enumerate(m.encoder.blocks):
            if i > m.interested_layers[-1]:
                break
            t = blk(t)
            if i in m.interested_layers:
                feats.append(t)
        fused = m.fuse_feature(feats)[:, 1 + m.encoder.num_register_tokens:, :]
        return F.normalize(fused, dim=-1)

    @torch.no_grad()
    def memory(self, supports: torch.Tensor) -> torch.Tensor:
        """Support memory [K*A*P, C] for supports [K, 3, H, W], augmented as in DADE.forward."""
        s = supports.unsqueeze(0)
        if self.model.rotate_supports:
            aug = [s] + [torch.rot90(s, k=i + 1, dims=[-2, -1]) for i in range(3)]
            aug += [torch.flip(s, dims=[-2]), torch.flip(s, dims=[-1])]
            s = torch.cat(aug, dim=1)
        f = self.features(s.reshape(-1, *s.shape[2:]))
        return f.reshape(-1, f.shape[-1])

    def task_memories(self, supports: torch.Tensor) -> list[torch.Tensor]:
        return [self.memory(view(supports)) for view, _ in self.views]

    @torch.no_grad()
    def raw_maps(self, query_feats: list[torch.Tensor], memories: list[torch.Tensor]) -> torch.Tensor:
        """Summed pseudo-view nearest-neighbour distance maps at feature resolution [B, 1, h, w]."""
        total = None
        for (q, mem), (_, flip_back) in zip(zip(query_feats, memories), self.views):
            side = int(round(q.shape[1] ** 0.5))
            d = torch.min(1 - (q @ mem.transpose(0, 1)), dim=-1).values
            d = d.reshape(q.shape[0], 1, side, side)
            if flip_back:
                d = torch.flip(d, dims=[-2])
            total = d if total is None else total + d
        return total

    def finish(self, maps: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        maps = F.interpolate(maps, size=MAP_SIZE, mode="bilinear", align_corners=False)
        flat = maps.flatten(1)
        k = int(flat.shape[1] * self.max_ratio)
        scores = torch.sort(flat, dim=1, descending=True)[0][:, :k].mean(dim=1)
        return scores.cpu().numpy().astype(np.float32), maps[:, 0].cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def official_check(self, img: torch.Tensor, supports: torch.Tensor, mine: torch.Tensor) -> float:
        """Max |difference| between our maps and the official DADE.forward calls."""
        color_jitter_batch, value_limit = self.official
        s = supports.unsqueeze(0)
        ref = self.model(img, s, True, False)
        if len(self.views) == 3:
            a1 = self.model(color_jitter_batch(img, 0.9), color_jitter_batch(s, 0.9), True, False, aug=1)
            a2 = self.model(value_limit(img), value_limit(s), True, False, aug=2)
            ref = ref + torch.flip(a1, dims=[-2]) + a2
        return float((ref - mine).abs().max())


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    tasks_path = Path(args.tasks).resolve()
    root = tasks_path.parent
    spec = json.loads(tasks_path.read_text())
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    ad = VisionAD(args, device)
    workers = args.workers if args.workers >= 0 else min(4, len(os.sched_getaffinity(0)))

    groups: dict[tuple[str, ...], list[dict]] = {}
    for task in spec["tasks"]:
        groups.setdefault(tuple(task["queries"]), []).append(task)

    checked = args.skip_official_check
    for g, (queries, tasks) in enumerate(groups.items()):
        memories = {t["task_id"]: ad.task_memories(ad.load([root / s for s in t["support"]])) for t in tasks}
        loader = torch.utils.data.DataLoader(
            ImageList([root / q for q in queries], ad.transform),
            batch_size=args.batch_size, shuffle=False, num_workers=workers, pin_memory=device.type == "cuda",
        )
        img_scores = {t["task_id"]: [] for t in tasks}
        pix_scores = {t["task_id"]: [] for t in tasks}
        for img in loader:
            img = img.to(device, non_blocking=True)
            qf = [ad.features(view(img)) for view, _ in ad.views]
            for t in tasks:
                maps = ad.raw_maps(qf, memories[t["task_id"]])
                if not checked:
                    supports = ad.load([root / s for s in t["support"]])
                    diff = ad.official_check(img, supports, maps)
                    print(f"official DADE.forward check: max |diff| = {diff:.2e}", flush=True)
                    if diff > 1e-3:
                        raise RuntimeError(f"maps differ from the official DADE.forward by {diff}")
                    checked = True
                s, m = ad.finish(maps)
                img_scores[t["task_id"]].append(s)
                pix_scores[t["task_id"]].append(m)
        for t in tasks:
            np.savez(out_dir / f"{t['task_id']}.npz",
                     image_scores=np.concatenate(img_scores[t["task_id"]]),
                     pixel_scores=np.concatenate(pix_scores[t["task_id"]]))
        print(f"group {g + 1}/{len(groups)}: {len(queries)} queries x {len(tasks)} tasks done", flush=True)


if __name__ == "__main__":
    main()
