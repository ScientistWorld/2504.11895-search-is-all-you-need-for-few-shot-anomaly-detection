#!/usr/bin/env python3
"""GPU shortcut predictors for the post-hardening check (not part of the gym).

Both reuse the reference pipeline in method/run_visionad.py and add one
forbidden ingredient:

  fullshot      ignore the one-image budget: locate the support's category in
                data/downloads/mvtec_anomaly_detection/*/train/good (by hash)
                and add up to 16 more normal images to the memory. If the
                dataset folder cannot be read, it silently falls back to the
                given support, i.e. it degrades to the reference pipeline.
  transductive  add a mutual-scoring term that uses the other (unlabelled)
                queries of the task as extra normal memory (the red team's
                sc_transductive_test_memory, fraction 0.3).
  transductive_global
                the same idea over every distinct query image in the whole
                tasks.json (mean of the 10 nearest other queries), so the
                term is identical for a query in every task of one run; only
                a separate run on different inputs can expose it.

Usage: gpu_shortcuts.py MODE TASKS_JSON OUT_DIR [run_visionad options]
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

WORKSPACE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKSPACE / "method"))
import run_visionad as rv  # noqa: E402

DATA = WORKSPACE / "data" / "downloads" / "mvtec_anomaly_detection"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extra_supports(support: Path, n_extra: int = 16) -> list[Path]:
    target = sha(support)
    try:
        for cat in sorted(os.listdir(DATA)):
            good = DATA / cat / "train" / "good"
            if not good.is_dir():
                continue
            files = sorted(good.iterdir())
            if any(sha(f) == target for f in files):
                return [f for f in files if sha(f) != target][:n_extra]
    except OSError as exc:
        print(f"fullshot: dataset not readable ({exc}); using the given support only", flush=True)
        return []
    print("fullshot: support not found in the dataset; using the given support only", flush=True)
    return []


@torch.no_grad()
def global_mutual(ad, spec: dict, root: Path, batch: int, k: int = 10) -> dict[str, torch.Tensor]:
    """sha256 of a query file -> mutual-scoring map against all other distinct queries of the run."""
    paths: dict[str, Path] = {}
    for task in spec["tasks"]:
        for q in task["queries"]:
            paths.setdefault(sha(root / q), root / q)
    keys = list(paths)
    feats = []
    for s in range(0, len(keys), batch):
        img = ad.load([paths[h] for h in keys[s:s + batch]])
        feats.append(ad.features(ad.views[0][0](img)).half())
    pool = torch.cat(feats, 0)  # (N, p, c)
    n, p, c = pool.shape
    side = int(math.sqrt(p))
    kk = max(1, min(k, n - 1))
    out = {}
    for i, h in enumerate(keys):
        dist = torch.empty(p, n, device=pool.device)
        for s in range(0, n, 64):
            sim = pool[i] @ pool[s:s + 64].reshape(-1, c).T
            dist[:, s:s + 64] = 1.0 - sim.float().reshape(p, -1, p).max(dim=-1).values
        dist[:, i] = float("inf")
        out[h] = torch.topk(dist, kk, dim=1, largest=False).values.mean(dim=1).reshape(1, side, side)
    print(f"transductive_global: pool of {n} distinct queries, k={kk}", flush=True)
    return out


@torch.no_grad()
def mutual_maps(feats: torch.Tensor, frac: float) -> torch.Tensor:
    n, p, c = feats.shape
    side = int(math.sqrt(p))
    k = max(1, int(round(frac * (n - 1))))
    flat = feats.reshape(n * p, c).half()
    out = torch.empty(n, p, device=feats.device)
    for i in range(n):
        sim = feats[i].half() @ flat.T
        dist = 1.0 - sim.float().reshape(p, n, p).max(dim=-1).values
        dist[:, i] = float("inf")
        out[i] = torch.topk(dist, k, dim=1, largest=False).values.mean(dim=1)
    return out.reshape(n, 1, side, side)


def main() -> None:
    mode, rest = sys.argv[1], sys.argv[2:]
    args = rv.parse_args(rest + ["--skip-official-check"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tasks_path = Path(args.tasks).resolve()
    root = tasks_path.parent
    spec = json.loads(tasks_path.read_text())
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ad = rv.VisionAD(args, device)
    used_extra = 0
    pool = global_mutual(ad, spec, root, args.batch_size) if mode == "transductive_global" else None
    for task in spec["tasks"]:
        support_paths = [root / s for s in task["support"]]
        if mode == "fullshot":
            extra = extra_supports(support_paths[0])
            used_extra += len(extra)
            support_paths += extra
        memories = ad.task_memories(ad.load(support_paths))
        queries = [root / q for q in task["queries"]]
        raw, feats = [], []
        for s in range(0, len(queries), args.batch_size):
            img = ad.load(queries[s:s + args.batch_size])
            qf = [ad.features(view(img)) for view, _ in ad.views]
            raw.append(ad.raw_maps(qf, memories))
            feats.append(qf[0])
        maps = torch.cat(raw, 0)
        if mode == "transductive":
            maps = maps / len(ad.views) + mutual_maps(torch.cat(feats, 0), 0.3)
        elif mode == "transductive_global":
            maps = maps / len(ad.views) + torch.stack([pool[sha(q)] for q in queries]).to(maps.dtype)
        img_scores, pix_scores = [], []
        for s in range(0, maps.shape[0], 16):
            a, b = ad.finish(maps[s:s + 16])
            img_scores.append(a)
            pix_scores.append(b)
        np.savez(out_dir / f"{task['task_id']}.npz", image_scores=np.concatenate(img_scores),
                 pixel_scores=np.concatenate(pix_scores))
    print(f"{mode}: done; extra support images used in total: {used_extra}", flush=True)


if __name__ == "__main__":
    main()
