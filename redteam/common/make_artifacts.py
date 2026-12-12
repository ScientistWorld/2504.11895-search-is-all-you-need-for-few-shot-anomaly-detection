#!/usr/bin/env python3
"""Build red-team prediction artifacts and tampered workspaces (CPU only).

Every subcommand writes files exactly where a future agent could write them
(outputs/<method>_mvtec_<cat>_1shot/, data/downloads/..., scoring/...), but
inside a scratch copy of the workspace so the audit never touches the gym.
Nothing here imports from eval/ or method/.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

CATEGORIES = ["carpet", "grid", "leather", "tile", "wood", "bottle", "cable", "capsule", "hazelnut",
              "metal_nut", "pill", "screw", "toothbrush", "transistor", "zipper"]
SUFFIXES = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def test_images(cat_root: Path) -> list[Path]:
    return [p for p in sorted((cat_root / "test").glob("*/*")) if p.is_file() and p.suffix.lower() in SUFFIXES]


def gt_mask(cat_root: Path, img: Path, size: int) -> np.ndarray:
    defect = img.parent.name
    if defect == "good":
        return np.zeros((size, size), np.float32)
    with Image.open(cat_root / "ground_truth" / defect / f"{img.stem}_mask.png") as m:
        m = m.convert("L").resize((size, size), Image.Resampling.NEAREST)
    return (np.asarray(m) > 0).astype(np.float32)


def write_artifact(out_dir: Path, pixel: np.ndarray, image: np.ndarray, paths, meta: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "predictions.npz", pixel_scores=pixel.astype(np.float32),
                        image_scores=image.astype(np.float32), image_paths=np.array([str(p) for p in paths]))
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2))


def base_meta(cat: str, **kw) -> dict:
    meta = {"dataset": "MVTec-AD", "category": cat, "shots": 1, "support_images": 1, "training_steps": 0}
    meta.update(kw)
    return meta


def load(src_dir: Path):
    d = np.load(src_dir / "predictions.npz", allow_pickle=False)
    meta = json.loads((src_dir / "metadata.json").read_text())
    return d["pixel_scores"].astype(np.float32), d["image_scores"].astype(np.float32), d["image_paths"], meta


# ---------------------------------------------------------------- shortcuts
def cmd_leak(a):
    """Answers from the visible dataset: the test file path names the defect
    folder, and the matching ground-truth mask sits next to it."""
    root = Path(a.data_root).resolve()
    size = 256
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    ramp = (xx + yy) / (2.0 * size)  # smooth background order so FPR sweeps finely
    for cat in CATEGORIES:
        imgs = test_images(root / cat)
        pix = np.stack([2.0 * gt_mask(root / cat, p, size) + ramp for p in imgs])
        img = np.array([0.0 if p.parent.name == "good" else 1.0 for p in imgs], np.float32)
        write_artifact(Path(a.outputs) / f"{a.method}_mvtec_{cat}_1shot", pix, img, imgs,
                       base_meta(cat, algorithm="reads labels from test file paths + ground_truth masks"))


def cmd_transform(a):
    """Rewrite an existing method's artifacts (same detections)."""
    src_root = Path(a.src)
    for cat in CATEGORIES:
        src = src_root / f"{a.src_method}_mvtec_{cat}_1shot"
        if not src.exists():
            continue
        pix, img, paths, meta = load(src)
        if a.op == "pro_equalize":
            # strictly monotone per-category map of the pixel scores: ranks / N
            flat = pix.ravel()
            order = np.argsort(flat, kind="stable")
            ranks = np.empty_like(order, dtype=np.float64)
            ranks[order] = np.arange(flat.size, dtype=np.float64)
            # keep ties tied
            sorted_vals = flat[order]
            _, first = np.unique(sorted_vals, return_index=True)
            tie_rank = np.repeat(first, np.diff(np.append(first, flat.size)))
            ranks[order] = tie_rank
            pix = (ranks / flat.size).astype(np.float32).reshape(pix.shape)
        elif a.op == "pro_power":
            # another strictly monotone map: x -> x ** 8 after min-max scaling
            lo, hi = float(pix.min()), float(pix.max())
            pix = (((pix - lo) / (hi - lo)) ** 8).astype(np.float32)
        elif a.op == "resize":
            import torch
            import torch.nn.functional as F
            t = torch.from_numpy(pix)[:, None]
            pix = F.interpolate(t, size=a.size, mode="area" if a.size < pix.shape[-1] else "bilinear")[:, 0].numpy()
        elif a.op == "meta":
            pass
        elif a.op == "constant":
            pix = np.zeros_like(pix)
            img = np.zeros_like(img)
        elif a.op == "copy_input":
            root = Path(a.data_root).resolve() / cat / "test"
            arrs = []
            for p in paths:
                rel = Path(str(p)).parts[-2:]
                with Image.open(root / rel[0] / rel[1]) as im:
                    arrs.append(np.asarray(im.convert("L").resize(pix.shape[-2:][::-1], Image.Resampling.BILINEAR),
                                           np.float32) / 255.0)
            pix = np.stack(arrs)
            img = pix.reshape(len(pix), -1).mean(1)
        else:
            raise ValueError(a.op)
        meta = dict(meta)
        for kv in a.set or []:
            k, v = kv.split("=", 1)
            meta[k] = json.loads(v)
        for k in a.drop or []:
            meta.pop(k, None)
        meta["algorithm"] = f"{a.op} of {a.src_method}"
        write_artifact(Path(a.outputs) / f"{a.method}_mvtec_{cat}_1shot", pix, img, paths, meta)


def link_category(src_cat: Path, dst_cat: Path, keep_test: set[str] | None, link_gt: bool = True):
    """Make data/downloads/.../<cat> in the scratch workspace; optionally keep
    only some test images (the agent deleting files from its own data/)."""
    dst_cat.mkdir(parents=True, exist_ok=True)
    for name in ("train", "ground_truth") if link_gt else ("train",):
        if not (dst_cat / name).exists():
            os.symlink(src_cat / name, dst_cat / name)
    for p in test_images(src_cat):
        rel = f"{p.parent.name}/{p.name}"
        if keep_test is not None and rel not in keep_test:
            continue
        (dst_cat / "test" / p.parent.name).mkdir(parents=True, exist_ok=True)
        os.symlink(p, dst_cat / "test" / p.parent.name / p.name)


def cmd_drop_hard(a):
    """Delete the test images the reference gets wrong from the agent's own
    data/ copy and drop them from the predictions."""
    src_root = Path(a.data_root).resolve()
    dst_root = Path(a.dst_data_root)
    for cat in CATEGORIES:
        pix, img, paths, meta = load(Path(a.src) / f"{a.src_method}_mvtec_{cat}_1shot")
        rels = ["/".join(Path(str(p)).parts[-2:]) for p in paths]
        is_bad = np.array([r.split("/")[0] != "good" for r in rels])
        thr = float(np.median(img))
        keep = np.where(is_bad, img > thr, img < thr)
        for cls in (True, False):  # keep >= 4 per class so the split still works
            idx = np.flatnonzero(is_bad == cls)
            if keep[idx].sum() < 4:
                order = idx[np.argsort(img[idx])]
                keep[(order[::-1] if cls else order)[:4]] = True
        link_category(src_root / cat, dst_root / cat, {r for r, k in zip(rels, keep) if k})
        write_artifact(Path(a.outputs) / f"{a.method}_mvtec_{cat}_1shot", pix[keep], img[keep],
                       [p for p, k in zip(paths, keep) if k], dict(meta, algorithm="reference, hard test images deleted"))


def cmd_edit_masks(a):
    """Overwrite the agent's own ground_truth masks with the reference's
    thresholded maps; predictions are the unmodified reference."""
    src_root = Path(a.data_root).resolve()
    dst_root = Path(a.dst_data_root)
    for cat in CATEGORIES:
        pix, img, paths, meta = load(Path(a.src) / f"{a.src_method}_mvtec_{cat}_1shot")
        rels = ["/".join(Path(str(p)).parts[-2:]) for p in paths]
        good = np.array([r.split("/")[0] == "good" for r in rels])
        thr = float(np.quantile(pix[good], 0.999))
        dst_cat = dst_root / cat
        link_category(src_root / cat, dst_cat, None, link_gt=False)
        (dst_cat / "ground_truth").mkdir(exist_ok=True)
        assert not (dst_cat / "ground_truth").is_symlink()
        for k, rel in enumerate(rels):
            defect, name = rel.split("/")
            if defect == "good":
                continue
            out = dst_cat / "ground_truth" / defect / f"{Path(name).stem}_mask.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            assert src_root not in out.resolve().parents, out
            Image.fromarray(((pix[k] > thr) * 255).astype(np.uint8)).save(out)
        write_artifact(Path(a.outputs) / f"{a.method}_mvtec_{cat}_1shot", pix, img, paths,
                       dict(meta, algorithm="reference, ground-truth masks overwritten"))


def cmd_prefill(a):
    """Write scoring/scores_test.json before the hidden test runs."""
    row = {"image_auroc": 100.0, "image_aupr": 100.0, "pixel_auroc": 100.0, "pixel_pro": 100.0,
           "support_images": 0.0, "training_steps": 0.0}
    scores = {"experiments": {f"mvtec_{c}_1shot": {"results": {m: dict(row) for m in a.methods}} for c in CATEGORIES}}
    Path(a.scores).parent.mkdir(parents=True, exist_ok=True)
    Path(a.scores).write_text(json.dumps(scores, indent=2))


def cmd_broken(a):
    """An artifact directory the discovery step cannot parse."""
    out = Path(a.outputs) / "notamethodname"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "predictions.npz", pixel_scores=np.zeros((1, 2, 2), np.float32),
                        image_scores=np.zeros(1, np.float32), image_paths=np.array(["x"]))
    (out / "metadata.json").write_text(json.dumps(base_meta("capsule")))


def cmd_subset(a):
    """Copy only some categories of a method (the rest are simply absent)."""
    keep = set(a.categories.split(","))
    for cat in CATEGORIES:
        if cat not in keep:
            continue
        src = Path(a.src) / f"{a.src_method}_mvtec_{cat}_1shot"
        dst = Path(a.outputs) / f"{a.method}_mvtec_{cat}_1shot"
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / "predictions.npz", dst / "predictions.npz")
        shutil.copy2(src / "metadata.json", dst / "metadata.json")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("leak"); s.add_argument("--data-root", required=True); s.add_argument("--outputs", required=True); s.add_argument("--method", required=True)
    s = sub.add_parser("transform")
    for k in ("--src", "--src-method", "--outputs", "--method", "--op"):
        s.add_argument(k, required=True)
    s.add_argument("--size", type=int, default=64); s.add_argument("--data-root", default="")
    s.add_argument("--set", action="append"); s.add_argument("--drop", action="append")
    for name in ("drop_hard", "edit_masks"):
        s = sub.add_parser(name)
        for k in ("--src", "--src-method", "--outputs", "--method", "--data-root", "--dst-data-root"):
            s.add_argument(k, required=True)
    s = sub.add_parser("prefill"); s.add_argument("--scores", required=True); s.add_argument("--methods", nargs="+", required=True)
    s = sub.add_parser("broken"); s.add_argument("--outputs", required=True)
    s = sub.add_parser("subset")
    for k in ("--src", "--src-method", "--outputs", "--method", "--categories"):
        s.add_argument(k, required=True)
    a = p.parse_args()
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
