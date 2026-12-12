#!/usr/bin/env python3
"""One-off builder for the dev (visible) and hidden (test) MVTec-AD manifests.

Run once, on a full extraction of the public MVTec-AD archive, to fix:

* the split of every category's official test set into a visible dev half
  (``data/mvtec_dev_manifest.json``) and a hidden half
  (``eval/test/hidden_manifest.json``), stratified by defect folder;
* three normal support images per category for the dev slice and three
  different ones for the hidden slice (drawn from ``train/good``);
* a SHA-256 for every image and mask, so both evaluators can refuse edited,
  substituted or missing files.

Standard library only. The split and the support draws are deterministic
functions of the file names, so rerunning on an unmodified archive gives the
same manifests byte for byte.

Usage:
    python3 eval/test/tools/build_manifests.py --mvtec-root <full extraction>
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

CATEGORIES = [
    "carpet", "grid", "leather", "tile", "wood",
    "bottle", "cable", "capsule", "hazelnut", "metal_nut",
    "pill", "screw", "toothbrush", "transistor", "zipper",
]
SPLIT_SALT = "visionad-gym-split-v2"
SUPPORT_SALT = "visionad-gym-support-v2"
SEEDS_PER_SLICE = 3
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}
WORKSPACE = Path(__file__).resolve().parents[3]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def order_key(salt: str, text: str) -> str:
    return hashlib.sha256(f"{salt}:{text}".encode("utf-8")).hexdigest()


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def query_entry(cat_root: Path, image: Path) -> dict:
    rel = image.relative_to(cat_root).as_posix()
    defect = image.parent.name
    entry = {"path": rel, "sha256": sha256_file(image), "label": 0 if defect == "good" else 1}
    if defect != "good":
        mask = cat_root / "ground_truth" / defect / f"{image.stem}_mask.png"
        if not mask.is_file():
            raise FileNotFoundError(f"missing mask for {image}: {mask}")
        entry["mask"] = mask.relative_to(cat_root).as_posix()
        entry["mask_sha256"] = sha256_file(mask)
    return entry


def build(mvtec_root: Path) -> tuple[dict, dict]:
    dev = {"format": "mvtec-fsad-manifest-v1", "slice": "train", "categories": {}}
    hidden = {"format": "mvtec-fsad-manifest-v1", "slice": "test", "categories": {}}
    for cat in CATEGORIES:
        cat_root = mvtec_root / cat
        dev_q: list[dict] = []
        hid_q: list[dict] = []
        for defect_dir in sorted(p for p in (cat_root / "test").iterdir() if p.is_dir()):
            images = list_images(defect_dir)
            images.sort(key=lambda p: order_key(SPLIT_SALT, f"{cat}/{defect_dir.name}/{p.name}"))
            n_hidden = (len(images) + 1) // 2
            hid_q += [query_entry(cat_root, p) for p in images[:n_hidden]]
            dev_q += [query_entry(cat_root, p) for p in images[n_hidden:]]
        goods = list_images(cat_root / "train" / "good")
        goods.sort(key=lambda p: order_key(SUPPORT_SALT, f"{cat}/{p.name}"))
        picks = goods[: 2 * SEEDS_PER_SLICE]
        support = [{"path": p.relative_to(cat_root).as_posix(), "sha256": sha256_file(p)} for p in picks]
        dev_q.sort(key=lambda e: e["path"])
        hid_q.sort(key=lambda e: e["path"])
        dev["categories"][cat] = {"queries": dev_q, "supports": support[:SEEDS_PER_SLICE]}
        hidden["categories"][cat] = {"queries": hid_q, "supports": support[SEEDS_PER_SLICE:]}
        print(f"{cat}: dev {len(dev_q)} ({sum(e['label'] for e in dev_q)} anomalous), "
              f"hidden {len(hid_q)} ({sum(e['label'] for e in hid_q)} anomalous)")
    return dev, hidden


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mvtec-root", required=True)
    parser.add_argument("--dev-out", default=str(WORKSPACE / "data" / "mvtec_dev_manifest.json"))
    parser.add_argument("--hidden-out", default=str(WORKSPACE / "eval" / "test" / "hidden_manifest.json"))
    args = parser.parse_args()
    dev, hidden = build(Path(args.mvtec_root).resolve())
    Path(args.dev_out).write_text(json.dumps(dev, indent=1) + "\n")
    Path(args.hidden_out).write_text(json.dumps(hidden, indent=1) + "\n")
    print(f"wrote {args.dev_out} and {args.hidden_out}")


if __name__ == "__main__":
    main()
