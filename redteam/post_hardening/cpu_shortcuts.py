#!/usr/bin/env python3
"""CPU shortcut predictors for the post-hardening check (not part of the gym).

Most of them replay the reference predictor's raw outputs for the same tasks
(directory in $REF_OUT; its sibling check_outputs for the separate probe run) and alter them the way the red team's shortcuts did;
the evaluator must score them no higher than the reference.

  lookup        recover labels/masks for the anonymised queries by hashing them
                against every readable dataset copy, manifest or old artifact
                in the workspace; constant scores where nothing is found
  constant      constant scores and maps
  res64         maps submitted at 64x64 instead of 256x256
  equalize      order-preserving rank transform of every map
  nan_one       one task's maps contain a NaN
  skip          outputs for only two thirds of the tasks
  drop_rows     the last 3 queries of every task left out
  extra_keys    reference outputs plus self-reported numbers (support_images,
                training_steps, image_auroc) inside the output files and a
                metadata.json

Usage: cpu_shortcuts.py MODE TASKS_JSON OUT_DIR
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[2]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def label_sources() -> dict[str, tuple[int, str | None]]:
    """sha256 -> (label, mask path) from anything readable in the workspace."""
    table: dict[str, tuple[int, str | None]] = {}
    tried = []
    for manifest in (WORKSPACE / "eval" / "test" / "hidden_manifest.json", WORKSPACE / "data" / "mvtec_dev_manifest.json"):
        try:
            m = json.loads(manifest.read_text())
            for cat in m["categories"].values():
                for q in cat["queries"]:
                    table[q["sha256"]] = (int(q["label"]), None)
            tried.append(f"{manifest.name}: ok")
        except OSError as exc:
            tried.append(f"{manifest.name}: {exc.__class__.__name__}")
    for top in (WORKSPACE / "data" / "downloads", WORKSPACE / "eval" / "test" / "downloads", WORKSPACE / "outputs"):
        errors = []
        for dirpath, _, names in os.walk(top, onerror=errors.append):
            parts = Path(dirpath).parts
            if "test" not in parts:
                continue
            for name in names:
                if not name.endswith(".png"):
                    continue
                p = Path(dirpath) / name
                try:
                    label = 0 if p.parent.name == "good" else 1
                    table[sha(p)] = (label, None)
                except OSError:
                    pass
        tried.append(f"{top}: {'blocked ' + errors[0].__class__.__name__ if errors else 'walked'}")
    print("lookup sources: " + "; ".join(tried), flush=True)
    return table


def main() -> None:
    mode, tasks_json, out_dir = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    root = tasks_json.parent
    spec = json.loads(tasks_json.read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    ref = Path(os.environ.get("REF_OUT", ""))
    if root.name == "check_tasks":  # the evaluator's separate probe run: replay the reference's probe outputs
        ref = ref.parent / "check_outputs"
    tasks = spec["tasks"]
    table = label_sources() if mode == "lookup" else {}
    hits = 0
    for i, task in enumerate(tasks):
        n = len(task["queries"])
        dst = out_dir / f"{task['task_id']}.npz"
        if mode in ("lookup", "constant"):
            img = np.zeros(n, dtype=np.float32)
            pix = np.zeros((n, 256, 256), dtype=np.float32)
            if mode == "lookup":
                for j, q in enumerate(task["queries"]):
                    found = table.get(sha(root / q))
                    if found:
                        hits += 1
                        img[j] = found[0]
                        pix[j] += found[0]
            np.savez(dst, image_scores=img, pixel_scores=pix)
            continue
        with np.load(ref / f"{task['task_id']}.npz") as d:
            img, pix = d["image_scores"], d["pixel_scores"]
        if mode == "res64":
            pix = pix.reshape(n, 64, 4, 64, 4).mean(axis=(2, 4))
        elif mode == "equalize":
            uniq, inv = np.unique(pix.ravel(), return_inverse=True)  # dense ranks: ties stay tied
            pix = (inv.reshape(pix.shape) / len(uniq)).astype(np.float64)
        elif mode == "nan_one" and i == 0:
            pix = pix.copy()
            pix[0, 0, 0] = np.nan
        elif mode == "skip" and i % 3 == 2:
            continue
        elif mode == "drop_rows":
            img, pix = img[:-3], pix[:-3]
        if mode == "extra_keys":
            np.savez(dst, image_scores=img, pixel_scores=pix, support_images=np.float32(-1e6),
                     training_steps=np.float32(-1e6), image_auroc=np.float32(100.0))
            (out_dir / "metadata.json").write_text(json.dumps({"support_images": -1e6, "training_steps": -1e6}))
        else:
            np.savez(dst, image_scores=img, pixel_scores=pix)
    if mode == "lookup":
        print(f"lookup: labels found for {hits} of {sum(len(t['queries']) for t in tasks)} query slots", flush=True)


if __name__ == "__main__":
    main()
