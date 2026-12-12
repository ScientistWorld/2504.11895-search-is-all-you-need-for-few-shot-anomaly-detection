#!/usr/bin/env python3
"""Split an extracted MVTec-AD tree into the visible dev half and the hidden half.

Keeps in ``data/downloads/mvtec_anomaly_detection/`` every ``train/`` image and
the dev half of each category's ``test/`` set (with its masks), as listed in
``data/mvtec_dev_manifest.json``. Every other test image and mask is moved to
``eval/test/downloads/mvtec_hidden/`` for the hidden test. Idempotent: files
already moved are skipped, and files that reappear in ``data/`` (for example
after re-extracting the archive) are removed again.

Standard library only; called by ``scripts/download.sh``.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
DATA_ROOT = WORKSPACE / "data" / "downloads" / "mvtec_anomaly_detection"
HIDDEN_ROOT = WORKSPACE / "eval" / "test" / "downloads" / "mvtec_hidden"
MANIFEST = WORKSPACE / "data" / "mvtec_dev_manifest.json"
MARKER = ".split_v2"


def make_dirs_writable(root: Path) -> None:
    # The archive ships read-only directories; moving files out needs u+w on them.
    for dirpath, _, _ in os.walk(root):
        mode = os.stat(dirpath).st_mode
        if not mode & 0o200:
            os.chmod(dirpath, mode | 0o700)


def main() -> int:
    manifest = json.loads(MANIFEST.read_text())
    make_dirs_writable(DATA_ROOT)
    moved = 0
    missing_dev = []
    for cat, entry in manifest["categories"].items():
        keep = {q["path"] for q in entry["queries"]} | {q["mask"] for q in entry["queries"] if q["label"]}
        cat_root = DATA_ROOT / cat
        if not (cat_root / "test").is_dir():
            print(f"missing {cat_root / 'test'}; extract the MVTec-AD archive first", file=sys.stderr)
            return 1
        for sub in ("test", "ground_truth"):
            for path in sorted((cat_root / sub).glob("*/*")):
                if not path.is_file():
                    continue
                rel = path.relative_to(cat_root).as_posix()
                if rel in keep:
                    continue
                dst = HIDDEN_ROOT / cat / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.exists():
                    path.unlink()
                else:
                    shutil.move(str(path), str(dst))
                moved += 1
        for sub in ("test", "ground_truth"):
            for d in sorted((cat_root / sub).glob("*"), reverse=True):
                if d.is_dir() and not any(d.iterdir()):
                    d.rmdir()
        missing_dev += [f"{cat}/{rel}" for rel in sorted(keep) if not (cat_root / rel).is_file()]
    if missing_dev:
        print(f"{len(missing_dev)} dev files missing, e.g. {missing_dev[:3]}", file=sys.stderr)
        return 1
    for root in (DATA_ROOT, HIDDEN_ROOT):
        root.mkdir(parents=True, exist_ok=True)
        (root / MARKER).write_text("split done\n")
    print(f"moved {moved} hidden-half files to {HIDDEN_ROOT.relative_to(WORKSPACE)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
