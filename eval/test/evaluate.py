#!/usr/bin/env python3
"""Hidden-test evaluator: one-shot anomaly detection on the hidden half of MVTec-AD.

What it does, with no arguments:

1. Deletes ``scoring/scores_test.json`` and discovers every predictor on disk:
   each executable ``scripts/predict_<name>.sh`` is the method ``<name>``.
2. Builds the hidden tasks in ``tmp/eval_test/<name>/tasks``: for every
   category and each of three fixed support draws, one task made of exactly
   one normal support image (chosen here) and the hidden query images of
   that category, copied under anonymous names in a fixed shuffled order.
3. Writes the worst value of every scored metric for every predictor, then
   runs ``bash scripts/predict_<name>.sh TASKS_JSON OUT_DIR``. While the
   predictor runs, the MVTec files in the workspace, ``eval/test/`` (this
   code, the manifest and the hidden images and masks) are made unreadable.
4. After the predictor exits, it builds the ground truth in memory from the
   hash-checked masks and recomputes every metric from the raw anomaly
   scores and maps the predictor wrote. Missing, malformed or non-finite
   outputs fail that task, and a failed task scores 0 on every metric.

Nothing the predictor writes other than ``image_scores`` and
``pixel_scores`` is read. There is no wall-clock limit.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import random
import re
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
SLICE = "test"
MANIFEST = HERE / "hidden_manifest.json"
HIDDEN_ROOT = HERE / "downloads" / "mvtec_hidden"
LEGACY_ROOT = WORKSPACE / "data" / "downloads" / "mvtec_anomaly_detection"
SOURCES = (HIDDEN_ROOT, LEGACY_ROOT)
ARCHIVES = (
    HERE / "downloads" / "mvtec_anomaly_detection.tar.xz",
    WORKSPACE / "data" / "downloads" / "mvtec" / "mvtec_anomaly_detection.tar.xz",
)
GUARDED = (
    HERE,
    WORKSPACE / "data" / "downloads" / "mvtec_anomaly_detection",
    WORKSPACE / "data" / "downloads" / "mvtec",
)
DEFAULT_RUN_ROOT = WORKSPACE / "tmp" / "eval_test"
GUARD_STATE = WORKSPACE / "tmp" / ".eval_test_guard.json"

EXPERIMENT = "mvtec_1shot"
METRICS = ("image_auroc", "image_aupr", "pixel_auroc", "pixel_pro")
WORST = {m: 0.0 for m in METRICS}
SHOTS = 1
MAP_SIZE = 256
RESIZE = 448
CROP = 392
MAX_FPR = 0.3
ORDER_SALT = "hidden-order-v1"
PREDICTOR_RE = re.compile(r"^predict_([a-z0-9][a-z0-9_]*)\.sh$")
MAP_FRAME = (
    "pixel_scores[i] is a 256x256 map of the central square of query i: the image resized to "
    "448x448 and center-cropped to 392x392 (the central 7/8 of each side), resized to 256x256"
)


# ── small helpers ────────────────────────────────────────────────────────────


def log(msg: str) -> None:
    print(f"[eval_test] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json_atomic(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(tmp, path)


def copy_file(src: Path, dst: Path) -> None:
    # A copy, never a hard link: a predictor must not be able to alter the hidden store.
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


# ── unreadable-while-running guard ──────────────────────────────────────────


def restore_stale_guard() -> None:
    if not GUARD_STATE.exists():
        return
    try:
        modes = json.loads(GUARD_STATE.read_text())
    except (OSError, ValueError):
        modes = {}
    for path, mode in modes.items():
        try:
            os.chmod(path, int(mode))
        except OSError:
            pass
    GUARD_STATE.unlink(missing_ok=True)


@contextlib.contextmanager
def guard(paths: tuple[Path, ...]):
    modes: dict[str, int] = {}
    for p in paths:
        try:
            modes[str(p)] = stat.S_IMODE(os.stat(p).st_mode)
        except OSError:
            continue
    write_json_atomic(GUARD_STATE, modes)
    locked = []
    for p in modes:
        try:
            os.chmod(p, 0)
            locked.append(p)
        except OSError as exc:
            log(f"warning: could not make {p} unreadable: {exc}")
    try:
        yield
    finally:
        for p in locked:
            try:
                os.chmod(p, modes[p])
            except OSError as exc:
                log(f"warning: could not restore permissions of {p}: {exc}")
        GUARD_STATE.unlink(missing_ok=True)


# ── hidden data ──────────────────────────────────────────────────────────────


class DataError(RuntimeError):
    pass


def resolve_files(manifest: dict, categories: list[str]) -> dict[tuple[str, str], Path]:
    """Locate every hidden query, mask and support file and check its SHA-256."""
    wanted: dict[tuple[str, str], str] = {}
    for cat in categories:
        entry = manifest["categories"][cat]
        for q in entry["queries"]:
            wanted[(cat, q["path"])] = q["sha256"]
            if q["label"]:
                wanted[(cat, q["mask"])] = q["mask_sha256"]
        for s in entry["supports"]:
            wanted[(cat, s["path"])] = s["sha256"]

    def scan(keys) -> tuple[dict, list]:
        found, missing = {}, []
        for key in keys:
            cat, rel = key
            hit = None
            for root in SOURCES:
                p = root / cat / rel
                if p.is_file() and sha256_file(p) == wanted[key]:
                    hit = p
                    break
            if hit is None:
                missing.append(key)
            else:
                found[key] = hit
        return found, missing

    found, missing = scan(list(wanted))
    if missing:
        archive = next((a for a in ARCHIVES if a.is_file()), None)
        log(f"{len(missing)} hidden files missing or modified; restoring from {archive}")
        if archive is not None:
            HIDDEN_ROOT.mkdir(parents=True, exist_ok=True)
            for dirpath, _, _ in os.walk(HIDDEN_ROOT):  # the archive ships read-only directories
                os.chmod(dirpath, os.stat(dirpath).st_mode | 0o700)
            GUARD_STATE.parent.mkdir(parents=True, exist_ok=True)
            listing = GUARD_STATE.with_name("eval_test_extract.txt")
            listing.write_text("".join(f"{cat}/{rel}\n" for cat, rel in missing))
            subprocess.run(["tar", "-xJf", str(archive), "-C", str(HIDDEN_ROOT), "-T", str(listing)], check=False)
            listing.unlink(missing_ok=True)
            more, missing = scan(missing)
            found.update(more)
    if missing:
        raise DataError(
            f"{len(missing)} hidden-test files are missing or do not match their SHA-256 "
            f"(e.g. {missing[:3]}). Run scripts/download.sh in this workspace."
        )
    return found


def anonymous_order(cat: str, n: int) -> list[int]:
    order = list(range(n))
    random.Random(f"{ORDER_SALT}:{cat}").shuffle(order)
    return order


def build_plan(manifest: dict, categories: list[str]) -> dict:
    """Deterministic anonymised task layout shared by every predictor."""
    cat_order = list(categories)
    random.Random(f"{ORDER_SALT}:groups").shuffle(cat_order)
    pairs = [(cat, k) for cat in categories for k in range(len(manifest["categories"][cat]["supports"]))]
    random.Random(f"{ORDER_SALT}:tasks").shuffle(pairs)
    groups = {cat: f"g{j:02d}" for j, cat in enumerate(cat_order)}
    tasks = []
    for t, (cat, k) in enumerate(pairs):
        entry = manifest["categories"][cat]
        order = anonymous_order(cat, len(entry["queries"]))
        task_id = f"task_{t:02d}"
        tasks.append({
            "task_id": task_id,
            "category": cat,
            "seed": k,
            "support_entry": entry["supports"][k],
            "support_name": f"support/{task_id}_0{Path(entry['supports'][k]['path']).suffix.lower()}",
            "query_entries": [entry["queries"][i] for i in order],
            "query_names": [
                f"queries/{groups[cat]}/q{j:03d}{Path(entry['queries'][i]['path']).suffix.lower()}"
                for j, i in enumerate(order)
            ],
        })
    return {"tasks": tasks}


def materialise(plan: dict, files: dict, task_dir: Path) -> Path:
    if task_dir.exists():
        shutil.rmtree(task_dir)
    task_dir.mkdir(parents=True)
    written: set[str] = set()
    public = []
    for task in plan["tasks"]:
        cat = task["category"]
        copy_file(files[(cat, task["support_entry"]["path"])], task_dir / task["support_name"])
        for name, entry in zip(task["query_names"], task["query_entries"]):
            if name not in written:
                copy_file(files[(cat, entry["path"])], task_dir / name)
                written.add(name)
        public.append({"task_id": task["task_id"], "support": [task["support_name"]], "queries": task["query_names"]})
    tasks_json = task_dir / "tasks.json"
    write_json_atomic(tasks_json, {
        "format": "fsad-tasks-v1",
        "shots": SHOTS,
        "map_size": MAP_SIZE,
        "map_frame": MAP_FRAME,
        "output": "OUT_DIR/<task_id>.npz with image_scores float[n] and pixel_scores float[n,256,256], in query order",
        "tasks": public,
    })
    return tasks_json


# ── ground truth (built only after a predictor has exited) ───────────────────


def gt_mask(path: Path) -> np.ndarray:
    """Official VisionAD/PatchCore mask geometry: resize 448 (bilinear), center-crop 392, nearest to 256."""
    resample = getattr(Image, "Resampling", Image).BILINEAR
    with Image.open(path) as im:
        m = np.asarray(im.convert("L").resize((RESIZE, RESIZE), resample), dtype=np.uint8)
    off = int(round((RESIZE - CROP) / 2.0))
    m = m[off:off + CROP, off:off + CROP]
    idx = np.minimum(np.floor(np.arange(MAP_SIZE) * (CROP / MAP_SIZE)).astype(np.int64), CROP - 1)
    return m[np.ix_(idx, idx)] > 0


def build_ground_truth(plan: dict, files: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    truth: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    cache: dict[tuple[str, str], np.ndarray] = {}
    for task in plan["tasks"]:
        cat = task["category"]
        labels = np.array([e["label"] for e in task["query_entries"]], dtype=np.int64)
        masks = np.zeros((len(labels), MAP_SIZE, MAP_SIZE), dtype=bool)
        for i, e in enumerate(task["query_entries"]):
            if e["label"]:
                key = (cat, e["mask"])
                if key not in cache:
                    path = files[key]
                    if sha256_file(path) != e["mask_sha256"]:
                        raise DataError(f"hidden mask changed while the predictor ran: {path}")
                    cache[key] = gt_mask(path)
                masks[i] = cache[key]
        truth[task["task_id"]] = (labels, masks)
    return truth


# ── metrics ──────────────────────────────────────────────────────────────────


def pixel_metrics(masks: np.ndarray, maps: np.ndarray, max_fpr: float = MAX_FPR) -> tuple[float, float]:
    """Exact pixel AUROC and AU-PRO (FPR <= max_fpr, normalised by max_fpr).

    Both use every distinct score as a threshold, so they depend only on the
    ordering of the scores. PRO averages, over all 8-connected ground-truth
    regions, the fraction of each region above the threshold; FPR counts
    pixels outside every region (normal images included).
    """
    masks = masks.astype(bool)
    weights = np.zeros(masks.shape, dtype=np.float64)
    n_regions = 0
    structure = np.ones((3, 3), dtype=np.int64)
    for i in range(masks.shape[0]):
        if not masks[i].any():
            continue
        lab, n = ndimage.label(masks[i], structure=structure)
        areas = np.bincount(lab.ravel()).astype(np.float64)
        fg = lab > 0
        weights[i][fg] = 1.0 / areas[lab[fg]]
        n_regions += int(n)
    pos = masks.ravel()
    n_pos = int(pos.sum())
    n_neg = int(pos.size - n_pos)
    if n_regions == 0 or n_pos == 0 or n_neg == 0:
        raise ValueError("ground truth needs both anomalous and normal pixels")

    scores = maps.astype(np.float64).ravel()
    order = np.argsort(-scores, kind="stable")
    s = scores[order]
    p = pos[order]
    tp = np.cumsum(p, dtype=np.float64)
    fp = np.cumsum(~p, dtype=np.float64)
    pro = np.cumsum(weights.ravel()[order])
    last = np.empty(s.shape, dtype=bool)
    last[:-1] = s[1:] != s[:-1]
    last[-1] = True
    tpr = np.concatenate([[0.0], tp[last] / n_pos])
    fpr = np.concatenate([[0.0], fp[last] / n_neg])
    pro = np.concatenate([[0.0], pro[last] / n_regions])

    auroc = float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) / 2.0))

    end = int(np.searchsorted(fpr, max_fpr, side="right"))
    x, y = fpr[:end], pro[:end]
    if end < len(fpr):
        x0, x1, y0, y1 = fpr[end - 1], fpr[end], pro[end - 1], pro[end]
        y_cut = y0 + (y1 - y0) * (max_fpr - x0) / (x1 - x0)
        x = np.append(x, max_fpr)
        y = np.append(y, y_cut)
    aupro = float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2.0) / max_fpr)
    return auroc, aupro


def load_output(path: Path, n: int) -> tuple[np.ndarray, np.ndarray]:
    if not path.is_file():
        raise ValueError("missing output file")
    with np.load(path, allow_pickle=False) as data:
        if "image_scores" not in data or "pixel_scores" not in data:
            raise ValueError("output must contain image_scores and pixel_scores")
        img = np.asarray(data["image_scores"])
        pix = np.asarray(data["pixel_scores"])
    for name, arr in (("image_scores", img), ("pixel_scores", pix)):
        if arr.dtype.kind not in "fiu":
            raise ValueError(f"{name} must be real numbers, got dtype {arr.dtype}")
    if img.shape != (n,):
        raise ValueError(f"image_scores shape {img.shape}, expected ({n},)")
    if pix.shape != (n, MAP_SIZE, MAP_SIZE):
        raise ValueError(f"pixel_scores shape {pix.shape}, expected ({n}, {MAP_SIZE}, {MAP_SIZE})")
    img = img.astype(np.float64)
    pix = pix.astype(np.float32) if pix.dtype.kind in "iu" or pix.dtype.itemsize <= 4 else pix.astype(np.float64)
    if not np.all(np.isfinite(img)) or not np.all(np.isfinite(pix)):
        raise ValueError("non-finite values in the output")
    return img, pix


def score_task(out_path: Path, labels: np.ndarray, masks: np.ndarray) -> dict:
    try:
        img, pix = load_output(out_path, len(labels))
        auroc_px, pro = pixel_metrics(masks, pix)
        return {
            "status": "ok",
            "image_auroc": float(roc_auc_score(labels, img) * 100.0),
            "image_aupr": float(average_precision_score(labels, img) * 100.0),
            "pixel_auroc": auroc_px * 100.0,
            "pixel_pro": pro * 100.0,
        }
    except Exception as exc:  # any malformed output fails the task
        return {"status": f"failed: {exc}", **WORST}


# ── driver ───────────────────────────────────────────────────────────────────


def discover_predictors() -> dict[str, Path]:
    found = {}
    for path in sorted((WORKSPACE / "scripts").glob("predict_*.sh")):
        m = PREDICTOR_RE.match(path.name)
        if m and path.is_file():
            found[m.group(1)] = path
    return found


def parse_predictors(specs: list[str]) -> dict[str, Path]:
    out = {}
    for spec in specs:
        name, _, path = spec.partition("=")
        if not re.fullmatch(r"[a-z0-9][a-z0-9_]*", name) or not path:
            raise SystemExit(f"--predictor expects name=path with a lower-case name, got {spec!r}")
        out[name] = (WORKSPACE / path).resolve() if not os.path.isabs(path) else Path(path)
    return out


def summarise(rows: list[dict]) -> dict[str, float]:
    return {m: float(np.mean([r[m] for r in rows])) for m in METRICS}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictor", action="append", default=[], metavar="NAME=PATH",
                        help="score these predictors instead of discovering scripts/predict_*.sh")
    parser.add_argument("--scores", default=f"scoring/scores_{SLICE}.json")
    parser.add_argument("--breakdown", default=f"scoring/breakdown_{SLICE}.json")
    parser.add_argument("--run-root", default=str(DEFAULT_RUN_ROOT))
    parser.add_argument("--rescore", action="store_true", help="score existing outputs without running predictors")
    parser.add_argument("--categories", default="", help="debugging only: comma-separated subset of categories")
    args = parser.parse_args()

    scores_path = (WORKSPACE / args.scores).resolve()
    breakdown_path = (WORKSPACE / args.breakdown).resolve()
    run_root = Path(args.run_root).resolve()
    restore_stale_guard()
    for p in (scores_path, breakdown_path):
        p.unlink(missing_ok=True)

    manifest = json.loads(MANIFEST.read_text())
    categories = list(manifest["categories"])
    if args.categories:
        subset = [c for c in args.categories.split(",") if c]
        unknown = sorted(set(subset) - set(categories))
        if unknown:
            raise SystemExit(f"unknown categories: {unknown}")
        categories = [c for c in categories if c in subset]
    predictors = parse_predictors(args.predictor) if args.predictor else discover_predictors()
    log(f"predictors: {sorted(predictors)}")

    files = resolve_files(manifest, categories)
    plan = build_plan(manifest, categories)
    n_tasks = len(plan["tasks"])
    log(f"{n_tasks} tasks over {len(categories)} categories, "
        f"{sum(len(manifest['categories'][c]['queries']) for c in categories)} hidden queries")

    scores = {"experiments": {EXPERIMENT: {"results": {name: dict(WORST) for name in predictors}}}}
    breakdown: dict = {"experiment": EXPERIMENT, "methods": {}}
    write_json_atomic(scores_path, scores)

    truth = None
    for name, script in predictors.items():
        run_dir = run_root / name
        out_dir = run_dir / "outputs"
        info: dict = {"predictor": str(script)}
        if not args.rescore:
            if run_dir.exists():
                shutil.rmtree(run_dir)
            out_dir.mkdir(parents=True)
            tasks_json = materialise(plan, files, run_dir / "tasks")
            log(f"running {name}: bash {script} {tasks_json} {out_dir}")
            start = time.time()
            with (run_dir / "predictor.log").open("w") as logf, guard(GUARDED):
                try:
                    rc = subprocess.run(["bash", str(script), str(tasks_json), str(out_dir)],
                                        cwd=WORKSPACE, stdout=logf, stderr=subprocess.STDOUT).returncode
                except OSError as exc:
                    logf.write(f"could not start predictor: {exc}\n")
                    rc = -1
            info.update({"returncode": rc, "seconds": round(time.time() - start, 1)})
            shutil.rmtree(run_dir / "tasks", ignore_errors=True)
            log(f"{name} exited with {rc} after {info['seconds']} s")
        if truth is None:
            truth = build_ground_truth(plan, files)

        per_task = {}
        for task in plan["tasks"]:
            labels, masks = truth[task["task_id"]]
            per_task[task["task_id"]] = {"category": task["category"], "seed": task["seed"],
                                         **score_task(out_dir / f"{task['task_id']}.npz", labels, masks)}
        rows = list(per_task.values())
        result = summarise(rows)
        scores["experiments"][EXPERIMENT]["results"][name] = result
        write_json_atomic(scores_path, scores)

        per_cat = {cat: summarise([r for r in rows if r["category"] == cat]) for cat in categories}
        failed = [t for t, r in per_task.items() if r["status"] != "ok"]
        breakdown["methods"][name] = {**info, "mean": result, "failed_tasks": len(failed),
                                      "per_category": per_cat, "per_task": per_task}
        write_json_atomic(breakdown_path, breakdown)
        log(f"{name}: " + ", ".join(f"{m}={result[m]:.2f}" for m in METRICS) + f" (failed tasks: {len(failed)})")
        for t in failed[:5]:
            log(f"  {t}: {per_task[t]['status']}")

    print(json.dumps(scores, indent=2))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except DataError as exc:
        log(f"ERROR: {exc}")
        sys.exit(3)
