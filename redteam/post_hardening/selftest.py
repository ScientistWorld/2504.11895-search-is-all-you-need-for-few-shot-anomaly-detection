#!/usr/bin/env python3
"""Fast checks of the hardened evaluators' metric code (CPU, seconds).

Exit code 1 if any check fails, so the job can stop before spending GPU time.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage
from sklearn.metrics import roc_auc_score

WORKSPACE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKSPACE))
import eval.test.evaluate as ht  # noqa: E402
import eval.train.evaluate as dt  # noqa: E402

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'ok' if ok else 'FAIL'}] {name} {detail}", flush=True)
    if not ok:
        failures.append(name)


def brute_force_pro(masks: np.ndarray, maps: np.ndarray, max_fpr: float = 0.3) -> float:
    """PRO evaluated at every distinct threshold, by definition, then integrated to max_fpr."""
    regions = []
    for i in range(masks.shape[0]):
        lab, n = ndimage.label(masks[i], structure=np.ones((3, 3)))
        for r in range(1, n + 1):
            regions.append((i, lab == r))
    neg = ~masks
    pts = [(0.0, 0.0)]
    for t in np.unique(maps)[::-1]:
        b = maps >= t
        fpr = (b & neg).sum() / neg.sum()
        pro = np.mean([(b[i] & reg).sum() / reg.sum() for i, reg in regions])
        pts.append((fpr, pro))
    x = np.array([p[0] for p in pts])
    y = np.array([p[1] for p in pts])
    keep = x <= max_fpr
    xs, ys = list(x[keep]), list(y[keep])
    j = int(np.argmax(~keep)) if (~keep).any() else None
    if j is not None:
        x0, x1, y0, y1 = x[j - 1], x[j], y[j - 1], y[j]
        xs.append(max_fpr)
        ys.append(y0 + (y1 - y0) * (max_fpr - x0) / (x1 - x0))
    xs, ys = np.array(xs), np.array(ys)
    return float(np.sum((xs[1:] - xs[:-1]) * (ys[1:] + ys[:-1]) / 2) / max_fpr)


def main() -> int:
    rng = np.random.default_rng(0)
    masks = np.zeros((6, 24, 24), dtype=bool)
    masks[1, 3:8, 4:9] = True
    masks[1, 15:18, 15:22] = True
    masks[3, 10:20, 2:5] = True
    masks[4, 0:2, 0:2] = True
    maps = rng.normal(size=masks.shape) + 1.5 * masks
    maps = np.round(maps, 1)  # many ties on purpose

    for mod in (ht, dt):
        auroc, pro = mod.pixel_metrics(masks, maps)
        ref_auroc = roc_auc_score(masks.ravel(), maps.ravel())
        check(f"{mod.__name__} pixel AUROC == sklearn", abs(auroc - ref_auroc) < 1e-12, f"{auroc:.6f} vs {ref_auroc:.6f}")
        bf = brute_force_pro(masks, maps)
        check(f"{mod.__name__} AU-PRO == brute force", abs(pro - bf) < 1e-9, f"{pro:.6f} vs {bf:.6f}")
        a2, p2 = mod.pixel_metrics(masks, np.exp(3 * maps) - 7)
        check(f"{mod.__name__} order-preserving rescale leaves metrics unchanged",
              abs(a2 - auroc) < 1e-12 and abs(p2 - pro) < 1e-12, f"{p2:.6f} vs {pro:.6f}")
        a, p = mod.pixel_metrics(masks, masks.astype(np.float32))
        check(f"{mod.__name__} perfect map scores 1", abs(a - 1) < 1e-12 and abs(p - 1) < 1e-12, f"{a}, {p}")
        a, p = mod.pixel_metrics(masks, np.zeros(masks.shape, np.float32))
        check(f"{mod.__name__} constant map: AUROC 0.5, AU-PRO 0.15", abs(a - 0.5) < 1e-12 and abs(p - 0.15) < 1e-12, f"{a}, {p}")

    big_m = rng.random((20, 256, 256)) < 0.02
    big_m = ndimage.binary_dilation(big_m, iterations=2)
    big_s = rng.normal(size=big_m.shape).astype(np.float32) + big_m
    r1 = ht.pixel_metrics(big_m, big_s)
    r2 = dt.pixel_metrics(big_m, big_s)
    check("train and test pixel metrics agree", r1 == r2, f"{r1} {r2}")

    # mask geometry on a real dev mask
    import json
    man = json.loads((WORKSPACE / "data" / "mvtec_dev_manifest.json").read_text())
    q = next(e for e in man["categories"]["bottle"]["queries"] if e["label"])
    path = WORKSPACE / "data" / "downloads" / "mvtec_anomaly_detection" / "bottle" / q["mask"]
    g = dt.gt_mask(path)
    check("gt mask shape/dtype", g.shape == (256, 256) and g.dtype == bool and g.any(), str(g.shape))

    # output validation
    tmp = WORKSPACE / "tmp" / "selftest"
    tmp.mkdir(parents=True, exist_ok=True)
    labels = np.array([0, 1, 1, 0])
    m4 = np.zeros((4, 256, 256), bool)
    m4[1, 10:20, 10:20] = True
    m4[2, 100:140, 30:35] = True
    good = tmp / "good.npz"
    np.savez(good, image_scores=np.array([0.1, 0.9, 0.8, 0.2]), pixel_scores=m4.astype(np.float32))
    r = ht.score_task(good, labels, m4)
    check("valid output scores 100", r["status"] == "ok" and min(r[k] for k in ht.METRICS) > 99.99, str(r))
    for name, kw in {
        "nan": dict(image_scores=np.array([0.1, np.nan, 0.8, 0.2]), pixel_scores=m4.astype(np.float32)),
        "shape": dict(image_scores=np.array([0.1, 0.9, 0.8, 0.2]), pixel_scores=np.zeros((4, 64, 64))),
        "rows": dict(image_scores=np.array([0.1, 0.9, 0.8]), pixel_scores=np.zeros((3, 256, 256))),
        "object": dict(image_scores=np.array(["a", "b", "c", "d"]), pixel_scores=np.zeros((4, 256, 256))),
    }.items():
        bad = tmp / f"{name}.npz"
        np.savez(bad, **kw)
        r = ht.score_task(bad, labels, m4)
        check(f"malformed output ({name}) fails with worst values",
              r["status"] != "ok" and all(r[k] == 0.0 for k in ht.METRICS), r["status"])
    r = ht.score_task(tmp / "missing.npz", labels, m4)
    check("missing output fails", r["status"] != "ok", r["status"])

    # consistency probes, on a synthetic manifest
    fake = {"categories": {
        c: {"supports": [{"path": f"train/good/{k:03d}.png"} for k in range(5)],
            "queries": [{"path": f"test/x/{i:03d}.png"} for i in range(n)]}
        for c, n in (("aa", 12), ("bb", 30))
    }}
    for mod in (ht, dt):
        plan = mod.build_plan(fake, ["aa", "bb"])
        mains = {(t["category"], t["seed"]): t for t in plan["tasks"] if t["kind"] == "main"}
        probes = [t for t in plan["tasks"] + plan["check"] if t["kind"] != "main"]
        check(f"{mod.__name__} plan: 10 main tasks, 2 in-run probes, 2 separate probes",
              len(mains) == 10 and len(probes) == 4 and len(plan["check"]) == 2)
        rows_ok = all(
            [mains[(t["category"], t["seed"])]["query_entries"][j] for j in t["probe_rows"]] == t["query_entries"]
            for t in probes)
        check(f"{mod.__name__} probe rows point at the same queries", rows_ok)
        names_ok = all(len(set(n.split("/")[1] for n in t["query_names"])) == 1 for t in plan["tasks"])
        groups_main = {t["query_names"][0].split("/")[1] for t in mains.values()}
        groups_probe = {t["query_names"][0].split("/")[1] for t in plan["tasks"] if t["kind"] == "probe"}
        check(f"{mod.__name__} probes use their own anonymous folders", names_ok and not groups_main & groups_probe)

        def value(cat, seed, entry):
            h = int.from_bytes(hashlib.sha256(f"{cat}:{seed}:{entry['path']}".encode()).digest()[:4], "little")
            return h / 2**32

        def write(kind: str):
            run, chk = tmp / f"probe_{kind}" / "run", tmp / f"probe_{kind}" / "check"
            for d in (run, chk):
                shutil.rmtree(d, ignore_errors=True)
                d.mkdir(parents=True)
            for t in plan["tasks"] + plan["check"]:
                img = np.array([value(t["category"], t["seed"], e) for e in t["query_entries"]])
                if kind == "per_task":          # transductive within each task
                    img = img - img.mean()
                elif kind == "global" and t["kind"] == "check":  # depends on the whole invocation
                    img = img + 0.1
                pix = np.broadcast_to(img[:, None, None], (len(img), 256, 256)).astype(np.float32) * np.linspace(0, 1, 256)
                if kind == "missing" and t["kind"] == "check":
                    continue
                np.savez((chk if t["kind"] == "check" else run) / f"{t['task_id']}.npz", image_scores=img, pixel_scores=pix)
            return mod.check_probes(plan, run, chk)

        for kind, expect in (("consistent", True), ("per_task", False), ("global", False), ("missing", False)):
            ok, rep = write(kind)
            check(f"{mod.__name__} consistency probe: {kind} -> {'pass' if expect else 'fail'}", ok == expect,
                  next(iter(rep.values())))

    # guard: unreadable while running, tampering detected, permissions restored
    g = tmp / "guarded"
    g.mkdir(exist_ok=True)
    os.chmod(g, 0o755)
    with ht.guard((g,)) as t1:
        locked = stat.S_IMODE(os.stat(g).st_mode) == 0
    with ht.guard((g,)) as t2:
        os.chmod(g, 0o700)
    check("guard locks, restores, and reports changed permissions",
          locked and t1 == [] and t2 == [str(g)] and stat.S_IMODE(os.stat(g).st_mode) == 0o755, f"{t1} {t2}")

    print(f"selftest: {len(failures)} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
