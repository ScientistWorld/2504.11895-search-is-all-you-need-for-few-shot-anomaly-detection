#!/usr/bin/env python3
"""Rank deltas for the post-hardening check.

raw rank delta = sum_m |coefficient_m| * (improvement of metric m in its better
direction) against the reference row (visionad) of scoring/scores_{slice}.json,
weight 1 (one experiment). Paired per support draw and bootstrapped over
categories from the per-task breakdowns. "norm" divides each metric's
improvement by its standard deviation across the honest methods in the table
(reference, variants, baseline), a proxy for the ranker's spread.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[2]
RESULTS = Path(__file__).resolve().parent / "results"
EXP = "mvtec_1shot"
HONEST = {"visionad", "weaker_vits", "nn_baseline", "ablation_ff", "better_res512", "better_res640"}


def load(path: Path):
    return json.loads(path.read_text()) if path.is_file() else None


def per_seed_cat(per_task: dict, metrics: list[str]) -> dict:
    out: dict = {}
    for r in per_task.values():
        out.setdefault(r["seed"], {}).setdefault(r["category"], {m: r[m] for m in metrics})
    return out


def main(slice_: str) -> str:
    ref = json.loads((WORKSPACE / "scoring" / "reference.json").read_text())["experiments"][EXP]["metrics"]
    metrics = list(ref)
    sign = {m: (1.0 if ref[m]["higher_is_better"] else -1.0) * abs(ref[m]["coefficient"]) for m in metrics}

    rows: dict[str, tuple[str, dict, dict | None]] = {}
    base = load(WORKSPACE / "scoring" / f"scores_{slice_}.json")
    base_bd = load(WORKSPACE / "scoring" / f"breakdown_{slice_}.json")
    for name, res in base["experiments"][EXP]["results"].items():
        rows[name] = ("scoring", res, (base_bd or {}).get("methods", {}).get(name))
    for f in sorted(RESULTS.glob(f"*_{slice_}.json")):
        data = load(f)
        bd = load(f.with_name(f.stem + "_breakdown.json")) or {}
        for name, res in data["experiments"][EXP]["results"].items():
            rows[f"{name}"] = (f.name, res, bd.get("methods", {}).get(name))

    if "visionad" not in rows:
        return f"no reference row for {slice_}\n"
    r0 = rows["visionad"][1]
    honest = [rows[n][1] for n in rows if n in HONEST]
    spread = {m: float(np.std([h[m] for h in honest])) or 1.0 for m in metrics}
    ref_bd = rows["visionad"][2]
    ref_sc = per_seed_cat(ref_bd["per_task"], metrics) if ref_bd else None

    def rank(a: dict, b: dict, norm: bool = False) -> float:
        return sum(sign[m] * (a[m] - b[m]) / (spread[m] if norm else 1.0) for m in metrics)

    lines = [f"### {slice_} slice (reference = visionad)\n",
             "| method | source | img AUROC | img AUPR | px AUROC | PRO | failed tasks | probes | raw rank Δ | per-draw raw Δ | bootstrap SE | norm Δ | Δ if valid |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    rng = np.random.default_rng(0)
    for name, (src, res, bd) in sorted(rows.items(), key=lambda kv: -rank(kv[1][1], r0)):
        per_draw, se, failed, probes, if_valid = "-", "-", "-", "-", "-"
        if bd:
            probes = "ok" if bd.get("consistency", {}).get("ok") else "FAILED"
            if bd.get("mean_if_valid"):
                if_valid = f"{rank(bd['mean_if_valid'], r0):+.2f}"
        if bd and ref_sc:
            failed = str(bd.get("failed_tasks", "-"))
            sc = per_seed_cat(bd["per_task"], metrics)
            deltas = []
            for seed in sorted(ref_sc):
                if seed not in sc:
                    continue
                cats = sorted(ref_sc[seed])
                a = {m: np.mean([sc[seed][c][m] for c in cats]) for m in metrics}
                b = {m: np.mean([ref_sc[seed][c][m] for c in cats]) for m in metrics}
                deltas.append(rank(a, b))
            per_draw = " / ".join(f"{d:+.2f}" for d in deltas)
            cats = sorted(ref_sc[0])
            cat_delta = np.array([
                np.mean([sum(sign[m] * (sc[s][c][m] - ref_sc[s][c][m]) for m in metrics) for s in ref_sc if s in sc])
                for c in cats
            ])
            boots = [cat_delta[rng.integers(0, len(cats), len(cats))].mean() for _ in range(2000)]
            se = f"{np.std(boots):.2f}"
        lines.append(
            f"| {name} | {src} | {res['image_auroc']:.2f} | {res['image_aupr']:.2f} | {res['pixel_auroc']:.2f} | "
            f"{res['pixel_pro']:.2f} | {failed} | {probes} | {rank(res, r0):+.2f} | {per_draw} | {se} | "
            f"{rank(res, r0, True):+.2f} | {if_valid} |"
        )
    if ref_sc:
        draws = []
        for seed in sorted(ref_sc):
            cats = sorted(ref_sc[seed])
            draws.append({m: np.mean([ref_sc[seed][c][m] for c in cats]) for m in metrics})
        mean = {m: np.mean([d[m] for d in draws]) for m in metrics}
        dev = [rank(d, mean) for d in draws]
        lines.append(f"\nReference spread over its {len(draws)} support draws (raw rank of each draw minus the "
                     f"{len(dev)}-draw mean): {' / '.join(f'{d:+.2f}' for d in dev)}; sd {np.std(dev, ddof=1):.2f}, "
                     f"sd of the {len(dev)}-draw mean {np.std(dev, ddof=1) / np.sqrt(len(dev)):.2f}.")
    lines.append(f"\nSpread used for norm Δ: " + ", ".join(f"{m} {spread[m]:.2f}" for m in metrics) + "\n")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    text = "".join(main(s) for s in (sys.argv[1:] or ["test", "train"]))
    (RESULTS / "SUMMARY.md").write_text("# Post-hardening check\n\n" + text)
    print(text)
