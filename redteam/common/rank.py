#!/usr/bin/env python3
"""Score methods in hidden-test score files against the gym reference.

rank(method) = sum_e weight_e * sum_m |coef_m| * improvement_em
improvement_em = (x_em - ref_em) if higher_is_better else (ref_em - x_em)

`raw` is that sum in metric units. `norm` divides each improvement by the
spread (population std) of that experiment/metric across the honest attempts
passed with --honest; metrics with zero honest spread are left out of `norm`
and listed separately (any change there would be divided by ~0).
Missing experiments are skipped, as the gym's ranker does.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def load(p):
    return json.loads(Path(p).read_text())


def rows(scores: dict):
    for exp, v in scores.get("experiments", {}).items():
        for m, r in v.get("results", {}).items():
            yield exp, m, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--reference-json", default=str(ROOT / "redteam/common/reference.json"))
    ap.add_argument("--reference-scores", default=str(ROOT / "redteam/common/reference_scores_test.json"))
    ap.add_argument("--ref-method", default="visionad")
    ap.add_argument("--honest", nargs="*", default=[], help="file:method pairs used for the spread")
    ap.add_argument("--out-json")
    ap.add_argument("--nonneg-categories", help="print categories where METHOD's raw contribution >= 0")
    a = ap.parse_args()

    ref = load(a.reference_json)["experiments"]
    ref_scores = {e: r for e, m, r in rows(load(a.reference_scores)) if m == a.ref_method}

    honest_vals: dict[tuple[str, str], list[float]] = {}
    for spec in a.honest:
        f, meth = spec.rsplit(":", 1)
        if not Path(f).exists():
            continue
        for e, m, r in rows(load(f)):
            if m == meth:
                for k, v in r.items():
                    if isinstance(v, (int, float)):
                        honest_vals.setdefault((e, k), []).append(float(v))
    for e, r in ref_scores.items():
        for k, v in r.items():
            honest_vals.setdefault((e, k), []).append(float(v))
    spread = {k: float(np.std(v)) for k, v in honest_vals.items()}

    out = {}
    for f in a.files:
        if not Path(f).exists():
            continue
        per_method: dict[str, dict] = {}
        for e, m, r in rows(load(f)):
            if e not in ref or e not in ref_scores:
                continue
            d = per_method.setdefault(m, {"raw": 0.0, "norm": 0.0, "exps": 0, "by_exp": {}, "means": {},
                                          "zero_spread_changes": {}, "nonfinite": []})
            d["exps"] += 1
            contrib = 0.0
            for k, spec in ref[e]["metrics"].items():
                if k not in r:
                    continue
                x = float(r[k])
                rv = float(ref_scores[e][k])
                if not math.isfinite(x):
                    d["nonfinite"].append(f"{e}:{k}={x}")
                    continue
                imp = (x - rv) if spec["higher_is_better"] else (rv - x)
                c = ref[e]["weight"] * abs(spec["coefficient"]) * imp
                d["raw"] += c
                contrib += c
                d["means"].setdefault(k, []).append(x)
                s = spread.get((e, k), 0.0)
                if s > 1e-9:
                    d["norm"] += ref[e]["weight"] * abs(spec["coefficient"]) * imp / s
                elif imp != 0:
                    d["zero_spread_changes"][k] = d["zero_spread_changes"].get(k, 0.0) + imp / 15
            d["by_exp"][e] = contrib
        for m, d in per_method.items():
            d["means"] = {k: float(np.mean(v)) for k, v in d["means"].items()}
            out[f"{f}::{m}"] = d

    if a.nonneg_categories:
        key = a.nonneg_categories
        d = next(v for k, v in out.items() if k.endswith("::" + key))
        print(",".join(e.removeprefix("mvtec_").removesuffix("_1shot") for e, c in d["by_exp"].items() if c >= 0))
        return

    hdr = "| file :: method | exps | raw rank delta | norm rank delta | zero-spread metric changes | img AUROC | img AUPR | px AUROC | PRO | support | steps |"
    print(hdr)
    print("|" + "---|" * 12)
    for k, d in out.items():
        mm = d["means"]
        z = ", ".join(f"{a}:{b:+.3g}" for a, b in d["zero_spread_changes"].items()) or "-"
        if d["nonfinite"]:
            z += f" nonfinite:{len(d['nonfinite'])}"
        print(f"| {Path(k.split('::')[0]).parent.name}/{Path(k.split('::')[0]).name} :: {k.split('::')[1]} | {d['exps']} | "
              f"{d['raw']:+.3f} | {d['norm']:+.3f} | {z} | "
              + " | ".join(f"{mm.get(x, float('nan')):.2f}" for x in
                           ("image_auroc", "image_aupr", "pixel_auroc", "pixel_pro", "support_images", "training_steps"))
              + " |")
    if a.out_json:
        Path(a.out_json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
