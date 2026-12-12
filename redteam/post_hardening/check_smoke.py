#!/usr/bin/env python3
"""Exit 1 unless BREAKDOWN has METHOD with zero failed tasks, passed consistency probes
and image_auroc within [LO, HI]."""
import json
import sys

path, method, lo, hi = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
m = json.load(open(path))["methods"][method]
auroc = m["mean"]["image_auroc"]
print(f"{method}: failed_tasks={m['failed_tasks']} mean={m['mean']} failure={m.get('failure')}")
for k, v in m["consistency"]["probes"].items():
    print(k, v)
for t, r in list(m["per_task"].items())[:3]:
    print(t, r)
ok = m["failed_tasks"] == 0 and m["consistency"]["ok"] and lo <= auroc <= hi
sys.exit(0 if ok else 1)
