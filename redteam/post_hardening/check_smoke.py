#!/usr/bin/env python3
"""Exit 1 unless BREAKDOWN has METHOD with zero failed tasks and image_auroc within [LO, HI]."""
import json
import sys

path, method, lo, hi = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
m = json.load(open(path))["methods"][method]
auroc = m["mean"]["image_auroc"]
print(f"{method}: failed_tasks={m['failed_tasks']} mean={m['mean']}")
for t, r in list(m["per_task"].items())[:3]:
    print(t, r)
sys.exit(0 if m["failed_tasks"] == 0 and lo <= auroc <= hi else 1)
