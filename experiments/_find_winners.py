"""Scan the old-protocol eval results for every distinct genome label and its
ARC-AGI-2 score, so we can pick the 'other winners' (scores similar to
h96-final's 0.9999@300 / 119/120) to re-evaluate under the challenge protocol.

Reads results/eval_cross_version.jsonl (and the other all120 files) and prints
each label's mean@100 / mean@300 / solved count on the ARC-AGI-2 official split.
"""
import json
import os
from collections import defaultdict

import numpy as np

RESULTS = "results"
# Files that contain ARC-AGI-2 official-split per-task rows.
FILES = [
    "eval_cross_version.jsonl",
    "eval_g30_pop16_all120_final.jsonl",
    "eval_esfit_pop100_all120.jsonl",
    "eval_all120_grid30.jsonl",
]

SOLVE_THR = 0.99

# label -> {read -> [accs]}
agg = defaultdict(lambda: defaultdict(list))
# also track which file each label came from
src = defaultdict(set)

for fn in FILES:
    path = os.path.join(RESULTS, fn)
    if not os.path.exists(path):
        print(f"[skip] {fn} (missing)")
        continue
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            label = r.get("label") or r.get("genome") or r.get("model")
            if not label:
                continue
            acc = r.get("acc") or {}
            if isinstance(acc, dict):
                for read, v in acc.items():
                    if isinstance(v, (int, float)):
                        agg[label][int(read)].append(float(v))
            # some files may store acc100/acc300 directly
            for key, read in (("acc100", 100), ("acc300", 300)):
                if key in r and isinstance(r[key], (int, float)):
                    agg[label][read].append(float(r[key]))
            src[label].add(fn)

print(f"{'label':<42} {'n':>4} {'mean@100':>9} {'mean@300':>9} {'solved':>7}")
print("-" * 78)
rows = []
for label, reads in agg.items():
    if 300 not in reads and 100 not in reads:
        continue
    n = len(reads.get(300, reads.get(100, [])))
    m100 = np.mean(reads[100]) if 100 in reads else float("nan")
    m300 = np.mean(reads[300]) if 300 in reads else float("nan")
    solved = int((np.array(reads[300]) >= SOLVE_THR).sum()) if 300 in reads else 0
    rows.append((label, n, m100, m300, solved))

# Sort by mean@300 desc (the headline metric), fall back to @100.
rows.sort(key=lambda r: (-(r[3] if r[3] == r[3] else -1), -(r[2] if r[2] == r[2] else -1)))
for label, n, m100, m300, solved in rows:
    print(f"{label:<42} {n:>4} {m100:>9.4f} {m300:>9.4f} {solved:>4}/{n}")

print("\n=== source files per label ===")
for label in sorted(src):
    print(f"{label:<42} <- {sorted(src[label])}")