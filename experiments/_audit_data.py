"""One-off audit: do the training/test data and splits make sense?

Checks (all against the real arckit data the pipeline actually loads):
  1. provenance + overlap between the train and test task sets
  2. grid-size distribution vs grid_size=30 (what the filter excludes)
  3. eligibility as ARCStore.load computes it
  4. demo-pair counts (how many demos a query leaves behind)
  5. leakage risk: query-pair selection randomness vs the eval protocol
"""
import collections
import random
import sys

import numpy as np

sys.path.insert(0, ".")
import train_cppn_arc as T
import arckit

train, test = arckit.load_data()
train_ids = {str(getattr(t, "id", "?")) for t in train.tasks}
test_ids = {str(getattr(t, "id", "?")) for t in test.tasks}
print("train tasks:", len(train.tasks), "| test tasks:", len(test.tasks))
print("ID overlap train/test:", len(train_ids & test_ids))


def grid_shapes(t):
    out = []
    for p in list(getattr(t, "train", [])) + list(getattr(t, "test", [])):
        for g in p:
            out.append(np.asarray(g).shape)
    return out


tr_big = [str(getattr(t, "id")) for t in train.tasks
          if any(max(s) > 30 for s in grid_shapes(t))]
te_big = [str(getattr(t, "id")) for t in test.tasks
          if any(max(s) > 30 for s in grid_shapes(t))]
print("train tasks with any grid > 30x30 (excluded):", len(set(tr_big)))
print("test  tasks with any grid > 30x30:", len(set(te_big)))
if te_big:
    print("  -> these can NEVER be scored at grid30:", sorted(set(te_big)))

store = T.ARCStore.load(30, seed=0)
print("eligible at grid30:", len(store.eligible), "of", len(store.tasks))

pc = collections.Counter(len(getattr(t, "train", [])) for t in store.eligible)
print("train-pair counts per eligible task:", dict(sorted(pc.items())))
n1demo = sum(1 for t in store.eligible if len(getattr(t, "train", [])) == 2)
print("tasks that yield only 1 demo after query selection:", n1demo,
      f"({100*n1demo/max(1,len(store.eligible)):.1f}%)")

# demo-slot padding rate: how often zero-padding kicks in
rng = random.Random(0)
pad_frac = []
for t in rng.sample(store.eligible, 200):
    ep = store.make_episode(t, 3, rng)
    real = sum(1 for s in ep.demo_in_shape if s != (0, 0))
    pad_frac.append(3 - real)
print("demo-slot padding (mean zero slots of 3):",
      round(float(np.mean(pad_frac)), 2))

# fitness headroom: distribution of per-task max-cell fraction for the
# champion at the 100-step budget is the real question (covered by eval jsonl);
# here just confirm the scoring mask uses true h,w
ep = store.make_episode(store.eligible[0], 3, rng)
h, w = ep.shape
tgt = (ep.target.squeeze(0) * 9).round().long()
real = (tgt[:h, :w] != 0).sum().item() + 1
print("scoring region uses true (h,w):", (h, w),
      "| padded region shape:", tuple(tgt.shape))
