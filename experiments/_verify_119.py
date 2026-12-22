"""Verify what the 119/120 headline actually measures.

1. Train-pool vs official-test task-id overlap (contamination check).
2. Recompute h96-final headline from raw per-task JSONL.
3. Confirm the scored query/target pairs come from task.train only.
"""
import json, random, sys
import numpy as np

sys.path.insert(0, ".")
import arckit
import train_cppn_arc as T

# 1) id overlap between the 1000-task train pool and the 120 official test tasks
train_ds, test_ds = arckit.load_data()
tr_ids = {t.id for t in train_ds.tasks}
te_ids = {t.id for t in test_ds.tasks}
print("train tasks:", len(tr_ids), "| official test tasks:", len(te_ids),
      "| id overlap:", len(tr_ids & te_ids))

# 2) recompute headline from raw per-task JSONL
rows = [json.loads(l) for l in open("results/eval_g30_pop16_all120_final.jsonl")]
for gk in ("h96-final", "g30-final", "g30-bestseen"):
    sel = [r for r in rows if r["genome"] == gk]
    a100 = np.array([r["acc"]["100"] for r in sel])
    a300 = np.array([r["acc"]["300"] for r in sel])
    print(f"{gk:14s} n={len(a300)} mean@100={a100.mean():.4f} "
          f"mean@300={a300.mean():.4f} solved@300={(a300 >= 0.99).sum()}/{len(a300)}")

# 3) prove make_episode builds query/target from task.train, never task.test.
#    Instrument: monkeypatch to record which pair index was chosen, for a
#    few official test tasks with known train pair shapes.
orig = T.ARCStore.make_episode
chosen = []

def spy(self, task, max_demos, rng):
    ep = orig(self, task, max_demos, rng)
    pairs = list(task.train)
    # identify which train pair matches query_in by shape + pixel identity
    q = (ep.query_in.squeeze(0).numpy() * 9.0).round()
    hit = -1
    for i, (x, y) in enumerate(pairs):
        x = np.asarray(x)
        if q[:x.shape[0], :x.shape[1]].tolist() == x.tolist():
            hit = i
            break
    tgt = (ep.target.squeeze(0).numpy() * 9.0).round()
    hit_t = -1
    for i, (x, y) in enumerate(pairs):
        y = np.asarray(y)
        if tgt[:y.shape[0], :y.shape[1]].tolist() == y.tolist():
            hit_t = i
            break
    # test inputs for cross-check
    tins = [np.asarray(tx) for tx, _ in task.test]
    test_hit = -1
    for j, tx in enumerate(tins):
        if q[:tx.shape[0], :tx.shape[1]].tolist() == tx.tolist():
            test_hit = j
            break
    chosen.append((task.id[:8], hit, hit_t, test_hit,
                   len(task.train), len(task.test)))
    return ep

T.ARCStore.make_episode = spy

store = T.ARCStore.load(30, seed=0)
rng = random.Random(0)
for t in test_ds.tasks[:5]:
    store.make_episode(t, 3, rng)

T.ARCStore.make_episode = orig
print("\n(task8, query=train_pair_idx, target=train_pair_idx, test_input_idx, n_train, n_test)")
bad = 0
for tid, qi, qt, th, ntr, nte in chosen:
    ok = (qi >= 0 and qi == qt and th == -1)
    bad += (not ok)
    print(f"  {tid}  q={qi} t={qt} test={th}  ntrain={ntr} ntest={nte}  {'OK' if ok else 'BAD'}")
print("contaminated episodes:", bad)