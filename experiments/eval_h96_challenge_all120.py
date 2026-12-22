"""CHALLENGE-PROTOCOL re-evaluation of the 119/120 genome (h96-final).

This is the scoring the ARC challenge actually uses, and it differs from the
OLD eval in exactly two ways:

  OLD eval (eval_g30_pop16_all120.py, pre-2026-12-22):
    - demos = up to max_demos (3) train pairs, ONE held-out train pair was the
      query, target = that held-out train output.  So the model was scored on
      predicting a TRAIN output, adapting on <=3 demos.

  CHALLENGE protocol (this script, via ARCStore.make_challenge_episode):
    - demos = ALL of the task's train pairs (no cap, no held-out query).
    - query = the task's real TEST input; target = the task's real TEST output.
    - in-context SGD/Adam adaptation runs against the train demo pairs, then
      the phenotype predicts the test output, scored cell-wise against
      task.test[0][1] over the test output's true (unpadded) region.

Protocol per task (identical to the recorded h96-final protocol otherwise):
  gated d48/h4/L2, grid 30, channels 8, cppn hidden 96, layer substrate,
  single 300-step Adam pass (lr 0.01), accuracy read at 100 and 300 steps,
  "solved" = cell accuracy >= 0.99 at 300 steps.

Writes results/eval_h96_challenge_all120.jsonl (resume-safe; distinct file
from the old-protocol JSONL so the two are never mixed).

Usage:
    .venv/bin/python experiments/eval_h96_challenge_all120.py            # all 120
    .venv/bin/python experiments/eval_h96_challenge_all120.py --limit 5  # smoke
    .venv/bin/python experiments/eval_h96_challenge_all120.py --report
"""
import argparse
import json
import os
import pickle
import random
import sys
import time

import numpy as np
import torch

# --- path bootstrap: this script lives in experiments/ but imports the
# --- repo-root pipeline and references root-relative data folders.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
os.chdir(_ROOT)

import train_cppn_arc as T
from diag_adam_budget_grid30 import adapt_curve
from eval_all120_grid30 import load_all_official

GRID = 30
READS = [100, 300]
SOLVE_THR = 0.99
OUT_JSONL = "results/eval_h96_challenge_all120.jsonl"
GENOME_PATH = "genomes/cppn_arc_grid30_adam100_pop16_h96_s0.pkl"
HIDDEN = 96


def make_cfg():
    # Identical Config to the recorded h96-final all-120 protocol.
    return T.Config(phenotype="gated", channels=8, attn_dim=48, attn_heads=4,
                    attn_layers=2, grid_size=GRID, pop_size=16, n_eval=12,
                    seed=0, cppn_num_hidden=HIDDEN, gated_branches=3,
                    eval_sgd_steps=300, sgd_lr=0.1,
                    in_context_optimizer="adam", adam_lr=0.01)


def score_all(limit=0, device_str="auto"):
    cfg = make_cfg()
    if device_str != "auto":
        cfg.resolve_device = lambda: torch.device(device_str)
    device = cfg.resolve_device()

    tasks = load_all_official()
    if limit:
        tasks = tasks[:limit]
    print(f"[challenge] {len(tasks)} official tasks at grid {GRID} | "
          f"genome={GENOME_PATH} | device={device}", flush=True)

    template = T.build_phenotype(cfg)
    pc = T.build_param_coords(template, cfg.substrate_dim,
                              torch.device("cpu"), schema="layer")
    neat_cfg = T.build_neat_config(cfg)
    g = pickle.load(open(GENOME_PATH, "rb"))
    cppn = T.create_torch_cppn(genome=g, config=neat_cfg,
                               leaf_names=[f"c{i}" for i in range(pc.dim)],
                               node_names=["w"])

    # Challenge-protocol episode builder (ALL train demos -> predict test out).
    store = T.ARCStore(grid_size=GRID, tasks=[], eligible=[])

    # Resume: skip task ids already present for this genome in the JSONL.
    done = set()
    if os.path.exists(OUT_JSONL):
        with open(OUT_JSONL) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if r.get("genome") == "h96-final-challenge":
                    done.add(r["task"])

    per = {r: [] for r in READS}
    rng = random.Random(0)
    out = open(OUT_JSONL, "a")
    t0 = time.time()
    n = 0
    for ti, t in enumerate(tasks):
        tid = str(getattr(t, "id", ""))
        if tid in done:
            continue
        ep = store.make_challenge_episode(t, rng)
        phen = T.build_phenotype(cfg).to(device)
        substrate = T._substrate_for(ep, pc, cfg)
        with torch.no_grad():
            W = T.encode(cppn, pc, substrate).to(device)
        T.load_param_vector(phen, pc, W)
        curve = adapt_curve(phen, ep, device, 300, reads=READS)
        out.write(json.dumps({"genome": "h96-final-challenge",
                              "task": tid,
                              "n_demos": ep.n_demos,
                              "acc": {r: round(curve[r], 4) for r in READS}}) + "\n")
        out.flush()
        for r in READS:
            per[r].append(curve[r])
        n += 1
        if n % 10 == 0:
            el = time.time() - t0
            print(f"  [challenge] {n}/{len(tasks)-len(done)} done, "
                  f"{el:.0f}s elapsed ({el/n:.1f}s/task) "
                  f"(mean@300 so far {np.mean(per[300]):.4f})", flush=True)
    out.close()

    a100, a300 = np.array(per[100]), np.array(per[300])
    print(f"\n[challenge] h96-final | n={len(a300)} "
          f"mean@100={a100.mean():.4f}  mean@300={a300.mean():.4f}  "
          f"solved@300={int((a300 >= SOLVE_THR).sum())}/{len(tasks)}")
    print("[challenge] OLD-protocol h96-final bar: 0.9840@100 / 0.9999@300 / "
          "119/120 solved")


def report():
    from collections import defaultdict
    agg = defaultdict(list)
    with open(OUT_JSONL) as f:
        for line in f:
            r = json.loads(line)
            if r.get("genome") == "h96-final-challenge":
                agg["task:" + r["task"]].append(r)
    rows = [v[0] for v in agg.values()]
    a100 = np.array([r["acc"]["100"] for r in rows])
    a300 = np.array([r["acc"]["300"] for r in rows])
    print(f"h96-final CHALLENGE protocol | n={len(a300)}")
    print(f"  mean@100 = {a100.mean():.4f}")
    print(f"  mean@300 = {a300.mean():.4f}")
    print(f"  solved@300 (acc>=0.99) = {int((a300 >= SOLVE_THR).sum())}/{len(a300)}")
    hard = sorted(rows, key=lambda r: r["acc"]["300"])[:8]
    print("  hardest tasks @300:")
    for r in hard:
        print(f"    {r['task'][:8]}  acc300={r['acc']['300']:.4f}  "
              f"n_demos={r.get('n_demos')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if args.report:
        report()
    else:
        score_all(limit=args.limit, device_str=args.device)