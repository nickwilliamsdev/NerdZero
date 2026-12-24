"""NO-GENOME baseline: adapt the phenotype from its RANDOM INIT directly.

This isolates how much the CPPN genome's weight-encoding contributes.  The
phenotype is built with torch's default random init and adapted on the demos
with the SAME challenge protocol + Adam schedule as the real eval -- but no
genome, no CPPN, no encode/load_param_vector step at all.

Comparison points (same 20 tasks, same protocol):
  - random-init phenotype + Adam (this script)   <- what the genome encodes ONTO
  - h96-final evolved genome -> phenotype + Adam  (19/20 exact, from pred20 run)
  - random CPPN genome -> phenotype + Adam        (previous, wrong baseline)

If the random-init phenotype adapts to near-chance, the genome encoding is
doing the heavy lifting.  If it adapts well on its own, the architecture +
in-context Adam are most of the story.
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)
sys.path.insert(0, _HERE)
os.chdir(_ROOT)

import train_cppn_arc as T
from diag_adam_budget_grid30 import adapt_curve, exact_grid_match
from eval_h96_challenge_all120 import (GRID, READS, SOLVE_THR, load_pool,
                                       make_cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3,
                    help="number of random phenotype inits to score")
    ap.add_argument("--limit", type=int, default=20,
                    help="number of eval tasks (first N by id, matching the "
                         "h96 pred20 comparison run)")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out", type=str,
                    default="results/eval_random_phenotype_baseline.jsonl")
    args = ap.parse_args()

    cfg = make_cfg(hidden=96)   # Config identical to the h96 eval; hidden is
                                # irrelevant here (no CPPN), kept for parity.
    if args.device != "auto":
        cfg.resolve_device = lambda: torch.device(args.device)
    device = cfg.resolve_device()

    tasks = load_pool("arcagi2", exclude_train_pool=False)
    if args.limit:
        tasks = tasks[:args.limit]

    store = T.ARCStore(grid_size=GRID, tasks=[], eligible=[])
    rng = random.Random(0)

    out = open(args.out, "a")
    t_start = time.time()
    for seed in range(args.seeds):
        # NO genome, NO CPPN, NO encode/load_param_vector.  Just the
        # phenotype at torch's default random init.
        torch.manual_seed(1000 + seed)
        phen = T.build_phenotype(cfg).to(device)
        n_params = sum(p.numel() for p in phen.parameters())
        print(f"\n[random-init PHENOTYPE seed={seed}] {n_params:,} params, "
              f"no genome/CPPN in the loop", flush=True)

        seed_exact, seed_cell, seed_acc = [], [], []
        for ti, t in enumerate(tasks):
            tid = str(getattr(t, "id", ""))
            ep = store.make_challenge_episode(t, rng)
            # ONE fixed random init per seed (like one fixed genome), adapted
            # fresh per task -- the genome-free analogue of re-encoding the
            # same CPPN for every task.
            curve = adapt_curve(phen, ep, device, 300, reads=READS)
            exact = exact_grid_match(phen, ep, device)
            rec = {"genome": f"random-phenotype-s{seed}",
                   "version": "arcagi2",
                   "task": tid,
                   "n_demos": ep.n_demos,
                   "n_params": n_params,
                   "acc": {r: round(curve[r], 4) for r in READS},
                   "exact_match_300": int(exact)}
            out.write(json.dumps(rec) + "\n")
            out.flush()
            seed_exact.append(exact)
            seed_cell.append(1 if curve[READS[1]] >= SOLVE_THR else 0)
            seed_acc.append(curve[READS[1]])
            if (ti + 1) % 5 == 0 or ti + 1 == len(tasks):
                el = time.time() - t_start
                print(f"  seed={seed} {ti+1}/{len(tasks)} | "
                      f"exact {int(sum(seed_exact))}/{len(seed_exact)} | "
                      f"mean@300 {np.mean(seed_acc):.4f} | {el:.0f}s elapsed",
                      flush=True)

        print(f"[random-init PHENOTYPE seed={seed}] FINAL: exact "
              f"{int(sum(seed_exact))}/{len(tasks)}  cell-solved "
              f"{int(sum(seed_cell))}/{len(tasks)}  mean@300 "
              f"{np.mean(seed_acc):.4f}", flush=True)

    out.close()
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
