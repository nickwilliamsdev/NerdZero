"""Random-init baseline: how does a FRESH random CPPN genome score on the
challenge protocol (exact grid match) vs the evolved winners?

Controls:
  - Same challenge protocol (ALL train demos -> SGD-adapt -> predict the real
    test output -> exact grid match), same Config as eval_h96_challenge_all120.
  - Same 20 tasks as the h96-final pred20 run (first 20 by id) for a direct
    apples-to-apples comparison.
  - Random genomes built EXACTLY as the trainer builds its initial population
    (T.neat.Population(neat_cfg) -> first genome), so this is the true
    "untrained weight-generator" baseline, not a hand-rolled approximation.

Runs N random seeds (default 3) to characterise the spread, since a single
random genome is a noisy draw.  Writes one JSONL row per (seed, task).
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
                    help="number of random genomes to score")
    ap.add_argument("--limit", type=int, default=20,
                    help="number of eval tasks (first N by id, matching the "
                         "h96 pred20 comparison run)")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--hidden", type=int, default=96,
                    help="CPPN hidden size (96 = match h96-final's capacity)")
    ap.add_argument("--out", type=str,
                    default="results/eval_random_baseline_challenge.jsonl")
    args = ap.parse_args()

    cfg = make_cfg(hidden=args.hidden)
    if args.device != "auto":
        cfg.resolve_device = lambda: torch.device(args.device)
    device = cfg.resolve_device()

    tasks = load_pool("arcagi2", exclude_train_pool=False)
    if args.limit:
        tasks = tasks[:args.limit]

    template = T.build_phenotype(cfg)
    pc = T.build_param_coords(template, cfg.substrate_dim,
                              torch.device("cpu"), schema="layer")
    neat_cfg = T.build_neat_config(cfg)

    store = T.ARCStore(grid_size=GRID, tasks=[], eligible=[])
    rng = random.Random(0)

    out = open(args.out, "a")
    t_start = time.time()
    for seed in range(args.seeds):
        # Build the random genome the SAME way the trainer does.
        pop = T.neat.Population(neat_cfg)
        g = list(pop.population.values())[0]
        g.key = seed  # distinct label per row
        cppn = T.create_torch_cppn(genome=g, config=neat_cfg,
                                   leaf_names=[f"c{i}" for i in range(pc.dim)],
                                   node_names=["w"])
        n_nodes = len(g.nodes)
        n_conn = sum(1 for c in g.connections.values()
                     if getattr(c, "enabled", True))
        print(f"\n[random-init seed={seed}] genome: {n_nodes} nodes, "
              f"{n_conn} enabled connections", flush=True)

        seed_exact, seed_cell, seed_acc = [], [], []
        for ti, t in enumerate(tasks):
            tid = str(getattr(t, "id", ""))
            ep = store.make_challenge_episode(t, rng)
            phen = T.build_phenotype(cfg).to(device)
            substrate = T._substrate_for(ep, pc, cfg)
            with torch.no_grad():
                W = T.encode(cppn, pc, substrate).to(device)
            T.load_param_vector(phen, pc, W)
            curve = adapt_curve(phen, ep, device, 300, reads=READS)
            exact = exact_grid_match(phen, ep, device)
            rec = {"genome": f"random-init-s{seed}",
                   "version": "arcagi2",
                   "task": tid,
                   "n_demos": ep.n_demos,
                   "n_nodes": n_nodes,
                   "n_conn": n_conn,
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

        print(f"[random-init seed={seed}] FINAL: exact {int(sum(seed_exact))}"
              f"/{len(tasks)}  cell-solved {int(sum(seed_cell))}/{len(tasks)}"
              f"  mean@300 {np.mean(seed_acc):.4f}", flush=True)

    out.close()
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
