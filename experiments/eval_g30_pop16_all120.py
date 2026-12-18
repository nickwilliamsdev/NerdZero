"""Score the grid-30 pop16 run's genomes on the FULL 120 official tasks
(grid 30, single 300-step Adam pass read @100 and @300):

  g30-final    : saved winner (in-sample fitness 0.9915, gen 30)
  g30-bestseen : per-gen best-seen checkpoint (0.9968, gen 22)

Compared against the recorded grid-15-transfer bar (all-120: 0.9992 @300,
0.9631 @100, 119/120 solved) and the random baseline (0.9183 @300, 42/120
solved; per-task in eval_all120_grid30.jsonl). No random arm here — the
baseline is already recorded.

The two genomes are independent, so run them as two parallel processes
(one per genome) to halve wall-time, then a report pass:

    python eval_g30_pop16_all120.py --genome g30-final      &
    python eval_g30_pop16_all120.py --genome g30-bestseen   &
    python eval_g30_pop16_all120.py --report

Both scoring passes append to the same JSONL (task ids are unique per
genome label, so the report pass dedupes by genome+task).
"""
import argparse
import json
import pickle
import random

import numpy as np
import torch

# --- path bootstrap: this script lives in experiments/ but imports the
# --- repo-root pipeline and references root-relative data folders.
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)

import train_cppn_arc as T
from diag_adam_budget_grid30 import adapt_curve
from eval_all120_grid30 import load_all_official

GRID = 30
READS = [100, 300]
SOLVE_THR = 0.99
OUT_JSONL = "results/eval_g30_pop16_all120_final.jsonl"

GENOME_SPECS = {
    # label -> (path, cppn_num_hidden)
    "g30-final":    ("genomes/cppn_arc_grid30_adam100_pop16_e12_s0.pkl", 48),
    "g30-bestseen": ("genomes/cppn_arc_grid30_adam100_pop16_e12_s0.pkl.ckpt", 48),
    "h96-final":    ("genomes/cppn_arc_grid30_adam100_pop16_h96_s0.pkl", 96),
    "pop32-final":  ("genomes/cppn_arc_grid30_adam100_pop32_e12_s0.pkl", 48),
    "pop32-bestseen": ("genomes/cppn_arc_grid30_adam100_pop32_e12_s0.pkl.ckpt", 48),
    "h144-final":   ("genomes/cppn_arc_grid30_adam100_pop16_h144_s0.pkl", 144),
    "h144-bestseen": ("genomes/cppn_arc_grid30_adam100_pop16_h144_s0.pkl.ckpt", 144),
    # MuZero-style MCTS winner (warm-started from h96, 12 rounds x 16 sims,
    # in-protocol best 0.9997; cppn_arc_mcts_h96_s0.pkl at repo root).
    "mcts-h96":     ("cppn_arc_mcts_h96_s0.pkl", 96),
}


def _task_ids():
    return [str(getattr(t, "id", "")) for t in load_all_official()]


def score_one(label):
    store = T.ARCStore.load(GRID, seed=0)
    tasks = load_all_official()
    print(f"[{label}] {len(tasks)} official tasks at grid {GRID}", flush=True)

    path, hidden = GENOME_SPECS[label]
    cfg = T.Config(phenotype='gated', channels=8, attn_dim=48, attn_heads=4,
                   attn_layers=2, grid_size=GRID, pop_size=16, n_eval=12,
                   seed=0, cppn_num_hidden=hidden, gated_branches=3,
                   eval_sgd_steps=300, sgd_lr=0.1,
                   in_context_optimizer='adam', adam_lr=0.01)
    template = T.build_phenotype(cfg)
    pc = T.build_param_coords(template, cfg.substrate_dim, torch.device("cpu"),
                              schema="layer")
    neat_cfg = T.build_neat_config(cfg)
    device = cfg.resolve_device()
    g = pickle.load(open(path, "rb"))
    cppn = T.create_torch_cppn(genome=g, config=neat_cfg,
                               leaf_names=[f"c{i}" for i in range(pc.dim)],
                               node_names=["w"])
    per = {r: [] for r in READS}
    rng = random.Random(0)
    out = open(OUT_JSONL, "a")
    for ti, t in enumerate(tasks):
        ep = store.make_episode(t, cfg.max_demos, rng)
        phen = T.build_phenotype(cfg).to(device)
        substrate = T._substrate_for(ep, pc, cfg)
        with torch.no_grad():
            W = T.encode(cppn, pc, substrate).to(device)
        T.load_param_vector(phen, pc, W)
        curve = adapt_curve(phen, ep, device, 300, reads=READS)
        out.write(json.dumps({"genome": label,
                              "task": str(getattr(t, "id", "")),
                              "acc": {r: curve[r] for r in READS}}) + "\n")
        out.flush()
        for r in READS:
            per[r].append(curve[r])
        if ti % 10 == 0:
            print(f"  [{label}] task {ti}/{len(tasks)} "
                  f"(mean@300 so far {np.mean(per[300]):.3f})", flush=True)
    out.close()

    a100, a300 = np.array(per[100]), np.array(per[300])
    print(f"\n[{label}] mean@100={a100.mean():.4f}  mean@300={a300.mean():.4f}  "
          f"solved@300={int((a300 >= SOLVE_THR).sum())}/{len(tasks)}")
    print(f"[{label}] grid-15 bar: 0.9631@100 / 0.9992@300 / 119 solved; "
          f"random: 0.7731@100 / 0.9183@300 / 42 solved")


def report():
    results = {}
    seen = set()
    for line in open(OUT_JSONL):
        r = json.loads(line)
        key = (r["genome"], r["task"])
        if key in seen:
            continue
        seen.add(key)
        d = results.setdefault(r["genome"], {x: [] for x in READS})
        for x in READS:
            d[x].append(r["acc"][str(x)])
    ids = _task_ids()
    print(f"\n{'genome':14s} | {'mean@100':>9} | {'mean@300':>9} | {'solved@300':>10}")
    print("-" * 52)
    for k, v in results.items():
        a100, a300 = np.array(v[100]), np.array(v[300])
        print(f"{k:14s} | {a100.mean():>9.4f} | {a300.mean():>9.4f} | "
              f"{int((a300 >= SOLVE_THR).sum()):>4d}/{len(ids)}")
    print("\ngrid-15-transfer bar:  0.9631 @100 / 0.9992 @300 / 119/120 solved")
    print("random baseline:         0.7731 @100 / 0.9183 @300 / 42/120 solved")

    g15_300, g15_100 = {}, {}
    for line in open("results/eval_all120_grid30.jsonl"):
        r = json.loads(line)
        if r["genome"] == "grid15-winner":
            g15_300[r["task"]] = r["acc"]["300"]; g15_100[r["task"]] = r["acc"]["100"]
    for k, v in results.items():
        a300, a100 = v[300], v[100]
        worse300 = [(tid, g15_300[tid], a300[i]) for i, tid in
                    enumerate(ids) if tid in g15_300 and g15_300[tid] - a300[i] > 0.05]
        worse100 = [(tid, g15_100[tid], a100[i]) for i, tid in
                    enumerate(ids) if tid in g15_100 and g15_100[tid] - a100[i] > 0.05]
        print(f"\n{k}: loses to g15 by >0.05 on @100 for {len(worse100)} tasks, "
              f"@300 for {len(worse300)} tasks")
        for tid, old, new in (worse300[:12] + worse100[:12]):
            print(f"  {tid} g15={old:.3f} {k}={new:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--genome", choices=list(GENOME_SPECS))
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if args.report:
        return report()
    if not args.genome:
        ap.error("give --genome NAME (scoring) or --report (summary)")
    return score_one(args.genome)


if __name__ == "__main__":
    main()
