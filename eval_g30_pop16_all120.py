"""Grid-30 pop16 run is DONE. Score its two candidates on the FULL 120
official test tasks (grid 30, single 300-step Adam pass read @100 and @300):

  g30-final    : the run's saved winner (in-sample fitness 0.9915, gen 30)
  g30-bestseen : the per-gen best-seen checkpoint (0.9968, gen 22)

Compared against the already-recorded grid-15-transfer bar
(all-120: 0.9992 @300, 0.9631 @100, 119/120 solved) and the random
baseline (0.9183 @300, 42/120 solved, per-task in
eval_all120_grid30.jsonl). No random arm here — the baseline exists.

Decision: if either g30 genome beats g15-transfer at @100 (the sample-
efficiency axis, where the genome's value is biggest) or ties at @300,
grid-30-native selection has earned its compute. If it lands clearly
below, the grid-15 genome transferred is still the artifact.
"""
import json
import pickle
import random

import numpy as np
import torch

import train_cppn_arc as T
from diag_adam_budget_grid30 import adapt_curve
from eval_all120_grid30 import load_all_official

GRID = 30
READS = [100, 300]
SOLVE_THR = 0.99


def main():
    store = T.ARCStore.load(GRID, seed=0)
    tasks = load_all_official()
    print(f"{len(tasks)} official tasks at grid {GRID}", flush=True)

    cfg = T.Config(phenotype='gated', channels=8, attn_dim=48, attn_heads=4,
                   attn_layers=2, grid_size=GRID, pop_size=16, n_eval=12,
                   seed=0, cppn_num_hidden=48, gated_branches=3,
                   eval_sgd_steps=300, sgd_lr=0.1,
                   in_context_optimizer='adam', adam_lr=0.01)
    template = T.build_phenotype(cfg)
    pc = T.build_param_coords(template, cfg.substrate_dim, torch.device("cpu"),
                              schema="layer")
    neat_cfg = T.build_neat_config(cfg)
    device = cfg.resolve_device()

    genomes = [
        ("g30-final",    "cppn_arc_grid30_adam100_pop16_e12_s0.pkl"),
        ("g30-bestseen", "cppn_arc_grid30_adam100_pop16_e12_s0.pkl.ckpt"),
    ]
    out = open("eval_g30_pop16_all120.jsonl", "w")
    results = {}
    rng = random.Random(0)

    for label, path in genomes:
        g = pickle.load(open(path, "rb"))
        cppn = T.create_torch_cppn(genome=g, config=neat_cfg,
                                   leaf_names=[f"c{i}" for i in range(pc.dim)],
                                   node_names=["w"])
        per = {r: [] for r in READS}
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
                print(f"  {label} task {ti}/{len(tasks)} "
                      f"(mean@300 so far {np.mean(per[300]):.3f})", flush=True)
        results[label] = per
    out.close()

    print(f"\n{'genome':14s} | {'mean@100':>9} | {'mean@300':>9} | {'solved@300':>10}")
    print("-" * 52)
    for k, v in results.items():
        a100, a300 = np.array(v[100]), np.array(v[300])
        print(f"{k:14s} | {a100.mean():>9.4f} | {a300.mean():>9.4f} | "
              f"{int((a300 >= SOLVE_THR).sum()):>4d}/{len(tasks)}")
    print("\ngrid-15-transfer bar:  0.9631 @100 / 0.9992 @300 / 119/120 solved")
    print("random baseline:         0.7731 @100 / 0.9183 @300 / 42/120 solved")

    # per-task vs the recorded g15 numbers (same task ids)
    g15_300, rand_300, g15_100 = {}, {}, {}
    try:
        for line in open("eval_all120_grid30.jsonl"):
            r = json.loads(line)
            tid = r["task"]
            if r["genome"] == "grid15-winner":
                g15_300[tid] = r["acc"][300]; g15_100[tid] = r["acc"][100]
            elif r["genome"] == "random":
                rand_300[tid] = r["acc"][300]
        a300 = results["g30-final"][300]; a100 = results["g30-final"][100]
        ids = [str(getattr(t, "id", "")) for t in tasks]
        worse100 = [(tid, g15_100[tid], a100[i]) for i, tid in
                    enumerate(ids) if g15_100.get(tid, 1) - a100[i] > 0.05]
        worse300 = [(tid, g15_300[tid], a300[i]) for i, tid in
                    enumerate(ids) if g15_300.get(tid, 1) - a300[i] > 0.05]
        print(f"\ng30-final loses to g15 by >0.05: @100 on {len(worse100)} tasks, "
              f"@300 on {len(worse300)} tasks")
        for tid, old, new in (worse300[:15] + worse100[:15]):
            print(f"  {tid} g15={old:.3f} g30={new:.3f}")
    except FileNotFoundError:
        print("\n(no g15 jsonl for per-task comparison)")


if __name__ == "__main__":
    main()
