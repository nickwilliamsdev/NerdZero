"""Cross-version transfer eval: does the MCTS winner generalize to OTHER
ARC dataset versions (Kaggle 2025 / Kaggle 2024 / ARC 2019), not just the
ARC-AGI-2 official test set it was selected against?

Protocol mirrors experiments/eval_g30_pop16_all120.py exactly (same Config,
same 300-step Adam single pass, reads @100/@300, same eligibility filter:
every train+test pair <= GRID x GRID), with one change: the task pool comes
from a different arckit dataset version. The genome never saw these tasks —
they are a genuine out-of-sample test of the CPPN's in-context adaptation.

Usage:
  eval_cross_version.py --version kaggle2025 [--genome mcts-h96] [--limit N]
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

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
os.chdir(_ROOT)

import train_cppn_arc as T
from diag_adam_budget_grid30 import adapt_curve

GRID = 30
READS = [100, 300]
SOLVE_THR = 0.99
OUT_JSONL = "results/eval_cross_version.jsonl"

GENOMES = {
    "mcts-h96": ("cppn_arc_mcts_h96_s0.pkl", 96),
    "h96-final": ("genomes/cppn_arc_grid30_adam100_pop16_h96_s0.pkl", 96),
}


def load_pool(version):
    """Official-style eval pool from a given arckit dataset version."""
    import arckit
    _, test_ds = arckit.load_data(version=version)
    ok = []
    for t in test_ds.tasks:
        fit = True
        for grp in ("train", "test"):
            for x, y in getattr(t, grp, []):
                x, y = np.asarray(x), np.asarray(y)
                if max(x.shape) > GRID or max(y.shape) > GRID:
                    fit = False
                    break
            if not fit:
                break
        if fit:
            ok.append(t)
    return ok


def make_cfg(hidden):
    return T.Config(
        phenotype='gated', channels=8, attn_dim=48, attn_heads=4,
        attn_layers=2, grid_size=GRID, pop_size=16, n_eval=12, seed=0,
        cppn_num_hidden=hidden, gated_branches=3,
        eval_sgd_steps=300, sgd_lr=0.1,
        in_context_optimizer='adam', adam_lr=0.01,
    )


def score_genome(genome_key, version, limit, device_str="auto"):
    path, hidden = GENOMES[genome_key]
    with open(path, 'rb') as f:
        g = pickle.load(f)

    cfg = make_cfg(hidden)
    cfg.resolve_device = lambda: (torch.device(device_str)
                                  if device_str != "auto" else
                                  (torch.device("cuda") if torch.cuda.is_available()
                                   else torch.device("cpu")))
    device = cfg.resolve_device()

    template = T.build_phenotype(cfg)
    pc = T.build_param_coords(template, cfg.substrate_dim,
                              torch.device("cpu"), schema="layer")
    neat_cfg = T.build_neat_config(cfg)
    cppn = T.create_torch_cppn(genome=g, config=neat_cfg,
                               leaf_names=[f"c{i}" for i in range(pc.dim)],
                               node_names=["w"])

    store = T.ARCStore.load(GRID, seed=0)  # for make_episode only
    tasks = load_pool(version)
    if limit:
        tasks = tasks[:limit]

    # resume support: skip (genome, version, task) already in the JSONL
    done = set()
    if os.path.exists(OUT_JSONL):
        with open(OUT_JSONL) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    if r["genome"] == genome_key and r["version"] == version:
                        done.add(r["task_id"])
                except Exception:
                    pass

    rng = random.Random(0)
    print(f"[{genome_key} x {version}] pool={len(tasks)} "
          f"already_done={len(done)} device={device}", flush=True)
    t0 = time.time()
    n = 0
    with open(OUT_JSONL, "a") as out:
        for i, t in enumerate(tasks):
            tid = str(getattr(t, "id", i))
            if tid in done:
                continue
            ep = store.make_episode(t, cfg.max_demos, rng)
            phen = T.build_phenotype(cfg).to(device)
            substrate = T._substrate_for(ep, pc, cfg)
            with torch.no_grad():
                W = T.encode(cppn, pc, substrate).to(device)
            T.load_param_vector(phen, pc, W)
            curve = adapt_curve(phen, ep, device, 300, reads=READS)
            rec = {
                "genome": genome_key, "version": version, "task_id": tid,
                **{f"a{r}": round(curve[r], 4) for r in READS},
            }
            out.write(json.dumps(rec) + "\n")
            out.flush()
            n += 1
            if n % 10 == 0:
                el = time.time() - t0
                print(f"[{genome_key} x {version}] {n}/{len(tasks)-len(done)} "
                      f"done, {el:.0f}s elapsed", flush=True)
    print(f"[{genome_key} x {version}] COMPLETE {n} tasks "
          f"in {time.time()-t0:.0f}s", flush=True)


def report():
    from collections import defaultdict
    agg = defaultdict(lambda: defaultdict(list))
    with open(OUT_JSONL) as f:
        for line in f:
            r = json.loads(line)
            agg[(r["genome"], r["version"])][f"a{100}"].append(r["a100"])
            agg[(r["genome"], r["version"])][f"a{300}"].append(r["a300"])
    print(f"{'genome':12s} | {'version':11s} |    n |  mean@100 |  mean@300 | solved@300")
    print("-" * 70)
    for (gk, ver), d in sorted(agg.items()):
        a100, a300 = d["a100"], d["a300"]
        sol = sum(1 for x in a300 if x >= SOLVE_THR)
        print(f"{gk:12s} | {ver:11s} | {len(a100):3d} | "
              f"{np.mean(a100):9.4f} | {np.mean(a300):9.4f} | {sol}/{len(a300)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="kaggle2025")
    ap.add_argument("--genome", default="mcts-h96", choices=list(GENOMES))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if args.report:
        report()
    else:
        score_genome(args.genome, args.version, args.limit)