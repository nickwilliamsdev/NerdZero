"""Out-of-sample all-120 verdict for the esfit pop-100 winner (run 2026-12-16).

Genomes (results/run_grid30_adam50_esfit_trim_pop100w10_g25_s0.log):
  esfit-bestseen : gen-16 champion.  Run-best in-sample fitness 0.8558.
                   NOTE: the .ckpt's stored fitness field (0.7089) is a stale
                   re-evaluation label -- best_seen holds a live genome
                   reference and the elite was re-scored in later generations
                   before the unconditional per-gen dump.  Weights/topology
                   are the champion's (verified by refit, 2026-12-16).
  esfit-final    : gen-25 winner (in-sample 0.7255, internally consistent).

Encode arms per genome:
  es  : ES-HyperNEAT encode -- the faithful architecture this CPPN was
        meta-trained for (same call as evaluate_genome's eval stage:
        max_depth=4, var_eps=1e-4, prune_tol=2e-3).
  raw : plain CPPN encode -- secondary read (the inner meta-loop used raw
        encode for its 6 delta-loss iterations, so this is not meaningless).

Protocol per task: encode -> load_param_vector -> Adam(lr=0.01) adaptation,
accuracy read at 100 and 300 steps.  This matches the recorded all-120 bars
(grid-15-transfer: 0.9631 @100 / 0.9992 @300 / 119 solved; random baseline:
0.7731 @100 / 0.9183 @300 / 42 solved), so results are directly comparable.

Usage (4 processes, one per genome x arm; they append to one JSONL):
    python experiments/eval_esfit_pop100_all120.py --genome esfit-bestseen --arm es
    python experiments/eval_esfit_pop100_all120.py --genome esfit-bestseen --arm raw
    python experiments/eval_esfit_pop100_all120.py --genome esfit-final --arm es
    python experiments/eval_esfit_pop100_all120.py --genome esfit-final --arm raw
    python experiments/eval_esfit_pop100_all120.py --report

The scorer resumes: tasks already present in the JSONL for a (genome, arm)
label are skipped, so an interrupted run can be relaunched as-is.
"""
import argparse
import json
import os
import pickle
import random
import sys

import numpy as np
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
# eval_all120_grid30.py / diag_adam_budget_grid30.py use flat sibling imports
# (they were written to run from inside experiments/).
sys.path.insert(0, os.path.join(_ROOT, "experiments"))
os.chdir(_ROOT)

import train_cppn_arc as T
from experiments.diag_adam_budget_grid30 import adapt_curve
from experiments.eval_all120_grid30 import load_all_official

GRID = 30
READS = [100, 300]
SOLVE_THR = 0.99
OUT_JSONL = "results/eval_esfit_pop100_all120.jsonl"

GENOME_SPECS = {
    "esfit-bestseen": ("genomes/cppn_arc_grid30_adam50_esfit_trim_pop100w10_g25_s0.pkl.ckpt", 96),
    "esfit-final":    ("genomes/cppn_arc_grid30_adam50_esfit_trim_pop100w10_g25_s0.pkl", 96),
}
ARMS = ["es", "raw"]


def _task_ids():
    return [str(getattr(t, "id", "")) for t in load_all_official()]


def _config():
    """Mirror launch_grid30_esfit_trim_pop100w10_g25_s0.sh exactly."""
    return T.Config(
        grid_size=GRID, channels=8,
        phenotype="pure_attn", attn_dim=48, attn_heads=4, attn_layers=2,
        attn_residual_mix=True,             # -> heads schema
        cppn_num_outputs=3 * 4 + 3,         # 15: q/k/v per head + 2 res + rest
        es_encode=True, es_prune_tol=2e-3, es_max_depth=4, es_var_eps=1e-4,
        fitness="trimmed", n_eval=8, eval_sgd_steps=50,
        sgd_lr=0.10, in_context_optimizer="adam", adam_lr=0.01,
        cppn_iters=6, sgd_steps=8, cppn_num_hidden=96, cppn_lr=2.5e-3,
        pop_size=100, generations=25, seed=0, device="cuda",
    )


def _done_labels():
    done = set()
    if os.path.exists(OUT_JSONL):
        for line in open(OUT_JSONL):
            r = json.loads(line)
            done.add((r["genome"], r["task"]))
    return done


def score_one(genome_label, arm):
    cfg = _config()
    store = T.ARCStore.load(GRID, seed=cfg.seed)
    tasks = load_all_official()
    path, hidden = GENOME_SPECS[genome_label]
    assert hidden == cfg.cppn_num_hidden, "cppn hidden mismatch"

    cfg.device = "cpu"
    template = T.build_phenotype(cfg)
    cfg.device = "cuda"
    pc = T.build_param_coords(template, cfg.substrate_dim, torch.device("cpu"),
                              schema="heads")
    neat_cfg = T.build_neat_config(cfg)
    device = torch.device("cuda")

    g = pickle.load(open(path, "rb"))
    # Mirror evaluate_genome's CPPN construction for the heads schema:
    # one output node per role (r0..r14), tensor output mode.
    n_out = cfg.cppn_num_outputs
    node_names = [f"r{j}" for j in range(n_out)] if n_out > 1 else ["k", "q", "v", "rest"][:n_out]
    cppn = T.create_torch_cppn(
        genome=g, config=neat_cfg,
        leaf_names=[f"c{i}" for i in range(pc.dim)],
        node_names=node_names,
        output_mode="tensor" if n_out > 1 else "auto",
    )

    from experiments.es_hyperneat_lib import es_encode as es_fn
    done = _done_labels()
    label = f"{genome_label}-{arm}"
    print(f"[{label}] {len(tasks)} official tasks at grid {GRID}; "
          f"{len([1 for (gl, _t) in done if gl == label])} already done",
          flush=True)

    per = {r: [] for r in READS}
    rng = random.Random(0)
    out = open(OUT_JSONL, "a")
    for ti, t in enumerate(tasks):
        tid = str(getattr(t, "id", ""))
        if (label, tid) in done:
            continue
        ep = store.make_episode(t, cfg.max_demos, rng)
        substrate = T._substrate_for(ep, pc, cfg)
        phen = T.build_phenotype(cfg).to(device)
        st = None
        with torch.no_grad():
            if arm == "es":
                W_init, st = es_fn(cppn, pc, substrate,
                                   max_depth=cfg.es_max_depth,
                                   var_eps=cfg.es_var_eps,
                                   prune_tol=cfg.es_prune_tol)
                W_init = W_init.to(device)
            else:
                W_init = T.encode(cppn, pc, substrate).to(device)
        T.load_param_vector(phen, pc, W_init)
        curve = adapt_curve(phen, ep, device, max(READS),
                            adam_lr=cfg.adam_lr, reads=READS)
        out.write(json.dumps({"genome": label, "task": tid,
                              "bias_frac": (st["bias_frac"] if st is not None else None),
                              "acc": {r: curve[r] for r in READS}}) + "\n")
        out.flush()
        for r in READS:
            per[r].append(curve[r])
        if ti % 10 == 0:
            print(f"  [{label}] task {ti}/{len(tasks)} "
                  f"(mean@300 so far {np.mean(per[300]):.3f})", flush=True)
    out.close()
    a100, a300 = np.array(per[100]), np.array(per[300])
    print(f"\n[{label}] mean@100={a100.mean():.4f}  mean@300={a300.mean():.4f}"
          f"  solved@300={int((a300 >= SOLVE_THR).sum())}/{len(tasks)}")


def report():
    if not os.path.exists(OUT_JSONL):
        print("no results yet:", OUT_JSONL)
        return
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
    print(f"\n{'label':22s} | {'n':>3} | {'mean@100':>9} | {'mean@300':>9} | {'solved@300':>10}")
    print("-" * 62)
    for k in sorted(results):
        v = results[k]
        a100, a300 = np.array(v[100]), np.array(v[300])
        print(f"{k:22s} | {len(a100):3d} | {a100.mean():>9.4f} | {a300.mean():>9.4f} | "
              f"{int((a300 >= SOLVE_THR).sum()):>4d}/{len(ids)}")
    print("\nbars  grid-15-transfer: 0.9631 @100 / 0.9992 @300 / 119/120 solved")
    print("      random baseline:   0.7731 @100 / 0.9183 @300 /  42/120 solved")


def main():
    ap = argparse.ArgumentParser(description="all-120 verdict for the esfit pop-100 winner")
    ap.add_argument("--genome", choices=list(GENOME_SPECS))
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if args.report:
        return report()
    if not args.genome or not args.arm:
        ap.error("give --genome NAME --arm {es,raw} (scoring) or --report")
    score_one(args.genome, args.arm)


if __name__ == "__main__":
    main()