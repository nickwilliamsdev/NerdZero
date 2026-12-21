"""Bench v2: per-episode progress (so a stall is visible), 12 eval episodes,
100 Adam steps each, sequential vs N threads with per-thread streams.
Each thread does all 12 episodes in its own loop (like the real eval loop
would, one phenotype per episode).
"""
import time
import random
import threading

import numpy as np
import torch

# --- path bootstrap: this script lives in experiments/ but imports the
# --- repo-root pipeline and references root-relative data folders.
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)

import train_cppn_arc as T

GRID = 30
N_TASKS = 12
STEPS = 100
GENOME = "genomes/cppn_arc_adam100_pop16_e12_s0.pkl"

_local = threading.local()


def eval_episode(phen_factory, cppn, pc, cfg, ep, device, stream):
    phen = phen_factory()
    substrate = T._substrate_for(ep, pc, cfg)
    with torch.no_grad():
        W = T.encode(cppn, pc, substrate).to(device)
    T.load_param_vector(phen, pc, W)
    with torch.cuda.stream(stream):
        T.sgd_adapt(phen, ep, STEPS, 0.1, device,
                    optimizer="adam", adam_lr=0.01)
        acc = T.episode_accuracy(phen, ep, device)
    del phen
    return float(acc)


def worker(args, shard, my_tag):
    pc, cfg, genome, device, t0 = args
    eps = shard
    if not hasattr(_local, "stream"):
        _local.stream = torch.cuda.Stream()
    cppn = T.create_torch_cppn(genome=genome, config=pc["neat_cfg"],
                               leaf_names=[f"c{i}" for i in range(pc["dim"])],
                               node_names=["w"])
    out = []
    for i, ep in enumerate(eps):
        a = eval_episode(lambda: T.build_phenotype(cfg), cppn, pc["pc"], cfg,
                         ep, device, _local.stream)
        out.append((ep.task_id, a))
        print(f"  [{my_tag}] ep {i+1}/{len(eps)} done "
              f"({time.time()-t0:.0f}s since thread start)", flush=True)
    return out


def run(args, eps, n_threads, my_tag):
    from concurrent.futures import ThreadPoolExecutor
    shards = [eps[j::n_threads] for j in range(n_threads)]
    t0 = time.time()
    seen = {}
    with ThreadPoolExecutor(max_workers=n_threads) as ex:
        futs = [ex.submit(worker, args, shards[j], f"{my_tag}-{j}")
                for j in range(n_threads)]
        for f in futs:
            for task_id, a in f.result():
                seen[task_id] = a
    torch.cuda.synchronize()
    dt = time.time() - t0
    return [seen[e.task_id] for e in eps], dt


def main():
    import pickle
    store = T.ARCStore.load(GRID, seed=0)
    rng = random.Random(42)
    idx = rng.sample(list(range(len(store.eligible))), N_TASKS)
    cfg = T.Config(phenotype='gated', channels=8, attn_dim=48, attn_heads=4,
                   attn_layers=2, grid_size=GRID, pop_size=16, n_eval=12,
                   seed=0, cppn_num_hidden=48, gated_branches=3,
                   eval_sgd_steps=STEPS, sgd_lr=0.1,
                   in_context_optimizer='adam', adam_lr=0.01)
    eps = [store.make_episode(store.eligible[i], cfg.max_demos, rng) for i in idx]
    pc = T.build_param_coords(T.build_phenotype(cfg), cfg.substrate_dim,
                              torch.device("cpu"), schema="layer")
    pc = {"pc": pc, "dim": pc.dim, "neat_cfg": T.build_neat_config(cfg)}
    device = cfg.resolve_device()
    g = pickle.load(open(GENOME, "rb"))

    # sequential reference
    cppn = T.create_torch_cppn(genome=g, config=pc["neat_cfg"],
                               leaf_names=[f"c{i}" for i in range(pc["dim"])],
                               node_names=["w"])
    t0 = time.time()
    a_seq = [eval_episode(lambda: T.build_phenotype(cfg), cppn, pc["pc"], cfg,
                          ep, device, torch.cuda.default_stream()) for ep in eps]
    torch.cuda.synchronize()
    dt_seq = time.time() - t0
    print(f"sequential : {dt_seq:.1f}s  mean={np.mean(a_seq):.4f}", flush=True)

    for n in (2, 4):
        args = (pc, cfg, g, device, time.time())
        try:
            a_th, dt = run(args, eps, n, f"n{n}")
        except Exception as e:
            print(f"{n} threads: EXCEPTION {type(e).__name__}: {e}", flush=True)
            continue
        same = all(abs(x - y) < 1e-6 for x, y in zip(sorted(a_seq), sorted(a_th)))
        print(f"{n} threads  : {dt:.1f}s  mean={np.mean(a_th):.4f}  "
              f"speedup {dt_seq/dt:.2f}x  identical={same}", flush=True)


if __name__ == "__main__":
    main()
