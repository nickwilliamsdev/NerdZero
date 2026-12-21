"""Benchmark: one genome's 12 eval episodes (100 Adam steps each) run
sequentially vs N CPU threads with per-thread CUDA streams.

Grid-30, gated d48 recipe (same as the in-flight runs). The genome's CPPN
encode is done per-episode inside each worker (CPU, thread-safe: each thread
builds its own TorchCPPN from the same genome object). Results must be
bit-identical across worker counts (deterministic per episode); we verify
that and report the wall-time speedup.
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


def worker(globals, task_idx):
    """One episode's eval: encode -> load -> 100-step Adam adapt -> accuracy.
    Runs on a per-thread CUDA stream so threads don't serialize on the
    default stream."""
    pc, cfg, store, genome, eps, device = globals
    if not hasattr(_local, "stream"):
        _local.stream = torch.cuda.Stream()
    cppn = T.create_torch_cppn(genome=genome, config=pc["neat_cfg"],
                               leaf_names=[f"c{i}" for i in range(pc["dim"])],
                               node_names=["w"])
    accs = []
    for ep in eps:
        phen = T.build_phenotype(cfg)
        substrate = T._substrate_for(ep, pc["pc"], cfg)
        with torch.no_grad():
            W = T.encode(cppn, pc["pc"], substrate).to(device)
        T.load_param_vector(phen, pc["pc"], W)
        with torch.cuda.stream(_local.stream):
            T.sgd_adapt(phen, ep, STEPS, 0.1, device,
                        optimizer="adam", adam_lr=0.01)
            acc = T.episode_accuracy(phen, ep, device)
        accs.append(float(acc))
        del phen
    return task_idx, accs


def run_seq(g, eps, stream, pc, cfg):
    cppn = T.create_torch_cppn(genome=g, config=pc["neat_cfg"],
                               leaf_names=[f"c{i}" for i in range(pc["dim"])],
                               node_names=["w"])
    out = []
    for ep in eps:
        phen = T.build_phenotype(cfg)
        substrate = T._substrate_for(ep, pc["pc"], cfg)
        with torch.no_grad():
            W = T.encode(cppn, pc["pc"], substrate).to(stream)
        T.load_param_vector(phen, pc["pc"], W)
        T.sgd_adapt(phen, ep, STEPS, 0.1, stream,
                    optimizer="adam", adam_lr=0.01)
        out.append(float(T.episode_accuracy(phen, ep, stream)))
        del phen
    return out


def run_threads(g, eps, stream, pc, cfg, n_threads):
    from concurrent.futures import ThreadPoolExecutor
    gl = (pc, cfg, None, g, eps, stream)
    results = {}
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=n_threads) as ex:
        futs = [ex.submit(worker, gl, i) for i in range(len(eps))]
        for f in futs:
            i, accs = f.result()
            results[i] = accs
    torch.cuda.synchronize()
    return [results[i][0] for i in range(len(eps))]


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
    pc = {"pc": pc, "dim": pc.dim,
          "neat_cfg": T.build_neat_config(cfg)}
    device = cfg.resolve_device()
    g = pickle.load(open(GENOME, "rb"))

    t0 = time.time()
    a_seq = run_seq(g, eps, device, pc, cfg)
    torch.cuda.synchronize()
    dt_seq = time.time() - t0
    print(f"sequential : {dt_seq:.1f}s  mean={np.mean(a_seq):.4f}")

    for n in (2, 4, 8):
        t0 = time.time()
        a_th = run_threads(g, eps, device, pc, cfg, n)
        torch.cuda.synchronize()
        dt = time.time() - t0
        same = all(abs(x - y) < 1e-6 for x, y in zip(a_seq, a_th))
        print(f"{n} threads  : {dt:.1f}s  mean={np.mean(a_th):.4f}  "
              f"speedup {dt_seq/dt:.2f}x  identical={same}")


if __name__ == "__main__":
    main()
