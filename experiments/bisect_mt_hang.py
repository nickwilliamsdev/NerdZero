"""Minimal bisect: which piece deadlocks under 2 threads?
A: 2 threads, each 20 Adam steps on a fresh phenotype, PER-THREAD CUDA STREAM.
B: 2 threads, each 20 Adam steps, DEFAULT stream (no stream context).
C: 2 threads, CPPN encode + load + 20 Adam steps, per-thread stream.
Each phase has a 240s wall timeout (thread.join with timeout); a phase that
does not finish is reported as HANG.
"""
import threading
import time
import random

import torch

# --- path bootstrap: this script lives in experiments/ but imports the
# --- repo-root pipeline and references root-relative data folders.
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)

import train_cppn_arc as T

GRID = 30
STEPS = 20
LOCAL = threading.local()


def build_world():
    store = T.ARCStore.load(GRID, seed=0)
    rng = random.Random(42)
    idx = rng.sample(list(range(len(store.eligible))), 2)
    cfg = T.Config(phenotype='gated', channels=8, attn_dim=48, attn_heads=4,
                   attn_layers=2, grid_size=GRID, pop_size=16, n_eval=12,
                   seed=0, cppn_num_hidden=48, gated_branches=3,
                   eval_sgd_steps=STEPS, sgd_lr=0.1,
                   in_context_optimizer='adam', adam_lr=0.01)
    eps = [store.make_episode(store.eligible[i], cfg.max_demos, rng) for i in idx]
    pc = T.build_param_coords(T.build_phenotype(cfg), cfg.substrate_dim,
                              torch.device("cpu"), schema="layer")
    neat_cfg = T.build_neat_config(cfg)
    import pickle
    g = pickle.load(open("genomes/cppn_arc_adam100_pop16_e12_s0.pkl", "rb"))
    return cfg, eps, pc, neat_cfg, g


def phase(name, use_stream, use_cppn, timeout=240):
    cfg, eps, pc, neat_cfg, g = build_world()
    device = cfg.resolve_device()

    def worker(i):
        ep = eps[i]
        if use_stream and not hasattr(LOCAL, f"s{i}"):
            setattr(LOCAL, f"s{i}", torch.cuda.Stream())
        phen = T.build_phenotype(cfg)
        if use_cppn:
            cppn = T.create_torch_cppn(genome=g, config=neat_cfg,
                                       leaf_names=[f"c{k}" for k in range(pc.dim)],
                                       node_names=["w"])
            substrate = T._substrate_for(ep, pc, cfg)
            with torch.no_grad():
                W = T.encode(cppn, pc, substrate).to(device)
            T.load_param_vector(phen, pc, W)
        ctx = torch.cuda.stream(getattr(LOCAL, f"s{i}")) if use_stream else \
            _nullctx()
        with ctx:
            T.sgd_adapt(phen, ep, STEPS, 0.1, device,
                        optimizer="adam", adam_lr=0.01)
            acc = T.episode_accuracy(phen, ep, device)
        return i, float(acc)

    class _nullctx:
        def __enter__(self):
            return None
        def __exit__(self, *a):
            return False

    # (the ctx above uses _nullctx when use_stream is False)
    results = {}

    def run(i):
        results[i] = worker(i)

    ts = [threading.Thread(target=run, args=(i,)) for i in (0, 1)]
    t0 = time.time()
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout)
        if t.is_alive():
            print(f"{name}: HANG after {time.time()-t0:.0f}s", flush=True)
            for tt in ts:
                if tt.is_alive():
                    tt.join(0)
            return False
    dt = time.time() - t0
    print(f"{name}: OK in {dt:.1f}s  accs={[round(r[1],3) for r in sorted(results.values())]}",
          flush=True)
    return True


def main():
    print("Phase A: 2 threads, per-thread stream, no CPPN encode", flush=True)
    phase("A-stream", use_stream=True, use_cppn=False)
    print("Phase B: 2 threads, default stream, no CPPN encode", flush=True)
    phase("B-nostream", use_stream=False, use_cppn=False)
    print("Phase C: 2 threads, per-thread stream, WITH CPPN encode", flush=True)
    phase("C-cppn", use_stream=True, use_cppn=True)
    print("bisect done", flush=True)


if __name__ == "__main__":
    main()
