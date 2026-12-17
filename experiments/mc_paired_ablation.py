"""Paired (common-random-numbers) rerun of Probe B from mc_module_ablation.py.

WHY. Probe B (8 independent draws x 50 steps) could not rank families:
per-family mean drops (+0.003..+0.022) sat under per-draw std (~0.05)
because each family's kept-vs-collapsed comparison used DIFFERENT task
draws for the noise estimate. Here every family's collapse is scored on
the SAME draws as its kept baseline (and the same episode seeds inside
the scorer), so the per-draw difference cancels task/episode variance.
What remains is the paired delta's own noise: if paired std is still
large the effect is genuinely tiny; if small, the ranking is real.

Also adds a dense-vs-ES arm (same draws) to test the quick-run's
es_encode over-pruning suspicion.

Reuses mc_module_ablation's construction (champion_cfg, build_head_cppn,
family_rows, collapse_families, make_scorer).

Usage: .venv/bin/python experiments/mc_paired_ablation.py
       [--n-tasks 12] [--n-probes 8] [--steps 50] [--cppn-seed 7]
       [--device cuda|cpu]
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import time
from typing import Dict, List

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import train_cppn_arc as T                          # noqa: E402
from experiments.es_hyperneat_lib import es_encode  # noqa: E402
from experiments.mc_module_ablation import (        # noqa: E402
    build_head_cppn, champion_cfg, collapse_families, family_rows,
    make_scorer, _row_to_tensor_offset,
)


def paired_stats(d: np.ndarray) -> str:
    """mean, std, paired t (mean / (std/sqrt(n))), win-rate vs 0."""
    n = len(d)
    m = float(d.mean())
    s = float(d.std(ddof=1)) if n > 1 else float("nan")
    if n > 1 and s > 0:
        t = m / (s / np.sqrt(n))
    else:
        t = float("inf") if m != 0 else 0.0
    wins = int((d > 0).sum())
    return (f"mean {m:+.4f}  std {s:.4f}  t {t:+.2f}  "
            f"wins {wins}/{n}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-tasks", type=int, default=12)
    ap.add_argument("--n-probes", type=int, default=8)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--cppn-seed", type=int, default=7)
    ap.add_argument("--device", default="cuda",
                    help="cuda (default; GB10 shared with vLLM) or cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    cfg = champion_cfg()
    # champion_cfg() inherits Config defaults (in_context_optimizer="sgd",
    # sgd_lr 5e-2); the established protocol is Adam lr 0.01 / eval 100 —
    # pin it explicitly (commit 2f04405 lesson: defaults diverge the loop).
    cfg.in_context_optimizer = "adam"
    cfg.adam_lr = 1e-2
    cfg.sgd_lr = 0.10   # established inner sgd-lr (launch_*.sh protocol)
    cfg.resolve_device = lambda: device  # build_phenotype honours this
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)

    template = T.build_phenotype(cfg)
    pc = T.build_param_coords(template, cfg.substrate_dim,
                              torch.device("cpu"), schema="heads")
    import experiments.mc_module_ablation as M
    M.pc_global = pc
    M.S_PC = pc

    def score_dev(eps, vecs, steps):
        # episodes are built CPU-side; move to the scorer device so the
        # in-context Adam loop doesn't hit a cpu/cuda target mismatch
        eps = [e.to(device) if hasattr(e, "to") else e for e in eps]
        return score(eps, vecs, steps)

    score = make_scorer(device, cfg)
    cppn, _ = build_head_cppn(cfg, pc, args.cppn_seed)
    rows_by_fam = family_rows(pc)
    fams = sorted(rows_by_fam)
    print(f"paired ablation: substrate dim={pc.dim} params={pc.flat_size} "
          f"families={len(fams)}  draws={args.n_probes} x tasks="
          f"{args.n_tasks} x steps={args.steps}  device={device}")

    store = T.ARCStore.load(cfg.grid_size, seed=cfg.seed)

    # ---- paired draws: SAME tasks/episodes/seeds for kept + every collapse
    rng2 = random.Random(999)   # identical draw construction to Probe B
    probe_draws = []
    for di in range(args.n_probes):
        idx = rng2.sample(range(len(store.eligible)), args.n_tasks)
        eps = [store.make_episode(store.eligible[i], cfg.max_demos, rng2)
               for i in idx]
        sub_p = [T._substrate_for(ep, pc, cfg) for ep in eps]
        with torch.no_grad():
            Wp = [T.encode(cppn, pc, s).to(device) for s in sub_p]
        W_es = [es_encode(cppn, pc, s, var_eps=1e-4,
                          prune_tol=cfg.es_prune_tol)[0] for s in sub_p]
        m0, _ = score_dev(eps, Wp, args.steps)
        m_es, _ = score_dev(eps, W_es, args.steps)
        probe_draws.append((eps, Wp, W_es, m0, m_es))
        print(f"  draw {di+1}/{args.n_probes}: dense {m0:.4f}  "
              f"es {m_es:.4f}")

    # ---- paired per-family deltas
    t0 = time.time()
    fam_deltas: Dict[str, np.ndarray] = {}
    for fam in fams:
        deltas = []
        for eps, Wp, _We, m0, _me in probe_draws:
            Wc = [collapse_families(w, pc, rows_by_fam, [fam]) for w in Wp]
            m1, _ = score_dev(eps, Wc, args.steps)
            deltas.append(m0 - m1)
        d = np.array(deltas)
        fam_deltas[fam] = d
        print(f"    {fam:<14} {paired_stats(d)}")
    print(f"  (family scoring: {time.time()-t0:.0f}s)")

    # ---- dense-vs-ES paired arm (over-pruning check)
    es_d = np.array([m_es - m0 for _e, _w, _we, m0, m_es in probe_draws])
    print(f"\nD. dense vs ES-encoded (same draws): {paired_stats(es_d)}")

    # ---- ranking + verdict
    top = sorted(fam_deltas.items(), key=lambda kv: -abs(float(kv[1].mean())))
    print("\nTop-5 families by |paired mean drop|:")
    for k, v in top[:5]:
        print(f"    {k:<14} {paired_stats(v)}")

    stds = np.array([float(v.std(ddof=1)) for v in fam_deltas.values()])
    means = np.array([float(v.mean()) for v in fam_deltas.values()])
    n = len(probe_draws)
    if n > 1:
        resolvable = int((np.abs(means) > 2 * stds / np.sqrt(n)).sum())
    else:
        resolvable = -1  # n=1: no SE estimate possible
    print(f"\npaired-delta std: mean {np.nanmean(stds):.4f}  "
          f"max {np.nanmax(stds):.4f}   (Probe B unpaired std was ~0.05)")
    if resolvable < 0:
        print(f"n=1 draw: no SE estimate — rerun with --n-probes >= 4 "
              f"for a resolvable verdict.")
    elif n < 8:
        print(f"families with |mean| > 2*SE (t>2, n={n}): "
              f"{resolvable}/{len(fams)}")
        print(f"n={n} < 8: t-critical at 5% is ~{2*(n-1):.0f}+ — treat any "
              f"verdict as preliminary; rerun with --n-probes 8.")
    else:
        print(f"families with |mean| > 2*SE (t>2, n={n}): "
              f"{resolvable}/{len(fams)}")
        if resolvable == 0:
            print("VERDICT: no family resolves even paired — per-family "
                  "deltas are at/below the paired noise floor; keep coarse "
                  "encoding, drop the per-family-resolution hypothesis.")
        else:
            print("VERDICT: paired design resolves at least some families — "
                  "rank above is usable; feed as resolution prior into ES "
                  "fitness (prune confirmed-dead, concentrate on top).")


if __name__ == "__main__":
    main()
