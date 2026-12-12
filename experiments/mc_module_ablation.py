"""Monte-Carlo module-importance probes for the ES-encoded heads-schema
phenotype, on real ARC tasks, no training.

WHY. The ES strategy (--es-encode) prunes module regions the CPPN cannot
vary and lets NEAT select on the SUBDIVIDED phenotype's accuracy. Before
spending the queued 100-generation run on that hypothesis we should
measure, offline:

  A. WHERE the ES plan prunes. Under the established protocol (seeded
     draws from the 1000-task pool at grid 30, dynamic substrate), encode
     under an ES plan and report each module family's prune verdict — is
     the detail/bias split concentrated in a few families (load-bearing
     modules) or uniform noise?

  B. DOES per-module resolution PAY? For each family: independent task
     draws (shared across arms), N-step in-context adaptation, then score
     with ONE family's weight region replaced by per-region constants
     ("collapse this family" = what ES pruning does, without the CPPN).
     Mean accuracy drop = the family's task-level contribution.

  C. UNIFORM-CONSTANT control. Collapse EVERY region: the extreme coarse
     encoding. If B's deltas are all ~0 and C ties B, per-module resolution
     is worth nothing (ES pruning is free); if C collapses and B doesn't,
     resolution pays and the ES search direction is right.

GRANULARITY FIDELITY. A heads-schema q/k/v matrix spans all heads (channel
is assigned PER COORDINATE: row r of blocks.i.q_proj belongs to head
r // head_dim), so "family" is the (proj, head) pair decoded from each
parameter's OWN channel, and collapse replaces each (channel, tensor)
region group with its region mean — exactly the granularity ES prunes at.
The genome is a RANDOM probe (no champion heads genome exists yet; the ES
run is queued): family-level deltas of a random genome still measure where
the architecture's per-module structure carries task information.

Usage: .venv/bin/python experiments/mc_module_ablation.py [--n-tasks 12]
                                      [--n-probes 8] [--steps 50]
"""
from __future__ import annotations

import argparse
import collections
import os
import random
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import train_cppn_arc as T                          # noqa: E402
from experiments.es_hyperneat_lib import es_encode  # noqa: E402


def champion_cfg() -> T.Config:
    """The queued-ES-run recipe: heads schema, d48/h4/L2, grid 30."""
    return T.Config(phenotype="pure_attn", attn_residual_mix=True,
                    grid_size=30, attn_dim=48, attn_heads=4, attn_layers=2,
                    channels=8, cppn_num_outputs=0)


def build_head_cppn(cfg: T.Config, pc: T.ParamCoords, seed: int):
    """Random-genome CPPN in the established construction (population-built:
    the innovation tracker only exists on one)."""
    import neat
    torch.manual_seed(seed)
    n_out = max(pc.channels) + 1
    cfg.cppn_num_outputs = n_out
    neat_cfg = T.build_neat_config(cfg)
    pop = neat.Population(neat_cfg)
    genome = list(pop.population.values())[0]
    cppn = T.create_torch_cppn(
        genome=genome, config=neat_cfg,
        leaf_names=[f"c{i}" for i in range(pc.dim)],
        node_names=[f"out{i}" for i in range(n_out)],
        output_mode="tensor")
    return cppn, neat_cfg


def family_of_row(pc: T.ParamCoords, row: int) -> str:
    """ES module family owning flat-vector row `row`: the (channel, tensor)
    region. Channel decode (heads schema): 0..3H-1 = proj*H + head with
    proj in {q,k,v} (q=0); 3H = res_attn; 3H+1 = res_ffn; 3H+2 = 'rest'
    (sub-role from substrate axis 4). Per-ROW, never per-tensor: one q_proj
    matrix spans 4 heads' channels."""
    ch = pc.channels[row]
    H = 4
    n_role = 3 * H
    if ch < n_role:
        return f"{'qkv'[ch // H]}_head{ch % H}"
    if ch == n_role:
        return "res_attn"
    if ch == n_role + 1:
        return "res_ffn"
    # 'rest' channel: sub-role code on substrate axis 4 (encoder:
    # 0.1 + 0.8*sub/6 over embed/out_proj/ff1/ff2/norm/head/seq+bias).
    off = _row_to_tensor_offset(pc, row)
    sub = float(pc.coords[off, 4])
    return f"rest@{sub:.2f}"


def _row_to_tensor_offset(pc: T.ParamCoords, row: int) -> int:
    for off, shape in zip(pc.offsets, pc.shapes):
        numel = int(np.prod(shape))
        if off <= row < off + numel:
            return off
    raise IndexError(row)


def family_rows(pc: T.ParamCoords) -> Dict[str, List[int]]:
    """family -> flat-vector rows (per-coordinate channel decode)."""
    fams: Dict[str, List[int]] = collections.defaultdict(list)
    for row in range(pc.flat_size):
        fams[family_of_row(pc, row)].append(row)
    return dict(fams)


def collapse_families(vec: torch.Tensor, pc: T.ParamCoords,
                      rows_by_fam: Dict[str, List[int]],
                      targets) -> torch.Tensor:
    """Replace each target family's rows with their ES-REGION mean.

    Region granularity = (channel, tensor) exactly as es_encode groups
    them — one constant per pruned leaf. A q_head0 family's rows inside one
    q_proj matrix form ONE contiguous band (heads are row-blocks), so the
    per-tensor mean IS the region mean; per-tensor, never per-family."""
    out = vec.clone()
    for fam in targets:
        by_tensor: Dict[int, List[int]] = collections.defaultdict(list)
        for row in rows_by_fam[fam]:
            by_tensor[_row_to_tensor_offset(pc, row)].append(row)
        for _off, rows in by_tensor.items():
            t = torch.tensor(rows)
            out[t] = out[t].mean()
    return out


def make_scorer(device: torch.device, cfg: T.Config):
    phen = T.build_phenotype(cfg)

    def score(eps, vecs, steps: int):
        accs = []
        for ep, W in zip(eps, vecs):
            T.load_param_vector(phen, S_PC, W)
            torch.manual_seed(123)
            T.sgd_adapt(phen, ep, steps, cfg.sgd_lr, device,
                        optimizer=cfg.in_context_optimizer,
                        adam_lr=cfg.adam_lr)
            accs.append(T.episode_accuracy(phen, ep, device))
        return float(np.mean(accs)), accs

    return score


S_PC: T.ParamCoords = None  # type: ignore[assignment]


def main() -> None:
    global pc_global, S_PC
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-tasks", type=int, default=12,
                    help="eval tasks shared by all arms (fitness draws)")
    ap.add_argument("--n-probes", type=int, default=8,
                    help="independent random draws for the Monte-Carlo "
                         "mean/std of each ablation delta")
    ap.add_argument("--steps", type=int, default=50,
                    help="in-context Adam budget (the selection budget)")
    ap.add_argument("--cppn-seed", type=int, default=7,
                    help="random genome seed (probe, not champion)")
    args = ap.parse_args()

    cfg = champion_cfg()
    device = T.DEVICE
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)

    template = T.build_phenotype(cfg)
    pc = T.build_param_coords(template, cfg.substrate_dim,
                              torch.device("cpu"), schema="heads")
    pc_global = pc
    S_PC = pc
    score = make_scorer(device, cfg)
    cppn, neat_cfg = build_head_cppn(cfg, pc, args.cppn_seed)
    rows_by_fam = family_rows(pc)
    print(f"substrate dim={pc.dim}  params={pc.flat_size}  "
          f"families={len(rows_by_fam)}: {sorted(rows_by_fam)}")

    # ---- task sample (established draw: seeded, grid-30 eligible pool) ----
    store = T.ARCStore.load(cfg.grid_size, seed=cfg.seed)
    rng = random.Random(cfg.seed)
    eval_eps = [store.make_episode(store.eligible[i], cfg.max_demos, rng)
                for i in rng.sample(range(len(store.eligible)), args.n_tasks)]
    print(f"tasks: {[e.task_id for e in eval_eps]}")

    # ---- shared substrate + dense weights (one adaptation per task) -------
    subs = [T._substrate_for(ep, pc, cfg) for ep in eval_eps]
    with torch.no_grad():
        W_dense = [T.encode(cppn, pc, s).to(device) for s in subs]

    # ---- probe A: ES-plan prune verdicts per family -----------------------
    t0 = time.time()
    with torch.no_grad():
        es_vecs = [es_encode(cppn, pc, s, var_eps=1e-4, prune_tol=2e-3)[0]
                   for s in subs[:4]]
    print(f"\nA. ES plans on 4 task substrates ({time.time()-t0:.1f}s).")
    print("   family prune verdicts (pruned/detail, per substrate):")
    prune_tol = T.Config().es_prune_tol
    for fam in sorted(rows_by_fam):
        verdicts = []
        for ev in es_vecs:
            # per (family, tensor) verdict: pruned == constant within the
            # tensor's rows for that family
            by_tensor: Dict[int, List[int]] = collections.defaultdict(list)
            for row in rows_by_fam[fam]:
                by_tensor[_row_to_tensor_offset(pc, row)].append(row)
            for _off, rows in by_tensor.items():
                t = torch.tensor(rows)
                seg = ev[t]
                dev = float((seg - seg.mean()).abs().max())
                tol = prune_tol * float(pc.scale[t[0]])
                verdicts.append(dev <= tol)
        print(f"    {fam:<14} pruned {sum(verdicts):>2}/{len(verdicts)}")

    # ---- probe C: uniform-constant control --------------------------------
    m_base, _ = score(eval_eps, W_dense, args.steps)
    W_all = [collapse_families(w, pc, rows_by_fam, list(rows_by_fam))
             for w in W_dense]
    m_coll, _ = score(eval_eps, W_all, args.steps)
    print(f"\nC. collapse-EVERY-module control: dense {m_base:.4f} -> "
          f"all-constant {m_coll:.4f} (delta {m_base - m_coll:+.4f})")

    # ---- probe B: Monte-Carlo per-family ablation -------------------------
    print(f"\nB. Monte-Carlo module ablation ({args.n_probes} independent "
          f"{args.n_tasks}-task draws x {args.steps} Adam steps):")
    rng2 = random.Random(999)
    probe_draws = []
    for _ in range(args.n_probes):
        idx = rng2.sample(range(len(store.eligible)), args.n_tasks)
        eps = [store.make_episode(store.eligible[i], cfg.max_demos, rng2)
               for i in idx]
        sub_p = [T._substrate_for(ep, pc, cfg) for ep in eps]
        with torch.no_grad():
            Wp = [T.encode(cppn, pc, s).to(device) for s in sub_p]
        m0, _ = score(eps, Wp, args.steps)
        probe_draws.append((eps, Wp, m0))

    fam_deltas: Dict[str, np.ndarray] = {}
    for fam in sorted(rows_by_fam):
        deltas = []
        for eps, Wp, m0 in probe_draws:
            Wc = [collapse_families(w, pc, rows_by_fam, [fam]) for w in Wp]
            m1, _ = score(eps, Wc, args.steps)
            deltas.append(m0 - m1)
        d = np.array(deltas)
        fam_deltas[fam] = d
        print(f"    {fam:<14} acc drop when collapsed {d.mean():+.4f} "
              f"(std {d.std():.4f}, max {d.max():+.4f})")

    top = sorted(fam_deltas.items(), key=lambda kv: -abs(kv[1].mean()))[:5]
    print("\nTop-5 families by |acc drop| when collapsed:")
    for k, v in top:
        print(f"    {k:<14} {v.mean():+.4f}")
    means = np.array([float(v.mean()) for v in fam_deltas.values()])
    print(f"\nper-family drop spread: mean {means.mean():+.4f} "
          f"std {means.std():.4f} — "
          f"{'families differ; resolution likely pays' if means.std() > 0.01 else 'families interchangeable at this budget'}")


if __name__ == "__main__":
    main()
