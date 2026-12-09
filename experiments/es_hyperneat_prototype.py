"""Prototype driver: ES-HyperNEAT subdivision over the heads-schema hybrid
substrate.  Questions it answers (CPU, no GPU, no ARC):

  1. Can per-module-region response-variance subdivision distinguish modules
     the CPPN actually specialises (live projections) from regions it cannot
     vary (near-constant => bias-prunable => the module degenerates)?
  2. Does subdivision recover detail where the CPPN has structure (heads with
     distinct regions) — i.e. are deep splits chosen where they matter?
  3. Is a cheap evolution/CMA-ES outer loop over CPPN outputs feasible on
     this machinery (timing of one estimate pass)?

Usage:  python experiments/es_hyperneat_prototype.py [--gens 5] [--pop 8]
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import train_cppn_arc as T                     # noqa: E402
from experiments.es_hyperneat_lib import (      # noqa: E402
    es_subdivide, apply_plan)


def module_regions(pc) -> dict[int, list[tuple[str, torch.Tensor]]]:
    """Group substrate rows by CPPN channel -> list of (module-name, rows).
    A (channel, parameter-tensor) pair IS a module region: e.g. head-2 rows
    of blocks.1.q_proj.weight, or the whole of blocks.0.ff2[0].weight.
    """
    by_ch: dict[int, list[tuple[str, torch.Tensor]]] = {}
    for j, name in enumerate(pc.names):
        numel = 1
        for s in pc.shapes[j]:
            numel *= int(s)
        off = pc.offsets[j]
        base = {}
        for i in range(numel):
            ch = pc.channels[off + i]
            base.setdefault(ch, []).append(off + i)
        for ch, rows in base.items():
            by_ch.setdefault(ch, []).append(
                (name, torch.tensor(rows, dtype=torch.long)))
    return by_ch


def make_cppn_and_pc(cfg, seed):
    import neat
    torch.manual_seed(seed)
    phen = T.build_phenotype(cfg)
    pc = T.build_param_coords(phen, cfg.substrate_dim, torch.device("cpu"),
                              schema="heads")
    n_out = (max(pc.channels) + 1) if pc.channels else 1
    # output count lives in the neat config (output_keys), set it first
    cfg.cppn_num_outputs = n_out
    neat_cfg = T.build_neat_config(cfg)
    pop = neat.Population(neat_cfg)
    genome = list(pop.population.values())[0]
    cppn = T.create_torch_cppn(
        genome=genome, config=neat_cfg,
        leaf_names=[f"c{i}" for i in range(pc.dim)],
        node_names=[f"out{i}" for i in range(n_out)],
        output_mode="tensor" if n_out > 1 else "auto")
    return cppn, pc, phen


def cpu_device():
    return torch.device("cpu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", type=int, default=3)
    ap.add_argument("--pop", type=int, default=4)
    ap.add_argument("--max-depth", type=int, default=4)
    ap.add_argument("--var-eps", type=float, default=1e-4)
    ap.add_argument("--prune-tol", type=float, default=2e-3)
    args = ap.parse_args()

    cfg = T.Config(phenotype="pure_attn", attn_residual_mix=True,
                   grid_size=15, attn_dim=16, attn_heads=4, attn_layers=2,
                   cppn_num_outputs=0)  # auto -> heads channel count
    cppn, pc, phen = make_cppn_and_pc(cfg, seed=1)
    n_out = max(pc.channels) + 1
    print(f"channels={n_out}  params={pc.flat_size}  dim={pc.dim}")

    regions = module_regions(pc)
    # axis mask: allow splitting only the tensor-position axes (2..4);
    # role axis 0 and layer axis 1 are identity axes (never split).
    axis_mask = torch.zeros(pc.dim, dtype=torch.bool)
    axis_mask[2:] = True

    # --- pass A: full-resolution weights (baseline) ------------------------
    t0 = time.time()
    plans = {}
    for ch, mods in sorted(regions.items()):
        allrows = torch.cat([r for _, r in mods])
        plan, stats = es_subdivide(cppn, pc.coords, allrows, ch,
                                   max_depth=args.max_depth,
                                   var_eps=args.var_eps,
                                   axis_mask=axis_mask)
        plans[ch] = (plan, stats)
    t1 = time.time()
    print(f"ES estimate pass: {t1 - t0:.3f}s for {n_out} channels")

    # per-channel summary: bias-pruned fraction tells us which MODULE
    # regions the CPPN cannot vary => the "architecture" it instantiates
    bias_report = []
    for ch, (plan, stats) in plans.items():
        nm = "+".join(sorted({m.split('.weight')[0].split('.bias')[0]
                              for m, _ in regions[ch]}))
        bias_report.append((ch, nm, stats["bias_frac"], stats["leaves"],
                            stats["mean_leaf_size"]))
    print(f"{'ch':>3} {'module(s)':<40} {'bias_frac':>9} {'leaves':>6} "
          f"{'avg_leaf':>8}")
    for ch, nm, bf, lv, ml in bias_report:
        print(f"{ch:>3} {nm:<40} {bf:>9.2f} {lv:>6} {ml:>8.1f}")

    # --- pass B: consistency — bias leaves must match a dense query ------
    worst = 0.0
    for ch, (plan, _) in plans.items():
        allrows = torch.cat([r for _, r in regions[ch]])
        w_es = apply_plan(cppn, pc.coords, allrows, ch, plan)
        pts = pc.coords[allrows]
        with torch.no_grad():
            o = cppn(**{f"c{i}": pts[:, i] for i in range(pts.shape[1])})
            if isinstance(o, (list, tuple)):
                o = o[ch]
            elif o.dim() == 2 and o.shape[1] > ch:
                o = o[:, ch]
        for leaf, kind in plan:
            if kind == "bias":
                rows = torch.tensor(leaf.members, dtype=torch.long)
                err = float((w_es[rows] - o[rows]).abs().max())
                # bias leaves were exhaustively verified to lie within
                # prune_tol of their mean, so dense-vs-plan error per member
                # must be bounded by prune_tol (+ fp slack).
                worst = max(worst, err / (args.prune_tol + 1e-6))
    print(f"bias-vs-dense worst err / prune_tol: {worst:.3f}")
    assert worst < 1.01, "bias constant inconsistent with member deviation"

    # --- pass C: cheap outer-loop hook demo (evolutionary, fitness-free) --
    # Toy objective: reward CPPNs whose subdivision PRUNES more (compresses)
    # while keeping at least one live region per module family.  Real runs
    # swap this for delta/task loss; CMA-ES replaces `step_evolutionary`.
    print("\nouter-loop hook demo (toy compressibility objective):")
    for g in range(args.gens):
        scores = []
        for p in range(args.pop):
            cppn_i, pc_i, _ = make_cppn_and_pc(cfg, seed=100 * g + p)
            tot_bias = 0
            tot_leaf = 0
            for ch, mods in module_regions(pc_i).items():
                allrows = torch.cat([r for _, r in mods])
                _, st = es_subdivide(cppn_i, pc_i.coords, allrows, ch,
                                     max_depth=args.max_depth,
                                     var_eps=args.var_eps,
                                     axis_mask=axis_mask)
                tot_bias += st["bias_leaves"]
                tot_leaf += st["leaves"]
            scores.append((tot_bias / max(1, tot_leaf), 100 * g + p))
        scores.sort(reverse=True)
        print(f"  gen {g}: best bias-frac {scores[0][0]:.3f} "
              f"(seed {scores[0][1]}), worst {scores[-1][0]:.3f}")
    print("\nprototype OK")


if __name__ == "__main__":
    main()
