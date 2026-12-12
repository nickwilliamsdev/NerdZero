"""Monte-Carlo meta-controller over CPPN-ARC architecture knobs.

PROBLEM. Every architecture decision in this line (depth, dim, heads,
schema, residual mix, ES thresholds, fitness aggregation) is set by hand
from single-seed A/Bs, and the repo's own standing rule is that a single
seed is a calibration, not a conclusion. The knobs are cheap to evaluate
(one small-pop run scores a config on the selection sample) but expensive
relative to the total budget, and their interactions are unknown — depth
only pays at some dim, heads only matter once the substrate is deep
enough to separate them. That is a combinatorial bandit, not a
hyperparameter sweep.

METHOD. Successive-halving over the joint knob grid (the same estimator
family as Hyperband / SMBO-free bandits, and honest about what it costs):

  * arms = points in the knob grid (below)
  * each arm is scored on the SAME fixed selection sample (identical task
    draws for every arm, so ranks are comparable — the standing rule)
  * budget ladder: each round arms are given `--n-tasks` eval tasks and a
    short meta-training budget; the worst half is dropped; survivors get
    more tasks/budget next round
  * output: ranking + per-knob marginal means (which knob actually moves
    fitness, and in which direction), not just one winner

COST CONTROL. Every score here reuses the ESTABLISHED inner loop
(`train_cppn_arc.evaluate_genome`'s machinery): a random-genome CPPN is
meta-trained for `--cppn-iters` delta steps and scored on the shared
sample. No new training path, no GPU requirement beyond one phenotype.
This is a RANKING tool: it tells you which corner of the grid the
expensive single-seed A/Bs should spend hours on, and it produces the
per-knob marginals that turn "depth=2 vs 3" into a measured distribution.

WHY NOT A LEARNED CONTROLLER (yet). A meta-learned controller (the CPPN
itself, or a small policy net over substrate layouts) needs the architecture
signal to be worth learning FIRST — this script measures that: if the
per-knob spread across the grid is ~0, no controller can help and the
remaining variance is task-draw noise. If the spread is large but the
optimum is non-monotone (interactions), a controller over the knob vector
becomes worth building. The verdict line at the bottom prints exactly
that decision, so the next step is data-driven rather than guessed.

Usage:
  .venv/bin/python experiments/mc_meta_controller.py                 # full grid
  .venv/bin/python experiments/mc_meta_controller.py --quick         # 4 arms
  .venv/bin/python experiments/mc_meta_controller.py --rounds 4 --n-tasks 8
"""
from __future__ import annotations

import argparse
import itertools
import os
import random
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import train_cppn_arc as T                          # noqa: E402
from experiments.es_hyperneat_lib import es_encode  # noqa: E402


# --------------------------------------------------------------------------
# The knob grid.  Kept deliberately small: this is a RANKING pass, and the
# repo's rule is one knob-change-per-A/B.  Every arm is a full, runnable
# Config so a future promotion is a literal copy of the winner dict.
# --------------------------------------------------------------------------
@dataclass
class Arm:
    name: str
    attn_layers: int
    attn_dim: int
    attn_heads: int
    residual_mix: bool = True
    fitness: str = "trimmed"
    es_encode: bool = True
    es_max_depth: int = 4
    es_var_eps: float = 1e-4
    es_prune_tol: float = 2e-3
    cppn_iters: int = 6
    n_eval: int = 8
    eval_steps: int = 50
    extra: Dict = field(default_factory=dict)

    def config(self, base: T.Config) -> T.Config:
        import dataclasses
        c = dataclasses.replace(base)
        c.attn_layers = self.attn_layers
        c.attn_dim = self.attn_dim
        c.attn_heads = self.attn_heads
        c.attn_residual_mix = self.residual_mix
        c.fitness = self.fitness
        c.es_encode = self.es_encode
        c.es_max_depth = self.es_max_depth
        c.es_var_eps = self.es_var_eps
        c.es_prune_tol = self.es_prune_tol
        c.cppn_iters = self.cppn_iters
        c.n_eval = self.n_eval
        c.eval_sgd_steps = self.eval_steps
        # The established inner-loop protocol (every launch_*.sh in this
        # line): Adam at lr 0.01, eval budget 100, inner sgd-lr 0.10.  The
        # Config defaults (sgd, 5e-2) DIVERGE on a random-init phenotype,
        # which trips the finite guard and silently freezes the CPPN at its
        # seed — every arm then scores identically (caught 2026-12-09).
        c.in_context_optimizer = "adam"
        c.adam_lr = 0.01
        c.sgd_lr = 0.10
        for k, v in self.extra.items():
            setattr(c, k, v)
        return c


def default_grid() -> List[Arm]:
    """Depth x dim x heads, at the current champion recipe (heads schema,
    residual mix, trimmed fitness, ES-encoded fitness).  12 arms — enough
    to read depth and width marginals, small enough to finish."""
    arms = []
    for layers, dim, heads in itertools.product((1, 2, 3), (48, 96), (2, 4)):
        if heads * 12 > dim:            # head_dim >= 12 keeps q/k/v sane
            continue
        arms.append(Arm(name=f"L{layers}_d{dim}_h{heads}",
                        attn_layers=layers, attn_dim=dim, attn_heads=heads))
    return arms


def quick_grid() -> List[Arm]:
    return [Arm(name="L2_d48_h4", attn_layers=2, attn_dim=48, attn_heads=4),
            Arm(name="L3_d48_h4", attn_layers=3, attn_dim=48, attn_heads=4),
            Arm(name="L2_d96_h4", attn_layers=2, attn_dim=96, attn_heads=4),
            Arm(name="L2_d48_h4_noES", attn_layers=2, attn_dim=48,
                attn_heads=4, es_encode=False)]


# --------------------------------------------------------------------------
# Scoring: the established inner loop, one genome per arm.
# --------------------------------------------------------------------------
def score_arm(arm: Arm, base_cfg: T.Config, eps, device, seed: int) -> float:
    """Meta-train a random-genome CPPN for `arm` and return its mean
    accuracy on the shared `eps` sample. Mirrors evaluate_genome's
    dense-metaloop + fitness-encode split, minus the population."""
    import neat
    cfg = arm.config(base_cfg)
    torch.manual_seed(seed)
    random.seed(seed)

    template = T.build_phenotype(cfg)
    pc = T.build_param_coords(template, cfg.substrate_dim,
                              torch.device("cpu"), schema="heads")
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
    # NO cppn.to(device): TorchCPPN node genes shadow nn.Module.children(),
    # so .to() raises (the standing rule — CPPN stays on CPU; only the
    # encoded weight vector moves to the device).

    # Meta-loop fidelity fixes vs the first draft:
    #  * sgd_adapt returns the final LOSS (a float), not a differentiable
    #    tensor — the delta meta-loss must be built from the param vector
    #    exactly like evaluate_genome (W_after - W_init), with the finite
    #    guard (a diverged inner loop must not NaN the CPPN);
    #  * sgd task is ONE task per arm (established protocol: the inner
    #    adaptation target is fixed while the eval sample varies), drawn
    #    from the shared pool and excluded from the eval sample;
    #  * inner budget is sgd_steps (the meta-loop's own knob), not the
    #    eval budget.
    sgd_ep = eps[0]
    opt = torch.optim.SGD(cppn.parameters(), lr=cfg.cppn_lr)
    phen = T.build_phenotype(cfg)
    n_diverged = 0
    for _ in range(cfg.cppn_iters):
        sub = T._substrate_for(sgd_ep, pc, cfg)
        W_init = T.encode(cppn, pc, sub).to(device)   # grad -> cppn
        T.load_param_vector(phen, pc, W_init)
        T.sgd_adapt(phen, sgd_ep, cfg.sgd_steps, cfg.sgd_lr, device,
                    optimizer=cfg.in_context_optimizer, adam_lr=cfg.adam_lr)
        W_after = T.param_vector(phen, pc)
        delta = W_after - W_init
        if not torch.isfinite(delta).all():
            n_diverged += 1
            opt.zero_grad()
            continue
        loss = (delta * delta).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    # A meta-loop that diverges every iteration never trains the CPPN: every
    # arm then returns its seed genome and scores identically.  Surface it
    # loudly instead of letting it masquerade as a clean (flat) result.
    if n_diverged >= cfg.cppn_iters:
        print(f"    WARNING: inner loop diverged in ALL {cfg.cppn_iters} "
              f"meta iterations (sgd_lr={cfg.sgd_lr}, "
              f"optimizer={cfg.in_context_optimizer}) — CPPN untrained; "
              f"scores below are seed artifacts, NOT architecture signal.",
              flush=True)
    elif n_diverged:
        print(f"    (note: inner loop diverged in {n_diverged}/"
              f"{cfg.cppn_iters} meta iterations)", flush=True)

    # fitness: ES-encoded (or dense) accuracy on the shared sample
    accs = []
    for ep in eps:
        sub = T._substrate_for(ep, pc, cfg)
        with torch.no_grad():
            if cfg.es_encode:
                W = es_encode(cppn, pc, sub, var_eps=cfg.es_var_eps,
                              prune_tol=cfg.es_prune_tol)[0].to(device)
            else:
                W = T.encode(cppn, pc, sub).to(device)
        phen = T.build_phenotype(cfg)
        T.load_param_vector(phen, pc, W)
        torch.manual_seed(123)
        T.sgd_adapt(phen, ep, cfg.eval_sgd_steps, cfg.sgd_lr, device,
                    optimizer=cfg.in_context_optimizer,
                    adam_lr=cfg.adam_lr)
        accs.append(T.episode_accuracy(phen, ep, device))
    if cfg.fitness == "trimmed" and len(accs) >= 5:
        s = sorted(accs)
        return float(np.mean(s[1:-1]))
    return float(np.mean(accs))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid-size", type=int, default=30)
    ap.add_argument("--quick", action="store_true",
                    help="4-arm smoke grid instead of the full 12")
    ap.add_argument("--rounds", type=int, default=3,
                    help="successive-halving rounds")
    ap.add_argument("--n-tasks", type=int, default=12,
                    help="eval tasks in the FINAL round (shared by arms)")
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--cppn-seed", type=int, default=11)
    args = ap.parse_args()

    base = T.Config(phenotype="pure_attn", grid_size=args.grid_size,
                    channels=8)
    device = T.DEVICE
    arms = quick_grid() if args.quick else default_grid()
    print(f"MC meta-controller: {len(arms)} arms, {args.rounds} rounds, "
          f"grid {args.grid_size}, device {device}")

    rng = random.Random(args.seed)
    store = T.ARCStore.load(args.grid_size, seed=base.seed)

    # Successive halving: round r uses n_tasks[r] tasks; worst half drops.
    n0 = max(4, args.n_tasks // (2 ** (args.rounds - 1)))
    counts = [n0 * (2 ** r) for r in range(args.rounds)]
    counts[-1] = args.n_tasks
    print(f"task ladder: {counts}")

    alive = list(arms)
    scores: Dict[str, float] = {}
    for r, n in enumerate(counts):
        idx = rng.sample(range(len(store.eligible)), n + 1)
        eps = [store.make_episode(store.eligible[i], base.max_demos, rng)
               for i in idx[1:n + 1]]
        sgd_ep = store.make_episode(store.eligible[idx[0]],
                                    base.max_demos, rng)
        eps = [sgd_ep] + eps          # score_arm: eps[0] is the sgd task
        print(f"\n--- round {r+1}/{args.rounds}: {len(alive)} arms x {n} tasks")
        scored = []
        for arm in alive:
            t0 = time.time()
            s = score_arm(arm, base, eps, device, args.cppn_seed + r)
            scores[arm.name] = s
            scored.append((s, arm))
            print(f"    {arm.name:<22} {s:.4f}  ({time.time()-t0:.0f}s)")
        scored.sort(key=lambda x: -x[0])
        keep = max(1, len(scored) // 2)
        alive = [a for _, a in scored[:keep]]
        print(f"    -> keep {[a.name for a in alive]}")

    print("\n=== final ranking ===")
    for s, a in sorted(((scores[a.name], a) for a in arms),
                       key=lambda x: -x[0]):
        print(f"  {s:.4f}  {a.name}")

    # ---- per-knob marginals: does the knob move fitness at all? ----------
    print("\n=== per-knob marginal means (over arms scored) ===")
    for knob in ("attn_layers", "attn_dim", "attn_heads",
                 "residual_mix", "es_encode"):
        by_val: Dict[str, List[float]] = {}
        for a in arms:
            v = str(getattr(a, knob))
            by_val.setdefault(v, []).append(scores[a.name])
        line = "  ".join(f"{k}:{np.mean(v):.4f}" for k, v in
                         sorted(by_val.items()))
        spread = max(np.mean(v) for v in by_val.values()) - \
            min(np.mean(v) for v in by_val.values())
        print(f"  {knob:<14} {line}   spread={spread:.4f}")

    # ---- verdict: is a learned controller worth building? ----------------
    spreads = []
    for knob in ("attn_layers", "attn_dim", "attn_heads"):
        by_val: Dict[str, List[float]] = {}
        for a in arms:
            by_val.setdefault(str(getattr(a, knob)), []).append(
                scores[a.name])
        spreads.append(max(np.mean(v) for v in by_val.values()) -
                       min(np.mean(v) for v in by_val.values()))
    print(f"\nverdict: knob spreads {['%.4f' % s for s in spreads]}")
    if max(spreads) < 0.02:
        print("  -> all spreads < 0.02: architecture knobs are within the "
              "task-draw noise band at this budget. A learned controller "
              "would be fitting noise; spend the budget on the in-context "
              "optimizer / task signal instead.")
    else:
        print("  -> at least one knob spread > 0.02: the architecture "
              "signal is real. Build the Monte-Carlo controller over this "
              "knob vector next (bandit over the winning marginal).")


if __name__ == "__main__":
    main()
