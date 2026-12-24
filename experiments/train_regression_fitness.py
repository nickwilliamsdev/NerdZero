"""New fitness trainer: CPPNs as REGRESSIONS onto per-task pretrained phenotypes.

Motivation
----------
The established fitness (evaluate_genome) uses a first-order delta loss: it
rewards a CPPN whose encoded init, after a few adaptation steps, lands close to
where it started.  That does not directly reward FAST adaptation.  The
random-init-phenotype baseline (13/20 exact with NO genome) showed the
architecture adapts well on its own, so there is headroom for the CPPN to
specialise the init for *speed* of adaptation.

This trainer instead treats each CPPN as a function that must REGRESS ONTO a
set of pretrained per-task phenotype weight-vectors:

  Phase A (per generation, parallel over tasks):
      For each of the N_TARGET tasks, train a phenotype from RANDOM init for
      `target_steps` Adam steps on that task's demos (challenge protocol).  The
      END weight-vector is the regression TARGET for that task.  These targets
      are "good adapted phenotypes" -- the thing a fast-adapting CPPN should be
      able to jump to from its init.

  Phase B (per genome, parallel over genomes):
      Each CPPN is queried at the task-conditioned substrate of each target
      task and must reproduce that task's target weight-vector.  It gets
      `cppn_steps` gradient steps on
          loss = mean_over_tasks || encode(substrate(task)) - target(task) ||^2
      Fitness = 1 / (1 + loss)  (inverse of the mean loss; higher is better).

  Champion probe (every `probe_every` generations):
      Evaluate the most-recent champion on `probe_n` FRESH random TRAIN tasks
      (never the 120-task test/public set), adapting its phenotype for
      `probe_steps` steps, and report exact-match + cell accuracy.  This is the
      "does the CPPN actually let the phenotype adapt fast?" check.

Because dynamic_substrate=True (default), ONE genome encodes DIFFERENT weights
per task: the substrate is shifted by task_shift(ep), a closed-form function of
the query grid's statistics.  So a single CPPN can regress onto 12 different
per-task targets -- that is exactly what Phase B trains.

Data hygiene: the 12 target tasks and the probe tasks are sampled ONLY from
store.eligible (the ARC-AGI-2 TRAIN pool, grid<=30).  The 120-task test/public
eval set is never touched here.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import sys
import time
from dataclasses import replace
from typing import List

import numpy as np
import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
sys.path.insert(0, _HERE)

import train_cppn_arc as T
from diag_adam_budget_grid30 import exact_grid_match


# ---------------------------------------------------------------------------
# Phase A: pretrained per-task target phenotypes
# ---------------------------------------------------------------------------
def build_targets(cfg: T.Config, tasks, pc: T.ParamCoords, neat_cfg,
                  device, target_steps: int, seed: int) -> List[torch.Tensor]:
    """Train one phenotype per task from random init; return end weight-vectors.

    Each phenotype is freshly randomly initialised (the SAME init for every
    task, so the targets differ only because of the task), adapted on the
    task's demos for `target_steps` Adam steps (challenge protocol), and its
    final weight-vector is returned.  These are the regression targets.
    """
    store = T.ARCStore(grid_size=cfg.grid_size, tasks=[], eligible=[])
    rng = random.Random(seed)
    targets: List[torch.Tensor] = []
    for t in tasks:
        ep = store.make_challenge_episode(t, rng)
        torch.manual_seed(seed)
        phen = T.build_phenotype(cfg).to(device)
        # Adapt on the demos: query = each demo input, target = its output,
        # exactly the in-context objective.  Use sgd_adapt with a synthetic
        # episode whose target is the FIRST demo's output (the standard inner
        # loop); for regression-target purposes any consistent adaptation is
        # fine -- we just want "a well-adapted phenotype for this task".
        # Simplest correct approach: adapt on the challenge episode itself
        # (demos -> predict test output) for target_steps.
        opt = torch.optim.Adam(phen.parameters(), lr=cfg.adam_lr)
        epd = T._ep_on_device(ep, device)
        tgt = (epd.target.squeeze(0) * 9.0).round().long().unsqueeze(0)
        phen.train()
        for _ in range(target_steps):
            opt.zero_grad()
            loss = F.cross_entropy(phen(epd), tgt)
            loss.backward()
            opt.step()
        phen.eval()
        W = T.param_vector(phen, pc).detach().cpu()
        targets.append(W)
    return targets


# ---------------------------------------------------------------------------
# Phase B: each CPPN regresses onto the per-task targets
# ---------------------------------------------------------------------------
def cppn_regression_loss(cppn, targets: List[torch.Tensor],
                         substrates: List[torch.Tensor],
                         pc: T.ParamCoords, device) -> torch.Tensor:
    """mean_over_tasks || encode(substrate_task) - target_task ||^2 ."""
    losses = []
    for W_t, sub in zip(targets, substrates):
        W_pred = T.encode(cppn, pc, sub).to(device)      # [N], grad -> cppn
        W_t = W_t.to(device)
        losses.append(((W_pred - W_t) ** 2).mean())
    return torch.stack(losses).mean()


def fitness_for_genome(genome, targets, substrates, pc, neat_cfg, cfg,
                       device, cppn_steps: int):
    """Run `cppn_steps` SGD steps on the regression loss; return (fitness, loss)."""
    dim = pc.dim
    cppn = T.create_torch_cppn(
        genome=genome, config=neat_cfg,
        leaf_names=[f"c{i}" for i in range(dim)],
        node_names=["w"],
        output_mode="tensor" if cfg.cppn_num_outputs > 1 else "auto",
    )  # CPU
    opt = torch.optim.SGD(cppn.parameters(), lr=cfg.cppn_lr)
    last = None
    for _ in range(cppn_steps):
        loss = cppn_regression_loss(cppn, targets, substrates, pc, device)
        if not torch.isfinite(loss):
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
        last = float(loss.item())
    if last is None:
        last = float("inf")
    return 1.0 / (1.0 + last), last


# ---------------------------------------------------------------------------
# Champion probe: fresh TRAIN tasks, few adaptation steps
# ---------------------------------------------------------------------------
def probe_champion(genome, cfg: T.Config, pc: T.ParamCoords, neat_cfg,
                   probe_tasks, device, probe_steps: int, seed: int):
    """Adapt the champion's phenotype for probe_steps on fresh train tasks.

    Returns (n_exact, n, mean_acc, task_ids).  Tasks are drawn from the TRAIN
    pool only.
    """
    store = T.ARCStore(grid_size=cfg.grid_size, tasks=[], eligible=[])
    rng = random.Random(seed + 999)
    cppn = T.create_torch_cppn(
        genome=genome, config=neat_cfg,
        leaf_names=[f"c{i}" for i in range(pc.dim)],
        node_names=["w"],
        output_mode="tensor" if cfg.cppn_num_outputs > 1 else "auto",
    )
    n_exact, accs, tids = 0, [], []
    for t in probe_tasks:
        ep = store.make_challenge_episode(t, rng)
        phen = T.build_phenotype(cfg).to(device)
        substrate = T._substrate_for(ep, pc, cfg)
        with torch.no_grad():
            W = T.encode(cppn, pc, substrate).to(device)
        T.load_param_vector(phen, pc, W)
        # adapt probe_steps
        opt = torch.optim.Adam(phen.parameters(), lr=cfg.adam_lr)
        epd = T._ep_on_device(ep, device)
        tgt = (epd.target.squeeze(0) * 9.0).round().long().unsqueeze(0)
        phen.train()
        for _ in range(probe_steps):
            opt.zero_grad()
            F.cross_entropy(phen(epd), tgt).backward()
            opt.step()
        ex = exact_grid_match(phen, ep, device)
        acc = T.episode_accuracy(phen, epd, device)
        n_exact += int(ex)
        accs.append(float(acc))
        tids.append(str(getattr(t, "id", "")))
    mean_acc = float(np.mean(accs)) if accs else 0.0
    return n_exact, len(probe_tasks), mean_acc, tids


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def make_cfg(args) -> T.Config:
    return T.Config(
        phenotype="gated", channels=8, attn_dim=48, attn_heads=4,
        attn_layers=2, grid_size=args.grid_size, pop_size=args.pop_size,
        n_eval=args.n_target, seed=args.seed,
        cppn_num_hidden=args.cppn_hidden, gated_branches=3,
        eval_sgd_steps=args.probe_steps, sgd_lr=0.1,
        in_context_optimizer="adam", adam_lr=args.adam_lr,
        dynamic_substrate=True, cppn_lr=args.cppn_lr,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--grid-size", type=int, default=30)
    ap.add_argument("--pop-size", type=int, default=16)
    ap.add_argument("--generations", type=int, default=30)
    ap.add_argument("--n-target", type=int, default=12,
                    help="number of train tasks whose pretrained phenotypes "
                         "are the CPPN regression targets")
    ap.add_argument("--target-steps", type=int, default=100,
                    help="Adam steps to pretrain each target phenotype")
    ap.add_argument("--cppn-steps", type=int, default=10,
                    help="SGD steps each CPPN gets to fit the targets")
    ap.add_argument("--cppn-hidden", type=int, default=96)
    ap.add_argument("--cppn-lr", type=float, default=2.5e-3)
    ap.add_argument("--adam-lr", type=float, default=0.01)
    ap.add_argument("--probe-every", type=int, default=5)
    ap.add_argument("--probe-n", type=int, default=5)
    ap.add_argument("--probe-steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--save-name", type=str,
                    default="genomes/cppn_arc_regression_fit_s0.pkl")
    ap.add_argument("--log", type=str, default="results/regression_fit_log.jsonl")
    args = ap.parse_args()

    cfg = make_cfg(args)
    device = torch.device(args.device) if args.device != "auto" \
        else cfg.resolve_device()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    # --- substrate / param coords (CPU, like the established pipeline) ---
    _dev = cfg.device
    try:
        cfg.device = "cpu"
        template = T.build_phenotype(cfg)
    finally:
        cfg.device = _dev
    pc = T.build_param_coords(template, cfg.substrate_dim,
                              torch.device("cpu"), schema="layer")
    neat_cfg = T.build_neat_config(cfg)

    # --- TRAIN pool only (never the 120-task test set) ---
    store = T.ARCStore.load(cfg.grid_size, seed=args.seed)
    pool = list(range(len(store.eligible)))
    rng = random.Random(args.seed)
    print(f"[reg-fit] train pool: {len(pool)} eligible tasks | "
          f"device={device} | pop={args.pop_size} gens={args.generations} | "
          f"targets={args.n_target}x{args.target_steps}steps | "
          f"cppn {args.cppn_steps}steps | probe every {args.probe_every}",
          flush=True)

    pop = T.neat.Population(neat_cfg)
    best = {"fit": -1.0, "genome": None, "gen": -1}
    log_f = open(args.log, "a") if args.log else None

    for gen in range(1, args.generations + 1):
        t_gen = time.time()

        # Fresh random train tasks each generation for targets + probe.
        idx = rng.sample(pool, args.n_target + args.probe_n)
        target_tasks = [store.eligible[i] for i in idx[:args.n_target]]
        probe_tasks = [store.eligible[i] for i in idx[args.n_target:]]

        # Phase A: pretrained per-task target phenotypes.
        t0 = time.time()
        targets = build_targets(cfg, target_tasks, pc, neat_cfg, device,
                                args.target_steps, args.seed + gen)
        # Substrates: the task-conditioned query points per target task.
        store_e = T.ARCStore(grid_size=cfg.grid_size, tasks=[], eligible=[])
        rng_s = random.Random(args.seed)
        substrates = []
        for t in target_tasks:
            ep = store_e.make_challenge_episode(t, rng_s)
            substrates.append(T._substrate_for(ep, pc, cfg))
        t_phaseA = time.time() - t0

        # Phase B: score every genome by CPPN regression onto the targets.
        t0 = time.time()
        gen_fit = []
        for _gid, genome in pop.population.items():
            fit, loss = fitness_for_genome(genome, targets, substrates, pc,
                                           neat_cfg, cfg, device,
                                           args.cppn_steps)
            genome.fitness = fit
            gen_fit.append((fit, loss, _gid))
        t_phaseB = time.time() - t0

        gen_fit.sort(key=lambda x: -x[0])
        best_fit, best_loss, best_gid = gen_fit[0]
        if best_fit > best["fit"]:
            best["fit"] = best_fit
            best["genome"] = pop.population[best_gid]
            best["gen"] = gen
            os.makedirs(os.path.dirname(args.save_name) or ".", exist_ok=True)
            with open(args.save_name + ".ckpt", "wb") as f:
                pickle.dump(best["genome"], f)

        line = {"gen": gen, "best_fitness": round(best_fit, 6),
                "best_loss": round(best_loss, 6),
                "mean_fitness": round(float(np.mean([g[0] for g in gen_fit])), 6),
                "phaseA_s": round(t_phaseA, 1), "phaseB_s": round(t_phaseB, 1),
                "gen_s": round(time.time() - t_gen, 1)}

        # Champion probe every probe_every gens (and on gen 1).
        if gen % args.probe_every == 1 or gen == 1:
            champ = best["genome"]
            if champ is not None:
                ne, n, macc, tids = probe_champion(
                    champ, cfg, pc, neat_cfg, probe_tasks, device,
                    args.probe_steps, args.seed + gen)
                line["probe_exact"] = f"{ne}/{n}"
                line["probe_mean_acc"] = round(macc, 4)
                line["probe_tasks"] = [t[:8] for t in tids]
                print(f"[reg-fit gen {gen}] probe (best-so-far, "
                      f"{args.probe_steps} steps): exact {ne}/{n} "
                      f"mean_acc {macc:.4f}", flush=True)

        if log_f:
            log_f.write(json.dumps(line) + "\n")
            log_f.flush()
        print(f"[reg-fit gen {gen}] best_fit={best_fit:.4f} "
              f"(loss={best_loss:.4f}) mean_fit={line['mean_fitness']:.4f} | "
              f"phaseA={t_phaseA:.0f}s phaseB={t_phaseB:.0f}s "
              f"total={line['gen_s']:.0f}s", flush=True)

    # Final winner.
    if best["genome"] is not None:
        with open(args.save_name, "wb") as f:
            pickle.dump(best["genome"], f)
        print(f"[reg-fit] saved best genome (fit={best['fit']:.4f}, "
              f"gen {best['gen']}) -> {args.save_name}")
    if log_f:
        log_f.close()


if __name__ == "__main__":
    main()
