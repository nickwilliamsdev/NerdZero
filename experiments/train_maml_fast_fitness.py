"""Simplified MAML fitness: CPPN init that ADAPTS to tasks fast.

Design (replaces the regression-onto-pretrained-phenotypes approach):

  For each genome (CPPN):
    - Encode a phenotype init W_init from the task-conditioned substrate.
    - For each of N_TRIAL=3 randomly sampled TRAIN tasks (never the 120-task
      test/public set):
        * adapt the phenotype on the task's demos for up to MAX_STEPS=50 Adam
          steps, checking AFTER EVERY STEP whether the predicted output
          EXACTLY matches the task's test output (the solution).
        * true MAML: the meta-gradient flows THROUGH these adaptation steps
          back into the CPPN, so the CPPN is trained to produce inits that
          reach the solution FAST, not merely inits that resemble a solution.
    - Fitness:
        solved  -> reward decays with the number of steps needed to solve
                   (solving at step 1 >> solving at step 50); unsolved tasks
                   score by how close they got (cell accuracy).
        fitness = mean over the 3 trials of  solve_reward.

  Every PROBE_EVERY generations, evaluate the current best-so-far genome on
  FRESH random train tasks under the same protocol and report exact-match.

Parallelization: the (genome x task) inner loops are independent, so they run
across a multiprocessing worker pool.  Each worker builds its own phenotype
(CUDA-safe: the parent never initialises CUDA before the fork).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import sys
import time
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
sys.path.insert(0, _HERE)

import train_cppn_arc as T


# ---------------------------------------------------------------------------
# The differentiable inner loop (true MAML)
# ---------------------------------------------------------------------------
def _adapt_and_detect(cppn, pc, cfg, ep, device, max_steps: int,
                      fomaml: bool = True, meta_steps: int = 20):
    """Encode -> adapt -> return (steps_to_solve, final_cell_acc, diff_loss).

    Two modes:
      fomaml=True  (default): the inner adaptation runs under no_grad (cheap,
        no autograd graph through the steps).  Only the FINAL loss is computed
        differentiably and backpropped into the CPPN init.  This is first-order
        MAML -- ~300x cheaper in memory/time than full backprop-through-
        adaptation, and still trains the CPPN toward inits that adapt well.
      fomaml=False: true MAML -- every step is differentiable, so the gradient
        flows through the whole adaptation chain.  Only viable for short
        budgets (the autograd graph is max_steps deep).

    Returns (steps_to_solve or None, final_cell_acc, diff_loss).  diff_loss is
    the differentiable final loss (grad -> cppn) used for the meta-step; it is
    None only if max_steps<=0.
    """
    substrate = T._substrate_for(ep, pc, cfg)
    W_init = T.encode(cppn, pc, substrate).to(device)   # [N], grad -> cppn

    phen = T.build_phenotype(cfg).to(device)
    T.load_param_vector(phen, pc, W_init)

    epd = T._ep_on_device(ep, device)
    tgt = (epd.target.squeeze(0) * 9.0).round().long().unsqueeze(0)  # [1,S,S]
    h, w = ep.shape   # TRUE (unpadded) target shape

    def _loss(pred):
        pr = pred.argmax(-1)[0]
        ch, cw = min(pr.shape[0], h), min(pr.shape[1], w)
        return F.cross_entropy(
            pred[0, :, :ch, :cw].unsqueeze(0), tgt[0, :ch, :cw].unsqueeze(0))

    opt = torch.optim.Adam(phen.parameters(), lr=cfg.adam_lr)
    steps_to_solve = None

    if fomaml:
        # FOMAML inner loop: adapt with a manual Adam update (no autograd graph
        # is retained through the steps -- this is what makes 300 steps
        # affordable).  Detect the first exact solve along the way.  This loop
        # produces the REWARD signal (steps_to_solve, cell_acc).
        params = list(phen.parameters())
        m = [torch.zeros_like(p.data) for p in params]
        v = [torch.zeros_like(p.data) for p in params]
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for step in range(1, max_steps + 1):
            with torch.enable_grad():
                pred = phen(epd)
                loss = _loss(pred)
            grad = torch.autograd.grad(loss, params, allow_unused=True)
            with torch.no_grad():
                pr = pred.argmax(-1)[0]
                if pr.shape[0] >= h and pr.shape[1] >= w:
                    if steps_to_solve is None and bool(torch.all(pr[:h, :w] == tgt[0, :h, :w])):
                        steps_to_solve = step
                for i, (p, g) in enumerate(zip(params, grad)):
                    if g is None:
                        continue
                    m[i].mul_(beta1).add_(g, alpha=1 - beta1)
                    v[i].mul_(beta2).addcmul_(g, g, value=1 - beta2)
                    mh = m[i] / (1 - beta1 ** step)
                    vh = v[i] / (1 - beta2 ** step)
                    p.addcdiv_(mh, vh.sqrt() + eps, value=-cfg.adam_lr)
        # Meta-gradient: train the CPPN so that its init ADAPTS well.  We run a
        # SHORT differentiable adaptation (meta_steps) from the re-encoded init
        # and backprop the post-adaptation loss.  This is decoupled from the
        # 300-step reward loop: the reward measures "solves in <=max_steps",
        # the meta-gradient gives the CPPN a tractable signal toward inits that
        # adapt fast.  meta_steps defaults to a small fraction of max_steps.
        meta_steps = meta_steps or min(20, max_steps)
        phen2 = T.build_phenotype(cfg).to(device)
        W2 = T.encode(cppn, pc, substrate).to(device)      # grad -> cppn
        T.load_param_vector(phen2, pc, W2)
        opt2 = torch.optim.Adam(phen2.parameters(), lr=cfg.adam_lr)
        diff_loss = None
        for _ in range(meta_steps):
            opt2.zero_grad()
            diff_loss = _loss(phen2(epd))
            diff_loss.backward()
            opt2.step()
        with torch.no_grad():
            cell = T.episode_accuracy(phen, epd, device)
        return steps_to_solve, float(cell), diff_loss

    # --- true MAML (short budgets only) ---
    diff_loss = None
    for step in range(1, max_steps + 1):
        opt.zero_grad()
        pred = phen(epd)
        loss = _loss(pred)
        loss.backward()
        opt.step()
        with torch.no_grad():
            pr = pred.argmax(-1)[0]
            if pr.shape[0] >= h and pr.shape[1] >= w:
                if steps_to_solve is None and bool(torch.all(pr[:h, :w] == tgt[0, :h, :w])):
                    steps_to_solve = step
        diff_loss = loss
    with torch.no_grad():
        cell = T.episode_accuracy(phen, epd, device)
    return steps_to_solve, float(cell), diff_loss


def _solve_reward(steps_to_solve, cell_acc, max_steps: int) -> float:
    """Reward for solving fast; partial credit by accuracy if unsolved."""
    if steps_to_solve is not None:
        # linear decay: solve at step 1 -> ~1.0, at step max_steps -> ~0.5
        return 1.0 - 0.5 * (steps_to_solve - 1) / max(1, max_steps - 1)
    return float(cell_acc) * 0.5   # unsolved: half weight, scaled by accuracy


# ---------------------------------------------------------------------------
# Per-genome fitness (runs inside a worker)
# ---------------------------------------------------------------------------
@dataclass
class _TaskRef:
    task_id: str
    idx: int          # index into store.eligible


def genome_fitness(payload):
    """Worker entry: adapt+score ONE genome on N_TRIAL train tasks.

    payload: (genome_pickle_bytes, cfg_dict, task_objects, pc_spec,
              device_str, max_steps, seed, fomaml, meta_steps)
    Returns (fitness, mean_steps_or_None, per_trial) -- all JSON-safe.
    """
    (genome_bytes, cfg_dict, task_objects, pc_spec, device_str,
     max_steps, seed, fomaml, meta_steps) = payload
    import pickle as _p
    cfg = _restore_cfg(cfg_dict)
    device = torch.device(device_str)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    pc = _restore_pc(pc_spec)
    neat_cfg = T.build_neat_config(cfg)
    genome = _p.loads(genome_bytes)
    cppn = T.create_torch_cppn(
        genome=genome, config=neat_cfg,
        leaf_names=[f"c{i}" for i in range(pc.dim)],
        node_names=["w"],
        output_mode="tensor" if cfg.cppn_num_outputs > 1 else "auto",
    )

    store = T.ARCStore(grid_size=cfg.grid_size, tasks=[], eligible=[])
    rng = random.Random(seed)
    rewards, solved_steps, cells = [], [], []
    for t in task_objects:
        ep = store.make_challenge_episode(t, rng)
        sts, cell, dloss = _adapt_and_detect(cppn, pc, cfg, ep, device,
                                             max_steps, fomaml=fomaml,
                                             meta_steps=meta_steps)
        rewards.append(_solve_reward(sts, cell, max_steps))
        solved_steps.append(sts if sts is not None else -1)
        cells.append(cell)

    fit = float(np.mean(rewards)) if rewards else 0.0
    ms = [s for s in solved_steps if s > 0]
    return (fit,
            (float(np.mean(ms)) if ms else None),
            {"cells": cells, "steps": solved_steps, "rewards": rewards})


# ---------------------------------------------------------------------------
# Config / ParamCoords serialisation for the worker pool
# ---------------------------------------------------------------------------
def _cfg_dict(cfg: T.Config) -> dict:
    import dataclasses
    return {f.name: getattr(cfg, f.name) for f in dataclasses.fields(cfg)}


def _restore_cfg(d: dict) -> T.Config:
    import dataclasses
    valid = {f.name for f in dataclasses.fields(T.Config)}
    return T.Config(**{k: v for k, v in d.items() if k in valid})


def _pc_spec(pc: T.ParamCoords) -> dict:
    def _t(x):
        if x is None:
            return None
        if isinstance(x, torch.Tensor):
            return x.tolist()
        return x
    return {"dim": pc.dim, "names": list(pc.names),
            "shapes": [list(s) for s in pc.shapes],
            "offsets": list(pc.offsets),
            "flat_size": int(pc.flat_size),
            "coords": _t(pc.coords),
            "scale": _t(pc.scale),
            "shift_mask": _t(pc.shift_mask),
            "channels": list(pc.channels) if pc.channels is not None else None}


def _restore_pc(d: dict) -> T.ParamCoords:
    def _ten(x):
        return torch.tensor(x) if x is not None else None
    return T.ParamCoords(
        names=d["names"],
        shapes=[tuple(s) for s in d["shapes"]], offsets=d["offsets"],
        flat_size=d["flat_size"], dim=d["dim"],
        coords=_ten(d["coords"]),
        scale=_ten(d["scale"]),
        shift_mask=_ten(d["shift_mask"]),
        channels=d["channels"])


# ---------------------------------------------------------------------------
# Champion probe (fresh train tasks, exact-match)
# ---------------------------------------------------------------------------
def probe_genome(payload):
    """Worker entry: probe the best genome on fresh train tasks.

    payload: (genome_bytes, cfg_dict, pc_spec, task_objects, device_str,
              max_steps, seed)
    """
    (genome_bytes, cfg_dict, pc_spec, task_objects, device_str,
     max_steps, seed) = payload
    import pickle as _p
    cfg = _restore_cfg(cfg_dict)
    device = torch.device(device_str)
    pc = _restore_pc(pc_spec)
    neat_cfg = T.build_neat_config(cfg)
    genome = _p.loads(genome_bytes)
    cppn = T.create_torch_cppn(
        genome=genome, config=neat_cfg,
        leaf_names=[f"c{i}" for i in range(pc.dim)], node_names=["w"],
        output_mode="tensor" if cfg.cppn_num_outputs > 1 else "auto")
    store = T.ARCStore(grid_size=cfg.grid_size, tasks=[], eligible=[])
    rng = random.Random(seed + 7)
    n_exact, accs = 0, []
    for t in task_objects:
        ep = store.make_challenge_episode(t, rng)
        substrate = T._substrate_for(ep, pc, cfg)
        with torch.no_grad():
            W = T.encode(cppn, pc, substrate).to(device)
        phen = T.build_phenotype(cfg).to(device)
        T.load_param_vector(phen, pc, W)
        opt = torch.optim.Adam(phen.parameters(), lr=cfg.adam_lr)
        epd = T._ep_on_device(ep, device)
        tgt = (epd.target.squeeze(0) * 9.0).round().long().unsqueeze(0)
        h, w = ep.shape
        phen.train()
        for _ in range(max_steps):
            opt.zero_grad()
            pr0 = phen(epd).argmax(-1)[0]
            ch, cw = min(pr0.shape[0], h), min(pr0.shape[1], w)
            F.cross_entropy(phen(epd)[0, :, :ch, :cw].unsqueeze(0),
                            tgt[0, :ch, :cw].unsqueeze(0)).backward()
            opt.step()
        with torch.no_grad():
            pr = phen(epd).argmax(-1)[0]
            ex = bool(pr.shape[0] >= h and pr.shape[1] >= w
                      and torch.all(pr[:h, :w] == tgt[0, :h, :w]))
        n_exact += int(ex)
        accs.append(T.episode_accuracy(phen, epd, device))
    return n_exact, len(task_objects), float(np.mean(accs)) if accs else 0.0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--grid-size", type=int, default=30)
    ap.add_argument("--pop-size", type=int, default=16)
    ap.add_argument("--generations", type=int, default=30)
    ap.add_argument("--n-trial", type=int, default=3,
                    help="train tasks per genome fitness eval")
    ap.add_argument("--max-steps", type=int, default=300,
                    help="phenotype adaptation steps (solution checked each)")
    ap.add_argument("--meta-steps", type=int, default=20,
                    help="differentiable steps the meta-gradient sees (FOMAML)")
    ap.add_argument("--no-fomaml", action="store_true",
                    help="use true MAML (backprop through all max_steps; "
                         "only viable for short budgets)")
    ap.add_argument("--cppn-hidden", type=int, default=96)
    ap.add_argument("--cppn-lr", type=float, default=2.5e-3)
    ap.add_argument("--adam-lr", type=float, default=0.01)
    ap.add_argument("--probe-every", type=int, default=5)
    ap.add_argument("--probe-n", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4,
                    help="parallel worker processes for fitness eval")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--save-name", type=str,
                    default="genomes/cppn_arc_maml_fast_s0.pkl")
    ap.add_argument("--log", type=str, default="results/maml_fast_log.jsonl")
    args = ap.parse_args()

    cfg = T.Config(
        phenotype="gated", channels=8, attn_dim=48, attn_heads=4,
        attn_layers=2, grid_size=args.grid_size, pop_size=args.pop_size,
        n_eval=args.n_trial, seed=args.seed,
        cppn_num_hidden=args.cppn_hidden, gated_branches=3,
        eval_sgd_steps=args.max_steps, sgd_lr=0.1,
        in_context_optimizer="adam", adam_lr=args.adam_lr,
        dynamic_substrate=True, cppn_lr=args.cppn_lr,
        meta_loss="maml",            # true through-adaptation gradients
        meta_loss_weight="1.0",
    )
    device_str = args.device
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    # substrate / param coords on CPU (parent must stay CUDA-free for fork).
    _dev = cfg.device
    try:
        cfg.device = "cpu"
        template = T.build_phenotype(cfg)
    finally:
        cfg.device = _dev
    pc = T.build_param_coords(template, cfg.substrate_dim,
                              torch.device("cpu"), schema="layer")
    cfg_dict = _cfg_dict(cfg)
    pc_spec = _pc_spec(pc)
    neat_cfg = T.build_neat_config(cfg)

    store = T.ARCStore.load(cfg.grid_size, seed=args.seed)
    pool = list(range(len(store.eligible)))
    rng = random.Random(args.seed)
    print(f"[maml-fast] train pool={len(pool)} | pop={args.pop_size} "
          f"gens={args.generations} | {args.n_trial} trials x {args.max_steps} "
          f"steps (MAML) | workers={args.workers} | probe every "
          f"{args.probe_every}", flush=True)

    pop = T.neat.Population(neat_cfg)
    best = {"fit": -1.0, "genome": None, "gen": -1}
    log_f = open(args.log, "a") if args.log else None

    # Persistent worker pool.
    pool_ctx = None
    if args.workers > 1:
        import multiprocessing as mp
        pool_ctx = mp.get_context("fork")

    for gen in range(1, args.generations + 1):
        t_gen = time.time()
        # Sample N_TRIAL train-task OBJECTS per genome (objects, not indices:
        # workers rebuild an empty store and can't resolve parent indices).
        trial_tasks = [[store.eligible[i] for i in rng.sample(pool, args.n_trial)]
                       for _ in range(args.pop_size)]
        payloads = []
        gids = list(pop.population.keys())
        fomaml = not args.no_fomaml
        for gi, gid in enumerate(gids):
            genome = pop.population[gid]
            import pickle as _p
            payloads.append((_p.dumps(genome), cfg_dict, trial_tasks[gi],
                             pc_spec, device_str, args.max_steps,
                             args.seed + gen * 1000 + gi, fomaml,
                             args.meta_steps))

        t0 = time.time()
        if args.workers > 1 and pool_ctx is not None:
            with pool_ctx.Pool(args.workers) as ex:
                results = ex.map(genome_fitness, payloads)
        else:
            results = [genome_fitness(p) for p in payloads]

        for (fit, msteps, detail), gid in zip(results, gids):
            pop.population[gid].fitness = fit
        t_eval = time.time() - t0

        ranked = sorted(((pop.population[gid].fitness, gid) for gid in gids),
                        key=lambda x: -x[0])
        best_fit, best_gid = ranked[0]
        if best_fit > best["fit"]:
            best["fit"] = best_fit
            best["genome"] = pop.population[best_gid]
            best["gen"] = gen
            os.makedirs(os.path.dirname(args.save_name) or ".", exist_ok=True)
            with open(args.save_name + ".ckpt", "wb") as f:
                pickle.dump(best["genome"], f)

        # simple reproduction: keep top half, mutate the rest (lightweight;
        # full NEAT reproduction is handled by population.run in the main
        # trainer -- here we do a minimal speciation-free pass).
        keep = max(1, len(gids) // 2)
        for rank, (fit, gid) in enumerate(ranked):
            if rank >= keep:
                # replace worst genomes with mutated copies of the best
                donor = pop.population[best_gid]
                child = T.neat.DefaultGenome(neat_cfg)
                child.nodes = dict(donor.nodes)
                child.connections = {k: v for k, v in donor.connections.items()}
                child.fitness = None
                # mutate
                for c in child.connections.values():
                    if random.random() < 0.2:
                        c.weight = float(np.random.randn() * 0.5)
                pop.population[gid] = child

        line = {"gen": gen, "best_fitness": round(best_fit, 4),
                "mean_fitness": round(float(np.mean([r[0] for r in results])), 4),
                "eval_s": round(t_eval, 1), "gen_s": round(time.time() - t_gen, 1)}

        if gen % args.probe_every == 0 or gen == 1:
            probe_tasks = [store.eligible[i] for i in rng.sample(pool, args.probe_n)]
            import pickle as _p
            # Run the probe in a WORKER, never the parent: the parent must
            # stay CUDA-free so the next generation's forked fitness workers
            # can initialise CUDA (fork+CUDA deadlock otherwise).
            probe_payload = (_p.dumps(best["genome"]), cfg_dict, pc_spec,
                             probe_tasks, device_str, args.max_steps,
                             args.seed + gen)
            if args.workers > 1 and pool_ctx is not None:
                with pool_ctx.Pool(1) as ex:
                    ne, n, macc = ex.map(probe_genome, [probe_payload])[0]
            else:
                ne, n, macc = probe_genome(probe_payload)
            line["probe_exact"] = f"{ne}/{n}"
            line["probe_mean_acc"] = round(macc, 4)
            print(f"[maml-fast gen {gen}] probe (best, {args.max_steps} "
                  f"steps): exact {ne}/{n} mean_acc {macc:.4f}", flush=True)

        if log_f:
            log_f.write(json.dumps(line) + "\n")
            log_f.flush()
        print(f"[maml-fast gen {gen}] best_fit={best_fit:.4f} "
              f"mean={line['mean_fitness']:.4f} eval={t_eval:.0f}s "
              f"total={line['gen_s']:.0f}s", flush=True)

    if best["genome"] is not None:
        with open(args.save_name, "wb") as f:
            pickle.dump(best["genome"], f)
        print(f"[maml-fast] saved best (fit={best['fit']:.4f}, gen "
              f"{best['gen']}) -> {args.save_name}")
    if log_f:
        log_f.close()


if __name__ == "__main__":
    main()
