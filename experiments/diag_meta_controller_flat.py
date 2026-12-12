"""Diagnose why mc_meta_controller scored every arm identically.

Hypotheses:
  H1  the eval sample's per-episode accuracy is dominated by the shared
      meta-task, so all arms collapse to the same number;
  H2  the meta-loop drives every arm to the same degenerate parameter
      vector (the delta-MSE surrogate has no gradient signal, so the CPPN
      drifts to whatever the seed gives and stays there);
  H3  sgd_adapt returns a float and the delta path never trains the CPPN.

Checks, on 4 shared tasks:
  * print per-episode accuracy spread within one arm (H1);
  * compare the encoded weight vectors of two different arms (H2);
  * verify the delta meta-loss actually has gradient (H3).
"""
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))), "experiments"))

import train_cppn_arc as T  # noqa: E402
from experiments.mc_meta_controller import Arm, score_arm, default_grid  # noqa: E402
from experiments.mc_module_ablation import champion_cfg, build_head_cppn  # noqa: E402


def main() -> None:
    cfg = champion_cfg()
    device = torch.device("cpu")
    store = T.ARCStore.load(cfg.grid_size, seed=cfg.seed)
    seed = 11
    rng = random.Random(seed)

    # 4 tasks, shared across arms (one is the sgd task)
    idx = rng.sample(range(len(store.eligible)), 5)
    eps = [store.make_episode(store.eligible[i], cfg.max_demos, rng)
           for i in idx]
    print("tasks:", [e.task_id for e in eps])

    # --- H2: do different arms even produce different weight vectors? -----
    grid = default_grid()
    arms = {a.name: a for a in grid if a.name in
            ("L1_d48_h2", "L1_d96_h2", "L2_d48_h4", "L2_d48_h4_noES")}
    vecs = {}
    for name, arm in arms.items():
        c = arm.config(cfg)
        pc = T.build_param_coords(T.build_phenotype(c), c.substrate_dim,
                                  device, schema="heads")
        s = eps[0]
        sub = T._substrate_for(s, pc, c)
        with torch.no_grad():
            vecs[name] = (T.encode(_fresh_cppn(c, pc, seed), pc, sub), pc)
    names = list(vecs)
    print("\nH2: pairwise distance between encoded weight vectors")
    print("    (arms differ in size, so compare on the common prefix):")
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            v1, p1 = vecs[names[i]]
            v2, p2 = vecs[names[j]]
            n = min(len(v1), len(v2))
            d = float((v1[:n] - v2[:n]).norm())
            print(f"  {names[i]:18s} vs {names[j]:18s}  "
                  f"{d:.4f}  (sizes {len(v1)} vs {len(v2)}, "
                  f"common prefix {n})")

    # --- H1/H3: per-arm scores + per-episode accuracy spread --------------
    print("\nH1/H3: score_arm per arm, and per-episode accuracy spread:")
    for name, arm in arms.items():
        c = arm.config(cfg)
        s = score_arm(arm, cfg, eps, device, seed)
        # per-episode accuracies for the same arm (re-encode path)
        accs = _per_episode_acc(arm, cfg, eps, device, seed)
        print(f"  {name:18s} score={s:.4f}  "
              f"per-ep accs={[round(a, 3) for a in accs]} "
              f"spread={max(accs) - min(accs):.3f}")


def _fresh_cppn(c, pc, seed):
    import neat
    torch.manual_seed(seed)
    random.seed(seed)
    template = T.build_phenotype(c)
    n_out = max(pc.channels) + 1
    c.cppn_num_outputs = n_out
    neat_cfg = T.build_neat_config(c)
    pop = neat.Population(neat_cfg)
    genome = list(pop.population.values())[0]
    return T.create_torch_cppn(
        genome=genome, config=neat_cfg,
        leaf_names=[f"c{i}" for i in range(pc.dim)],
        node_names=[f"out{i}" for i in range(n_out)],
        output_mode="tensor")


def _per_episode_acc(arm, cfg, eps, device, seed):
    c = arm.config(cfg)
    pc = T.build_param_coords(T.build_phenotype(c), c.substrate_dim,
                              device, schema="heads")
    cppn = _fresh_cppn(c, pc, seed)
    accs = []
    for ep in eps:
        sub = T._substrate_for(ep, pc, c)
        with torch.no_grad():
            W = T.encode(cppn, pc, sub).to(device)
        phen = T.build_phenotype(c)
        T.load_param_vector(phen, pc, W)
        torch.manual_seed(123)
        T.sgd_adapt(phen, ep, c.eval_sgd_steps, c.sgd_lr, device,
                    optimizer=c.in_context_optimizer, adam_lr=c.adam_lr)
        accs.append(T.episode_accuracy(phen, ep, device))
    return accs


if __name__ == "__main__":
    main()