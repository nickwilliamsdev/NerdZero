"""Inner-SGD loss-per-step probe for the heads-schema residual-mix phenotype
(pure_attn + --attn-residual-mix).  Standing rule: any phenotype whose plain
inner loop can diverge at the run's lr must show its per-step loss curve on
ONE genome / ONE task before any population run (the frozen-eval NaN chain
started exactly here for the original pure_attn line).

Checks both in-context optimizers used in production:
  - SGD lr 0.10 clip 10  (the meta-loop inner budget)
  - Adam lr 0.01         (the champion in-context optimizer)

Run: .venv/bin/python experiments/probe_heads_inner_sgd.py
"""
import os
import pickle
import random
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

import train_cppn_arc as T


def run_probe(cfg, genome, tag, optimizer, steps, device):
    neat_cfg = T.build_neat_config(cfg)
    pc = T.build_param_coords(T.build_phenotype(cfg), cfg.substrate_dim,
                              torch.device("cpu"),
                              schema="heads" if cfg.attn_residual_mix else "kqv")
    store = T.ARCStore.load(cfg.grid_size, seed=cfg.seed)
    rng = random.Random(cfg.seed)
    ep = store.make_episode(store.eligible[0], cfg.max_demos, rng)

    sub = T._substrate_for(ep, pc, cfg)
    cppn = T.create_torch_cppn(genome=genome, config=neat_cfg,
                               leaf_names=[f"c{i}" for i in range(pc.dim)],
                               node_names=([f"r{j}" for j in range(cfg.cppn_num_outputs)]
                                           if cfg.cppn_num_outputs > 1 else ["k"]),
                               output_mode="tensor" if cfg.cppn_num_outputs > 1 else "auto")
    phen = T.build_phenotype(cfg).to(device)
    W = T.encode(cppn, pc, sub).to(device)
    T.load_param_vector(phen, pc, W)

    # replicate sgd_adapt's loop with per-step loss reporting
    phen.train()
    if optimizer == "adam":
        opt = torch.optim.Adam(phen.parameters(), lr=cfg.adam_lr)
        clip = None
    else:
        opt = torch.optim.SGD(phen.parameters(), lr=cfg.sgd_lr)
        clip = 10.0
    epd = T._ep_on_device(ep, device)
    target = (epd.target.squeeze(0) * 9.0).round().long().unsqueeze(0)
    losses, gnorms = [], []
    for _ in range(steps):
        opt.zero_grad()
        pred = phen(epd)
        loss = torch.nn.functional.cross_entropy(pred, target)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(phen.parameters(), 1e18))
        if clip is not None:
            torch.nn.utils.clip_grad_norm_(phen.parameters(), clip)
        opt.step()
        losses.append(float(loss.detach().cpu()))
        gnorms.append(gn)
    finite = all(l == l and abs(l) < 1e9 for l in losses)  # NaN/inf screen
    res_mix_vals = [float(torch.sigmoid(b.res_attn).item() * cfg.res_mix_range)
                    for b in phen.blocks] if cfg.attn_residual_mix else []
    print(f"{tag} [{optimizer}]: loss[0]={losses[0]:.3f} -> "
          f"loss[-1]={losses[-1]:.4f}  finite={finite}  "
          f"max_grad_norm={max(gnorms):.1f}  res_mix(attn)={res_mix_vals}")
    assert finite, f"DIVERGED/NAN: {tag} {optimizer}"
    return losses[-1]


def main():
    device = T.Config().resolve_device()
    common = dict(phenotype="pure_attn", grid_size=15, attn_dim=48,
                  attn_heads=4, attn_layers=4, cppn_num_hidden=48,
                  pop_size=3, seed=0)

    # 1. NEW: heads + residual mix (15 output channels)
    cfg_new = T.Config(attn_residual_mix=True, cppn_num_outputs=3 * 4 + 3, **common)
    # 2. CONTROL: legacy kqv 4-output pure_attn at the same size
    cfg_old = T.Config(attn_residual_mix=False, cppn_num_outputs=4, **common)

    neat_cfg = T.build_neat_config(cfg_new)
    pop = T.neat.Population(neat_cfg)
    g_new = list(pop.population.values())[0]
    neat_cfg_old = T.build_neat_config(cfg_old)
    pop_old = T.neat.Population(neat_cfg_old)
    g_old = list(pop_old.population.values())[0]

    # same seed -> same initial CPPN topology weights for both? not guaranteed;
    # identical genome not needed for a divergence probe, note it in output.
    print("NOTE: probes use independent random genomes per config "
          "(divergence screen, not an A/B).")
    for optimizer, steps in (("sgd", 12), ("adam", 24)):
        run_probe(cfg_new, g_new, "heads+resmix", optimizer, steps, device)
        run_probe(cfg_old, g_old, "kqv legacy  ", optimizer, steps, device)
    print("probe OK: all inner loops finite")


if __name__ == "__main__":
    main()
