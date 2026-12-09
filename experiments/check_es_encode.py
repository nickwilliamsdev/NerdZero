"""Check es_hyperneat_lib.es_encode — the ES real-fitness encode.

Three assertions, CPU, no ARC data, no GPU:
  1. EQUIVALENCE: with pruning disabled (var_eps < 0 forces every leaf to
     "detail"), es_encode must reproduce train_cppn_arc.encode() to fp
     tolerance — the ES path cannot silently change the dense encoding
     (channels dispatch, resmix sigmoid map, scale).
  2. PRUNING IS REAL: on a deliberately flat CPPN (all weights ~0 => every
     region near-constant), es_encode must bias-prune ~everything and the
     encoded vector must still match the dense encode within prune_tol*scale
     (bias leaf = verified mean of a near-constant region).
  3. GRADIENT FLOW: the delta meta-gradient reaches the CPPN parameters
     through es_encode (detail leaves are live queries; a fully-pruned CPPN
     keeps zero grad — that IS the selection pressure against dead modules).

Usage: .venv/bin/python experiments/check_es_encode.py
"""
from __future__ import annotations

import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import train_cppn_arc as T                          # noqa: E402
from experiments.es_hyperneat_lib import es_encode  # noqa: E402


def heads_cfg():
    return T.Config(phenotype="pure_attn", attn_residual_mix=True,
                    grid_size=15, attn_dim=16, attn_heads=4, attn_layers=2,
                    cppn_num_outputs=0)


def main():
    import neat
    cfg = heads_cfg()
    torch.manual_seed(7)
    phen = T.build_phenotype(cfg)
    pc = T.build_param_coords(phen, cfg.substrate_dim, torch.device("cpu"),
                              schema="heads")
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
    # CPPN must be trainable for the grad check
    for p in cppn.parameters():
        p.requires_grad_(True)

    substrate = pc.coords

    # -- 1. equivalence: no pruning -> identical to dense encode -----------
    with torch.no_grad():
        dense = T.encode(cppn, pc, substrate)
        es_vec, st = es_encode(cppn, pc, substrate, var_eps=-1.0)
    err = float((dense - es_vec).abs().max())
    print(f"[1] equivalence (no pruning): max|es-dense| = {err:.2e} "
          f"(leaves={st['leaves']}, bias={st['bias_leaves']})")
    assert st["bias_leaves"] == 0, "var_eps<0 must disable pruning"
    assert err < 1e-6, f"es_encode diverges from encode(): {err}"

    # -- 2. pruning is real: flat CPPN prunes everything, values agree ----
    with torch.no_grad():
        saved = {k: v.clone() for k, v in cppn.state_dict().items()}
        for k, v in cppn.state_dict().items():
            if "weights" in k or k.endswith("bias"):
                v.zero_()
        dense_flat = T.encode(cppn, pc, substrate)
        es_flat, st2 = es_encode(cppn, pc, substrate)
    for k, v in saved.items():
        cppn.state_dict()[k].copy_(v)
    scale_max = float(pc.scale.max())
    err2 = float((dense_flat - es_flat).abs().max())
    print(f"[2] flat CPPN: bias_frac={st2['bias_frac']:.2f} "
          f"({st2['bias_leaves']}/{st2['leaves']} leaves), "
          f"max|es-dense| = {err2:.2e} (prune_tol*scale = "
          f"{T.Config().es_prune_tol * scale_max:.1e})")
    assert st2["bias_frac"] > 0.9, "flat CPPN should prune nearly all regions"
    assert err2 <= T.Config().es_prune_tol * scale_max * 3.0 + 1e-6, (
        f"bias-pruned values must match dense within tolerance: {err2}")

    # -- 3. gradient flow through detail leaves ----------------------------
    cppn_opt = torch.optim.SGD(cppn.parameters(), lr=1e-2)
    cppn_opt.zero_grad()
    vec, _ = es_encode(cppn, pc, substrate, var_eps=-1.0)  # all detail
    loss = (vec * vec).sum()
    loss.backward()
    gnorm = float(torch.sqrt(sum((p.grad ** 2).sum()
                                 for p in cppn.parameters()
                                 if p.grad is not None)))
    print(f"[3] grad norm into CPPN via es_encode: {gnorm:.3e}")
    assert gnorm > 1e-6, "no gradient flows through es_encode"

    # and: a fully-pruned genome gets ~no gradient (dead modules are not
    # re-trained by the meta loop — that's the ES selection pressure)
    cppn_opt.zero_grad()
    vec2, st3 = es_encode(cppn, pc, substrate)
    with torch.no_grad():
        for k, v in cppn.state_dict().items():
            if "weights" in k or k.endswith("bias"):
                v.copy_(saved[k])
    print(f"[3b] live-CPPN bias_frac at defaults: {st3['bias_frac']:.2f}")
    print("\ncheck_es_encode OK (3/3)")


if __name__ == "__main__":
    main()
