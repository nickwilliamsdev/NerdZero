"""Verification for the heads substrate schema + encoded residual mixing
(train_cppn_arc.py, 2026-12-08). CPU-only, no ARC data needed beyond the
store load (uses a synthetic episode).

Checks (mirroring the multi-output CPPN verification recipe):
 1. layout    -- heads schema builds, every param owns a channel, residual
                 coords exist with the sigmoid flag, shift_mask frozen on
                 role+depth axes.
 2. per-head separation -- rows of q_proj belonging to different heads get
                 DIFFERENT axis-0 codes (the whole point of the schema);
                 different blocks get different axis-1 codes.
 3. swap test -- zeroing channel c of a real CPPN changes ONLY the params
                 owned by channel c.
 4. jacobian  -- d(encoded residual coord)/d(channel output node) != 0 for
                 the residual channel (meta-grad reaches it).
 5. res range -- encoded residual values lie in (0, res_mix_range) and the
                 phenotype forward with res_mix matches the fixed-residual
                 block when encoded residuals are set to 1.0.
 6. regression-- legacy kqv path unchanged: same coords as before the
                 channels field existed (channels None -> name dispatch).
Run: .venv/bin/python experiments/check_heads_schema.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn

import train_cppn_arc as T

PASS = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    PASS.append(bool(cond))
    print(f"[{status}] {name}" + (f"  ({detail})" if detail else ""))


def make_episode(cfg, seed=0):
    """One real ARC episode from the store (grid<=cfg.grid_size)."""
    store = T.ARCStore.load(cfg.grid_size, seed=seed)
    rng = __import__("random").Random(seed)
    return store.make_episode(store.eligible[0], cfg.max_demos, rng)


def channel_of_param(pc, prefix):
    """Channel owning the first coordinate of the named param."""
    for i, n in enumerate(pc.names):
        if n.endswith(prefix):
            return pc.channels[pc.offsets[i]]
    raise KeyError(prefix)


def main():
    cpu = torch.device("cpu")
    cfg = T.Config(phenotype="pure_attn", attn_residual_mix=True,
                   grid_size=15, attn_dim=16, attn_heads=4, attn_layers=2,
                   cppn_num_outputs=3 * 4 + 3, cppn_num_hidden=6, pop_size=3)
    phen = T.build_phenotype(cfg)

    # --- 1. layout -------------------------------------------------------
    pc = T.build_param_coords(phen, 5, cpu, schema="heads")
    check("heads: channels assigned", pc.channels is not None
          and all(0 <= c < cfg.cppn_num_outputs for c in pc.channels))
    res_idx = [i for i, r in enumerate(pc.resmix) if r]
    check("heads: 2 residual coords per block", len(res_idx) == 2 * cfg.attn_layers,
          f"got {len(res_idx)}")
    check("heads: shift_mask freezes role+depth",
          pc.shift_mask.tolist() == [0.0, 0.0, 1.0, 1.0, 1.0])
    # role codes must not sit on the domain boundary (clamp-collapse risk)
    codes = sorted({round(float(pc.coords[i, 0]), 6) for i in range(pc.flat_size)})
    check("heads: role codes in (0.05, 0.95)",
          all(0.05 < c < 0.95 for c in codes), f"{len(codes)} distinct codes")

    # --- 2. per-head / per-layer separation ------------------------------
    # q_proj rows: head = row // head_dim must map to distinct axis-0 codes
    qname = "blocks.0.q_proj.weight"
    off = pc.offsets[pc.names.index(qname)]
    d, hd = cfg.attn_dim, cfg.attn_dim // cfg.attn_heads
    head_codes = []
    for h in range(cfg.attn_heads):
        row = h * hd
        # flat index of the first element of matrix `row` (shape [d, d])
        head_codes.append(round(float(pc.coords[off + row * d, 0]), 6))
    check("heads: distinct axis-0 per head", len(set(head_codes)) == cfg.attn_heads,
          str(head_codes))
    q1 = "blocks.1.q_proj.weight"
    off1 = pc.offsets[pc.names.index(q1)]
    check("heads: distinct axis-1 per layer",
          float(pc.coords[off1, 1]) != float(pc.coords[off, 1]))
    # residual roles get their own codes distinct from all q/k/v codes
    res_codes = {round(float(pc.coords[i, 0]), 6) for i in res_idx}
    proj_codes = {round(float(pc.coords[off + r, 0]), 6)
                  for r in range(d * d)}
    check("heads: residual codes disjoint from q/k/v",
          not (res_codes & proj_codes) and len(res_codes) == 2)

    # --- 3. swap test on a real CPPN -------------------------------------
    import neat
    import tempfile
    neat_text = T.neat_config_text(5, cfg.cppn_num_outputs, 6, 3, seed=0)
    with tempfile.NamedTemporaryFile("w", delete=False) as f:
        f.write(neat_text)
        npath = f.name
    neat_cfg = neat.Config(neat.DefaultGenome, neat.DefaultReproduction,
                           neat.DefaultSpeciesSet, neat.DefaultStagnation, npath)
    torch.manual_seed(0)
    # Population sets the innovation tracker required by configure_new
    # (same construction the diag/eval scripts use).
    pop = neat.Population(neat_cfg)
    genome = list(pop.population.values())[0]
    cppn = T.create_torch_cppn(genome=genome, config=neat_cfg,
                               leaf_names=[f"c{i}" for i in range(5)],
                               node_names=[f"r{j}" for j in range(cfg.cppn_num_outputs)],
                               output_mode="tensor")

    sub = pc.coords
    base = T.encode(cppn, pc, sub).detach().clone()

    # pick the channel owning block0 k_proj head 2
    kname = "blocks.0.k_proj.weight"
    koff = pc.offsets[pc.names.index(kname)]
    hd2 = cfg.attn_dim // cfg.attn_heads
    k_row0 = koff + (2 * hd2) * cfg.attn_dim        # first elem of head-2 rows
    ch_k = pc.channels[k_row0]
    # zero ONLY the channel's own output node parameters.  NOTE: this must
    # NOT use named_parameters() -- TorchNode registers its children as an
    # nn.ModuleList (the same children() shadowing that blocks .to(device)),
    # so named_parameters() recurses into every shared hidden node and
    # zeroing them moves EVERY channel.
    onode = cppn.output_nodes[ch_k]
    own_params = {k: v.detach().clone() for k, v in onode._parameters.items()}
    for p in onode._parameters.values():
        p.data.zero_()
    zeroed = T.encode(cppn, pc, sub).detach().clone()
    changed = (base - zeroed).abs() > 1e-6
    # With the output node zeroed its activation is tanh(0)=0 on every point,
    # so exactly the coordinates gathered from channel ch_k must change.
    own_mask = torch.tensor([pc.channels[i] == ch_k for i in range(pc.flat_size)])
    outside_changed = (changed & ~own_mask).any().item()
    inside_changed = (changed & own_mask).any().item()
    for k, v in own_params.items():
        onode._parameters[k].data.copy_(v)
    check("swap: zeroing channel c leaves other channels' params untouched",
          not outside_changed and inside_changed,
          f"channel {ch_k} (k head2), {int(own_mask.sum())} coords")

    # --- 4. jacobian reaches the residual channel ------------------------
    rname = "blocks.0.res_attn"
    roff = pc.offsets[pc.names.index(rname)]
    ch_r = pc.channels[roff]
    vec = T.encode(cppn, pc, sub)
    g = torch.autograd.grad(vec[roff], list(cppn.parameters()),
                            retain_graph=True, allow_unused=True)
    gnorm = sum(float(x.pow(2).sum()) for x in g if x is not None) ** 0.5
    check("jacobian: meta-grad reaches residual coord", gnorm > 1e-8,
          f"gnorm={gnorm:.3e}, channel {ch_r}")

    # --- 5. residual range + identity at 1.0 -----------------------------
    eps = make_episode(cfg)
    check("res range: encoded residual in (0, range)",
          all(0.0 < float(base[i]) < cfg.res_mix_range for i in res_idx),
          f"values {[float(base[i]) for i in res_idx]}")
    # Set the residual params to the sigmoid centre (raw 0 -> range/2 = 1.0)
    # and compare against a residual-mix-off phenotype with the same weights:
    # effective residual 1.0 must reproduce the fixed-residual block exactly.
    T.load_param_vector(phen, pc, base)
    with torch.no_grad():
        for b in phen.blocks:
            b.res_attn.fill_(0.0)
            b.res_ffn.fill_(0.0)
    phen.eval()
    with torch.no_grad():
        out_mix = phen(T._ep_on_device(eps, cpu))
    cfg2 = T.Config(phenotype="pure_attn", attn_residual_mix=False,
                    grid_size=15, attn_dim=16, attn_heads=4, attn_layers=2)
    phen2 = T.build_phenotype(cfg2)
    src = dict(phen.named_parameters())
    with torch.no_grad():
        for n, p in phen2.named_parameters():
            p.copy_(src[n])          # names align 1:1 (res_* simply absent)
    phen2.eval()
    with torch.no_grad():
        out_fix = phen2(T._ep_on_device(eps, cpu))
    err = float((out_mix - out_fix).abs().max())
    check("res identity: sigmoid-centre residual reproduces fixed residual",
          err < 1e-5, f"max abs diff {err:.2e}")

    # --- 6. regression: legacy kqv unchanged -----------------------------
    cfg3 = T.Config(phenotype="pure_attn", attn_residual_mix=False,
                    grid_size=15, attn_dim=16, attn_heads=4, attn_layers=2,
                    cppn_num_outputs=4)
    phen3 = T.build_phenotype(cfg3)
    pc3 = T.build_param_coords(phen3, 5, cpu, schema="kqv")
    check("regression: kqv path has no channel map (name dispatch)",
          pc3.channels is None and pc3.resmix is None and pc3.shift_mask is None)
    ax0 = sorted({round(float(pc3.coords[i, 0]), 6) for i in range(pc3.flat_size)})
    check("regression: kqv codes still {0, 1/3, 2/3, 1}",
          ax0 == [0.0, round(1 / 3, 6), round(2 / 3, 6), 1.0], str(ax0))

    # --- shift mask actually freezes role/depth under task shift ----------
    shift = torch.tensor([[1.0, 1.0, 1.0, 1.0, 1.0]])
    sub_shift = T.dynamic_substrate(pc.coords, shift, 0.25,
                                    shift_mask=pc.shift_mask)
    same_role = torch.allclose(sub_shift[:, 0], pc.coords[:, 0])
    same_depth = torch.allclose(sub_shift[:, 1], pc.coords[:, 1])
    moved = not torch.allclose(sub_shift[:, 2], pc.coords[:, 2])
    check("task shift cannot move role/depth axes", same_role and same_depth and moved)

    print(f"\n{sum(PASS)}/{len(PASS)} checks passed")
    return 0 if all(PASS) else 1


if __name__ == "__main__":
    sys.exit(main())
