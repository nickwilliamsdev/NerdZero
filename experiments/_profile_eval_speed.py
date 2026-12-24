"""Read-only profile of the eval hot path: how big is the phenotype actually
being SGD-adapted, and what is the per-step token sequence length?  No code is
changed; this just measures where the eval time goes."""
import os
import sys

sys.path.insert(0, os.path.abspath("."))
import torch  # noqa: E402
import train_cppn_arc as T  # noqa: E402

GRID = 30
cfg = T.Config(phenotype="gated", channels=8, attn_dim=48, attn_heads=4,
               attn_layers=2, grid_size=GRID, pop_size=16, n_eval=12,
               seed=0, cppn_num_hidden=96, gated_branches=3,
               eval_sgd_steps=300, sgd_lr=0.1,
               in_context_optimizer="adam", adam_lr=0.01)

phen = T.build_phenotype(cfg)
n_params = sum(p.numel() for p in phen.parameters())
print(f"phenotype: ArcGatedPhenotype  d={cfg.attn_dim} heads={cfg.attn_heads} "
      f"layers={cfg.attn_layers} branches={cfg.gated_branches}")
print(f"  trainable params = {n_params:,}  (~{n_params*4/1024:.0f} KB fp32)")

# Per-branch breakdown.
for name, mod in [("embed", phen.embed), ("deltanet", phen.deltanet),
                  ("encoder(attn)", phen.encoder), ("conv_stem", phen.conv_stem),
                  ("head_dn", phen.head_dn), ("head_attn", phen.head_attn)]:
    if isinstance(mod, torch.nn.Parameter):
        n = int(mod.numel())
    else:
        n = sum(p.numel() for p in mod.parameters())
    print(f"    {name:<14} {n:>9,}")

# Sequence length for a typical challenge episode: demos (all train pairs) +
# query.  Build a synthetic episode with 4 demos of mixed sizes to see L.
import numpy as np  # noqa: E402


def mkgrid(h, w, seed=0):
    rng = np.random.RandomState(seed)
    return rng.randint(0, 10, size=(h, w))


# Use the real episode builder on a real task to get a realistic L.
import arckit  # noqa: E402
train_ds, test_ds = arckit.load_data(version="arcagi2")
store = T.ARCStore(grid_size=GRID, tasks=[], eligible=[])
import random  # noqa: E402
rng = random.Random(0)
Ls = []
for t in list(test_ds.tasks)[:20]:
    if not list(getattr(t, "test", [])):
        continue
    try:
        ep = store.make_challenge_episode(t, rng)
    except Exception:
        continue
    seq = T.episode_to_sequence(ep, torch.device("cpu"))
    Ls.append((str(t.id)[:8], ep.n_demos, len(seq.tokens)))

print(f"\nsequence length L (demo tokens + query) over first tasks with test:")
for tid, nd, L in Ls[:12]:
    print(f"    {tid}  n_demos={nd}  L={L}")
if Ls:
    avgL = float(np.mean([L for _, _, L in Ls]))
    print(f"  avg L = {avgL:.0f}  (attention is O(L^2) per layer)")
else:
    avgL = 0.0
    print("  (no tasks with test pairs found)")

# Where the time goes: count the ops per Adam step.
print("\nper Adam step (x300):")
print("  - 1 forward through ALL 3 branches (deltanet O(L*d), attn O(L^2*d), conv)")
print("  - 1 backward (≈2x forward)")
print("  - episode_accuracy() re-runs a FULL eval forward at each read step")
print("  - adapt_curve also stores a full [S,S] pred grid at each read step")
print(f"  => ~300 * (fwd+bwd) + 2 extra eval forwards, each on L~{avgL:.0f} tokens")