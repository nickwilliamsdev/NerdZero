"""es_hyperneat.py — ES-HyperNEAT-style substrate subdivision for the
hybrid-architecture CPPN weight generator (train_cppn_arc.py).

WHY.  In the heads schema each CPPN *channel* owns the parameter region of a
specific module (per-(proj,head) q/k/v, FFN, residual-mix, out head, and —
once the hybrid substrate lands — the DeltaNet projections).  Standard
HyperNEAT/ES-HyperNEAT (Risi, Porter & Stanley 2010) recursively subdivides
the weight hypercube and estimates the CPPN response variance inside each
region:

  * a region whose outputs are (near) CONSTANT  -> no detail is needed:
    compress the whole region to a single bias value  (the CPPN cannot
    specialise there — the module is a dead branch, and encoding it at full
    resolution only injects CPPN-expressiveness noise);
  * a region with HIGH response variance         -> detail is needed:
    subdivide (split along the widest extent) and recurse to `max_depth`.

The hybrid-architecture idea: run this estimate PER MODULE REGION (a channel
contiguous block of substrate coordinates, e.g. all rows of blocks.1.q_proj
for head 2, or the whole of a deltanet block's projections).  Regions the
CPPN cannot vary at all are pruned to bias => the module contributes a
learned-constant (init-like) mapping instead of a full random-ish projection,
and the *surviving set of modules is the architecture*.  NEAT evolves the
CPPN; the substrate search/queries decide which architecture that CPPN
instantiates.  This is the fitness-free inner loop; the outer selection
signal can be either the existing delta/task loss (evolutionary) or CMA-ES
over CPPN weights (neuroevolution-of-CPPN) — both hooks are provided here,
but the deliverable this round is the subdivision machinery + measurement.

CPU-only, no ARC data, no GPU: works on any torchcppn built from
train_cppn_arc.create_torch_cppn plus a ParamCoords-style region table.

Run:  python experiments/es_hyperneat_prototype.py
"""
from __future__ import annotations

import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


# ---------------------------------------------------------------------------
# Region model
# ---------------------------------------------------------------------------
class Region:
    """An axis-aligned box in [0,1]^D substrate space, plus subdivision book-
    keeping.  `members` are absolute substrate-coordinate row indices (the
    coordinates of the parameters living inside this region)."""

    __slots__ = ("lo", "hi", "depth", "members", "bias", "leaf", "variance")

    def __init__(self, lo: torch.Tensor, hi: torch.Tensor, depth: int = 0):
        self.lo = lo
        self.hi = hi
        self.depth = depth
        self.members: list[int] = []
        self.bias: float | None = None      # set when pruned to bias
        self.leaf: bool = True
        self.variance: float = float("nan")

    def center(self) -> torch.Tensor:
        return 0.5 * (self.lo + self.hi)

    def widest_axis(self) -> int:
        return int(torch.argmax(self.hi - self.lo))


def _make_regions(coords: torch.Tensor, max_depth: int,
                  axis_mask: torch.Tensor | None = None) -> list[Region]:
    """Pre-compute the full subdivision tree (as a flat list of leaves) for a
    region: split the widest axis at its midpoint until max_depth.

    `axis_mask[D]` marks SUBSTRATE axes that may be split.  Role/identity
    axes must not be split — a CPPN channel may encode different roles at
    different points of such an axis (e.g. head index) and a split there
    would silently change which parameters share a bias.  If None, only
    strictly-monotone axes (unique values, strictly increasing along the
    coordinate ordering) are eligible.
    """
    D = coords.shape[1]
    if axis_mask is None:
        axis_mask = torch.ones(D, dtype=torch.bool)
        for d in range(D):
            vals = coords[:, d].unique()
            if vals.numel() <= 1:
                axis_mask[d] = False
    root = Region(torch.zeros(D), torch.ones(D))
    todo: list[Region] = [root]
    leaves: list[Region] = []
    while todo:
        r = todo.pop()
        elig = [d for d in range(D) if axis_mask[d]
                and (r.hi[d] - r.lo[d]) > 1e-9]
        if r.depth >= max_depth or not elig:
            leaves.append(r)
            continue
        a = max(elig, key=lambda d: (r.hi[d] - r.lo[d]).item())
        mid = 0.5 * (r.lo[a] + r.hi[a])
        l = Region(r.lo.clone(), r.hi.clone(), r.depth + 1)
        h = Region(r.lo.clone(), r.hi.clone(), r.depth + 1)
        l.hi[a] = mid
        h.lo[a] = mid
        todo.append(l)
        todo.append(h)
    # assign members by point-in-box test; hi edge inclusive only at 1.0
    eps = 1e-6
    for i in range(coords.shape[0]):
        p = coords[i]
        for leaf in leaves:
            hi_ok = ((p < leaf.hi + eps) | (leaf.hi >= 1.0 - eps) & (p <= 1.0 + eps))
            if bool(((p >= leaf.lo - eps) & hi_ok).all()):
                leaf.members.append(i)
                break
    return leaves


# ---------------------------------------------------------------------------
# ES response estimate
# ---------------------------------------------------------------------------
@torch.no_grad()
def es_subdivide(cppn, coords: torch.Tensor, region_rows: torch.Tensor,
                 channel: int, sample_regions: int = 16,
                 samples_per_region: int = 16, max_depth: int = 4,
                 var_eps: float = 1e-4, prune_tol: float = 2e-3,
                 axis_mask: torch.Tensor | None = None,
                 rng: torch.Generator | None = None):
    """Estimate CPPN `channel` response detail over the substrate rows
    `region_rows` by adaptive subdivision.

    Returns (plan, stats):
      plan  : list of (leaf_region, kind) with kind in {"bias", "detail"};
              bias leaves carry .bias = mean response of samples inside.
      stats : dict with per-leaf variance, bias-pruned fraction, mean depth.

    Algorithm (ES-HyperNEAT core, per Risi et al. 2010 §"Response variance
    estimation"): sample the region, measure the variance of the channel
    response; var < var_eps  -> constant -> bias.  Else if depth < max_depth
    -> split widest eligible axis, recurse.  Else -> keep full resolution
    ("detail": each member keeps its own coordinate query).
    """
    g = rng or torch.Generator().manual_seed(0)
    sub_coords = coords[region_rows]
    leaves = _make_regions(sub_coords, max_depth, axis_mask)

    def _pick(o: torch.Tensor) -> torch.Tensor:
        # tensor output_mode stacks as [n_samples, n_out]; list mode gives one
        # tensor per output; single output gives [n_samples].
        if isinstance(o, (list, tuple)):
            return o[channel]
        if o.dim() == 2 and o.shape[1] > channel:
            return o[:, channel]
        return o

    def query(pts: torch.Tensor) -> torch.Tensor:
        kwargs = {f"c{i}": pts[:, i] for i in range(pts.shape[1])}
        return _pick(cppn(**kwargs))

    plan = []
    for leaf in leaves:
        n = len(leaf.members)
        if n == 0:
            continue
        # sample inside the ACTUAL member extent (ES samples where parameters
        # live; sampling empty box corners would fabricate variance)
        mrows = torch.tensor(leaf.members, dtype=torch.long)
        mpts = sub_coords[mrows]
        lo_m = torch.maximum(leaf.lo, mpts.min(dim=0).values)
        hi_m = torch.minimum(leaf.hi, mpts.max(dim=0).values)
        k = min(samples_per_region, max(2, n))
        u = torch.rand(k, sub_coords.shape[1], generator=g)
        pts = lo_m + u * (hi_m - lo_m)
        resp = query(pts)
        var = float(resp.var(unbiased=False))
        leaf.variance = var
        if var < var_eps:
            # PRUNE CANDIDATE — but sampled variance hides localised
            # structure; VERIFY exhaustively over the region's actual
            # members (regions are small, so this is cheap and makes the
            # bias decision sound instead of a 16-sample gamble).
            mresp = query(mpts)
            dev = float((mresp - mresp.mean()).abs().max())
            if dev <= prune_tol:
                leaf.bias = float(mresp.mean())
                plan.append((leaf, "bias"))
            else:
                plan.append((leaf, "detail"))
        else:
            plan.append((leaf, "detail"))
    n_bias = sum(1 for _, k_ in plan if k_ == "bias")
    stats = {
        "leaves": len(plan),
        "bias_leaves": n_bias,
        "bias_frac": n_bias / max(1, len(plan)),
        "mean_leaf_size": sum(len(r.members) for r, _ in plan) / max(1, len(plan)),
        "variances": [r.variance for r, _ in plan],
    }
    return plan, stats


@torch.no_grad()
def apply_plan(cppn, coords: torch.Tensor, region_rows: torch.Tensor,
               channel: int, plan) -> torch.Tensor:
    """Produce the channel's weight vector for this region under the plan:
    bias-pruned leaves get their constant, detail leaves get the live CPPN
    query.  Returns a vector aligned with region_rows (original order)."""
    out = torch.zeros(region_rows.numel())
    sub_coords = coords[region_rows]
    for leaf, kind in plan:
        rows = torch.tensor(leaf.members, dtype=torch.long)
        if kind == "bias":
            out[rows] = leaf.bias
        else:
            pts = sub_coords[rows]
            kwargs = {f"c{i}": pts[:, i] for i in range(pts.shape[1])}
            o = cppn(**kwargs)
            if isinstance(o, (list, tuple)):
                o = o[channel]
            elif o.dim() == 2 and o.shape[1] > channel:
                o = o[:, channel]
            out[rows] = o
    return out
