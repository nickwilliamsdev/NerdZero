"""
train_cppn_arc.py

CPPN -> phenotype (few-shot ARC solver) -> weight-delta meta-training.

Outer loop (NEAT, structural evolution) evolves a *CPPN genome*.  Each genome's
CPPN is a HyperNEAT-style weight generator: queried at 2-D coordinate points it
emits the flat parameter vector of a small phenotype network (a tiny conv net by
default; the architecture is swappable for deltanet/srwm/attention later).

Per-genome fitness pipeline:

    1. Encode:  W_init = cppn(coords)                # phenotype params, grad -> cppn
    2. Adapt:   SGD the phenotype on one ARC task so it predicts the query output
                from the demo (input,output) pairs + the query input grid.
    3. Delta:   L = || W_after - W_init ||^2          # "how much adaptation was needed"
    4. Meta:    backprop L through W_init into the CPPN params and take a CPPN step.

    Repeat 1-4 for `cppn_iters` on the shared SGD task.  A CPPN that produces
    initialisations which need little SGD adaptation (small delta) is rewarded.

    5. Eval:    on a shared random sample of `n_eval` tasks, re-encode the now
                trained CPPN, adapt a little, and score prediction accuracy.
                Mean accuracy is the genome's fitness.

The SGD task and the eval task sample are identical for every member of the
population within a generation (fair comparison).

This is intentionally a compact, end-to-end scaffold to validate the idea; grid
size, phenotype architecture, and population size are all kept small so a full
generation runs in seconds-to-minutes on a single GPU.

Usage:
    python train_cppn_arc.py --smoke            # tiny 1-2 gen smoke test
    python train_cppn_arc.py --generations 20   # real (small) run
"""

from __future__ import annotations

import os

# Fork-safety: cap BLAS/OpenMP threads BEFORE importing torch.  torch reads
# these at import and spawns thread pools; a parent with live OpenMP thread
# pools can deadlock forked children.  With parallel_workers > 1 each worker
# runs its own small computation, so 1 thread per process is correct.  Serial
# mode is unaffected in practice (single genome at a time; torch ops on small
# tensors are latency-bound, not thread-bound).
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import math
import os
import random
import re
import sys
import textwrap
import tempfile
import time
from dataclasses import dataclass, field
from collections import OrderedDict
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Path setup: make the local PyTorch-NEAT checkout importable (it is a sibling
# of this project directory).
# ---------------------------------------------------------------------------
_PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
_PYTORCH_NEAT_DIR = os.path.join(_PROJECT_DIR, "PyTorch-NEAT")
if _PYTORCH_NEAT_DIR not in sys.path:
    sys.path.insert(0, _PYTORCH_NEAT_DIR)

import neat  # type: ignore
from pytorch_neat.cppn import create_torch_cppn, TorchCPPN  # type: ignore

def _cuda_is_available() -> bool:
    """Lazily probe CUDA availability.

    `torch.cuda.is_available()` initializes the CUDA runtime.  When the
    pool workers fork AFTER the parent has touched CUDA, they inherit a
    half-initialized context and deadlock ("Cannot re-initialize CUDA in
    forked subprocess").  The parent must stay CUDA-free until the workers
    fork, so this probe is deferred to first use (i.e. inside workers, or
    in the serial path where it is legal).
    """
    return torch.cuda.is_available()


# Resolved lazily on first resolve_device() call; never at import time.
_DEVICE: Optional[torch.device] = None


def _get_device() -> torch.device:
    global _DEVICE
    if _DEVICE is None:
        _DEVICE = torch.device("cuda" if _cuda_is_available() else "cpu")
    return _DEVICE


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass
class Config:
    # ARC / grid
    grid_size: int = 15          # pads/normalises all grids to S x S
    max_demos: int = 3           # max (input,output) demo pairs per episode
    in_channels: int = 1         # normalised single channel (value/9)
    out_channels: int = 10       # one-hot of the 10 ARC colours

    # Phenotype (the network the CPPN encodes) -- keep it small
    phenotype: str = "attn"       # "conv" | "attn" | "deltanet" | "pure_attn" | "cmm"
    channels: int = 8            # hidden channels of the conv phenotype
    attn_dim: int = 48           # sequence-model hidden dim
    attn_heads: int = 4          # attention heads
    attn_layers: int = 4         # attention layers

    # CMM phenotype ('cmm'): recurrent memory core (see ArcCMMPhenotype)
    cmm_dim: int = 32            # memory width D (must be divisible by cmm_heads)
    cmm_mem: int = 8             # STM shift-register slots M
    cmm_ltm: int = 4             # persistent long-term memory slots L
    cmm_heads: int = 4           # heads in the memory-updater attention

    # Meta-training (weight-delta) hyperparameters
    cppn_iters: int = 6          # inner CPPN update iterations on the SGD task
    sgd_steps: int = 12          # phenotype SGD steps per inner iteration
    sgd_lr: float = 5e-2         # phenotype SGD learning rate
    cppn_lr: float = 5e-3        # CPPN (meta) learning rate

    # Evaluation / fitness
    n_eval: int = 6              # number of eval tasks (5-10 as requested)
    eval_sgd_steps: int = 6      # little adaptation before scoring on eval tasks
    fitness: str = "mean"        # aggregate of per-task eval accuracies:
                                 #   "mean"    -- mean cell accuracy (established protocol)
                                 #   "trimmed" -- mean of the middle n_eval-2 tasks.
                                 #     Offline analysis (experiments/_fitness_analysis.py):
                                 #     under 12-task draws from the scored 120, the two
                                 #     best genomes swap NEAT ranking in 12.3% of draws
                                 #     with mean, only 4.5% with trimmed -- the single
                                 #     worst eval task dominates selection otherwise.

    # NEAT outer loop
    pop_size: int = 12           # small population (intensive fitness fn)
    parallel_workers: int = 1    # genomes evaluated concurrently per generation
                                 #   (neat.ParallelEvaluator, multiprocessing).
                                 #   1 = sequential (established protocol; bit-exact
                                 #   against prior runs).  >1 changes nothing about
                                 #   selection dynamics -- per-generation task/eval
                                 #   sampling stays in the parent -- but each worker
                                 #   holds its own phenotype + episodes in RAM and
                                 #   they contend for the GPU; keep workers <= pop_size
                                 #   and respect the run's RAM gate.
    cppn_num_hidden: int = 14    # small CPPN
    cppn_num_outputs: int = 1    # CPPN output channels; 4 for pure_attn (k, q, v, rest)
    generations: int = 20

    # Dynamic substrate: condition the CPPN query substrate on the input grid
    dynamic_substrate: bool = True   # False -> fixed abstract substrate (original)
    substrate_dim: int = 5           # CPPN coordinate dimensionality (5D: layer-aware)
    substrate_radius: float = 0.25   # half-size of the per-task substrate shift window
    coord_schema: str = "auto"     # "auto" (>=4 layer types -> layer, else flat), "layer" (5D), "flat"
    gated_branches: int = 3         # 'gated' phenotype: 3 = dn/attn/conv (original); 4 adds a global "whole-grid" linear branch
    save_name: str = "cppn_arc_winner.pkl"   # where the winning genome is pickled
    fixed_eval: bool = False                 # sample eval tasks once, reuse every generation
    meta_loss: str = "delta"                 # "delta" (1st-order weight-delta) or "maml" (2nd-order FOMAML)
    meta_loss_weight: str = "mean"           # "mean" (per-coordinate mean) or "per_param" (equal weight per parameter tensor)
    gate_meta: str = "delta"                 # meta-signal for tiny selector tensors (gates): "delta" (default) or "task" (post-adaptation task-loss gradient)
    gate_task_scale: float = 0.5             # with gate_meta="task", blend factor s in (1-s)*delta + s*task for the gate. 1.0=full task signal (over-commits), 0.0=delta; damp to ~0.25-0.5 to keep branch choice from overfitting
    in_context_optimizer: str = "sgd"        # optimizer for in-context (inner SGD task + eval) adaptation: "sgd" (clipped, default, established protocol) or "adam" (unclipped)
    adapt_sched: str = "none"                # lr schedule over the adaptation steps: "none" (constant, established protocol), "cosine", or "linear" (both decay to 5% of peak). Added 2026-12-21 for the h144/few-step experiment.
    adam_lr: float = 1e-2                    # used when in_context_optimizer="adam"; measured best on set-13 (SGD 0.8544 -> Adam lr0.01 0.9837 for the pop16-e12-s0 genome; Adam lr0.001 is worse, 0.7604)

    # Per-layer residual mixing (pure_attn line, 2026-12-08).  When enabled,
    # each PureAttnBlock gains two scalar parameters `res_attn` / `res_ffn`
    # (one per sublayer, norm-first pre-add skips scaled by them) that the
    # CPPN encodes like any other weight -- residuals are no longer hardwired
    # to 1.0.  The encoded tanh output is mapped to [0, res_mix_range] via
    # 2*sigmoid, NOT raw tanh: a raw tanh residual can sit near 0 or flip
    # sign at arbitrary substrate points (the near-constant-init conditioning
    # trap), and evolution needs a sane range to start from.  Residual scalars
    # are tiny selector tensors (2 per layer): expect the gate's tiny-selector
    # gradient-starvation if they stay near init across tasks -- the same
    # exclude-from-delta / task-gradient fallback applies if so.
    attn_residual_mix: bool = False
    res_mix_range: float = 2.0               # residual = range * sigmoid(encoded)

    # ES-HyperNEAT encoding of the FITNESS pass (2026-12-09, experiments/
    # es_hyperneat_lib.es_encode).  When ON, the meta-training loop stays the
    # cheap dense delta loop (proven inner loop), but fitness is measured on
    # the phenotype encoded under response-variance subdivision: module
    # regions the CPPN cannot vary are pruned to a verified constant (the
    # module degenerates to a learned init), live regions keep per-point
    # CPPN weights.  NEAT therefore selects on the objective that actually
    # matters for the ES line: accuracy of the SUBDIVIDED phenotype.  This
    # closes the "fitness-free inner loop" hook left in es_hyperneat_prototype
    # pass C.  Requires the heads schema (pure_attn + attn_residual_mix).
    es_encode: bool = False
    es_max_depth: int = 4                    # subdivision depth cap
    es_var_eps: float = 1e-4                 # sampled-variance screen for bias
    es_prune_tol: float = 2e-3               # exhaustive max-dev tolerance for bias

    seed: int = 0
    device: str = "auto"
    log_every: int = 1

    def resolve_device(self) -> torch.device:
        if self.device == "auto":
            return _get_device()
        return torch.device(self.device)


def neat_config_text(num_inputs: int, num_outputs: int, num_hidden: int,
                     pop_size: int, seed: int = 0) -> str:
    """A complete NEAT (neat-python 2.x) config for the CPPN genome.

    The CPPN is a single-output network: 2 coordinate inputs (px, py) -> 1
    output (the phenotype parameter value at that coordinate).
    """
    return textwrap.dedent(f"""
    [NEAT]
    fitness_criterion = max
    fitness_threshold = 1e9
    pop_size = {pop_size}
    reset_on_extinction = False
    no_fitness_termination = True
    seed = {seed}

    [DefaultGenome]
    num_inputs = {num_inputs}
    num_outputs = {num_outputs}
    num_hidden = {num_hidden}
    feed_forward = True
    initial_connection = full_direct
    compatibility_disjoint_coefficient = 1.0
    compatibility_weight_coefficient = 0.2
    conn_add_prob = 0.40
    conn_delete_prob = 0.10
    node_add_prob = 0.30
    node_delete_prob = 0.05

    activation_default = tanh
    activation_options = tanh sigmoid identity
    activation_mutate_rate = 0.10
    aggregation_default = sum
    aggregation_options = sum
    aggregation_mutate_rate = 0.0

    bias_init_mean = 0.0
    bias_init_stdev = 0.5
    bias_replace_rate = 0.1
    bias_mutate_rate = 0.7
    bias_mutate_power = 0.5
    bias_max_value = 5.0
    bias_min_value = -5.0

    response_init_mean = 1.0
    response_init_stdev = 0.0
    response_replace_rate = 0.0
    response_mutate_rate = 0.0
    response_mutate_power = 0.0
    response_max_value = 5.0
    response_min_value = -5.0

    time_constant_init_mean = 1.0
    time_constant_init_stdev = 0.0
    time_constant_replace_rate = 0.0
    time_constant_mutate_rate = 0.0
    time_constant_mutate_power = 0.0
    time_constant_max_value = 5.0
    time_constant_min_value = -5.0

    weight_init_mean = 0.0
    weight_init_stdev = 0.5
    weight_replace_rate = 0.1
    weight_mutate_rate = 0.8
    weight_mutate_power = 0.5
    weight_max_value = 5.0
    weight_min_value = -5.0

    enabled_default = True
    enabled_mutate_rate = 0.01

    [DefaultSpeciesSet]
    compatibility_threshold = 4.5

    [DefaultStagnation]
    species_fitness_func = max
    max_stagnation = 20
    species_elitism = 2

    [DefaultReproduction]
    elitism = 2
    survival_threshold = 0.25
    """).strip() + "\n"


def build_neat_config(cfg: Config) -> neat.Config:
    with tempfile.NamedTemporaryFile("w", delete=False) as f:
        f.write(neat_config_text(cfg.substrate_dim, cfg.cppn_num_outputs,
                                 cfg.cppn_num_hidden, cfg.pop_size, cfg.seed))
        name = f.name
    return neat.Config(
        neat.DefaultGenome, neat.DefaultReproduction,
        neat.DefaultSpeciesSet, neat.DefaultStagnation, name,
    )


# ---------------------------------------------------------------------------
# Phenotype: the small network the CPPN encodes.
#
# It sees the demo (input,output) grids and the query input grid, and predicts
# the query output grid.  A conv backbone (shared weights => few parameters) is
# used by default; swap in a DeltaNet / SRWM / attention module here later --
# the only contract is a flat `parameters()` order that matches `ParamCoords`.
# ---------------------------------------------------------------------------
class ArcPhenotype(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.stem = nn.Conv2d(cfg.in_channels, cfg.channels, 3, padding=1)
        self.mid = nn.Conv2d(cfg.channels, cfg.channels, 3, padding=1)
        self.combine = nn.Conv2d(3 * cfg.channels, cfg.out_channels, 1)

    def _encode_grid(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, S, S]  ->  [B, k, S, S]
        return self.mid(self.stem(x))

    def forward(self, ep: Episode) -> torch.Tensor:
        # demo_in / demo_out: [D, C, S, S];  query_in: [C, S, S] (single query grid)
        # Returns: [1, out_channels, S, S]  (the predicted query output grid)
        demo_in, demo_out, query_in = ep.demo_in, ep.demo_out, ep.query_in
        d = demo_in.shape[0]
        qi = query_in.unsqueeze(0).expand(d, *query_in.shape)   # [D, C, S, S]
        di = self._encode_grid(demo_in)
        do = self._encode_grid(demo_out)
        qe = self._encode_grid(qi)
        x = torch.cat([di, do, qe], dim=1)          # [D, 3k, S, S]
        logits = self.combine(x)                    # [D, out_channels, S, S]
        return logits.mean(dim=0, keepdim=True)     # [1, out_channels, S, S]


def build_phenotype(cfg: Config) -> nn.Module:
    """Instantiate the phenotype of the requested architecture on `device`."""
    if cfg.phenotype == "conv":
        return ArcPhenotype(cfg).to(cfg.resolve_device())
    if cfg.phenotype == "attn":
        return ArcAttnPhenotype(cfg).to(cfg.resolve_device())
    if cfg.phenotype == "deltanet":
        return ArcDeltaNetPhenotype(cfg).to(cfg.resolve_device())
    if cfg.phenotype == "mixed":
        return ArcMixedPhenotype(cfg).to(cfg.resolve_device())
    if cfg.phenotype == "gated":
        return ArcGatedPhenotype(cfg).to(cfg.resolve_device())
    if cfg.phenotype == "pure_attn":
        return ArcPureAttnPhenotype(cfg).to(cfg.resolve_device())
    if cfg.phenotype == "cmm":
        return ArcCMMPhenotype(cfg).to(cfg.resolve_device())
    raise ValueError(f"unknown phenotype: {cfg.phenotype!r}")


# ---------------------------------------------------------------------------
# Sequence-based phenotypes (attention / DeltaNet).
#
# Grids are flattened into token sequences.  Each demo pair contributes its
# input cells (role 0) then output cells (role 1); the query input cells
# (role 2) come last.  The model reads the sequence and predicts, for each
# query cell, the 10-colour output distribution.  Every cell token is:
#
#     color_embed[color] + pos_row_embed[i] + pos_col_embed[j] + role_embed[r]
#
# where (i, j) is the cell's position within its (S x S) grid.
#
# Both sequence phenotypes accept an `Episode` and return [1, out, S, S]
# logits, exactly like the conv phenotype, so sgd_adapt / episode_accuracy /
# load_param_vector are uniform across all three architectures.  Being plain
# nn.Modules, the CPPN encodes their flat `parameters()` identically.
# ---------------------------------------------------------------------------
@dataclass
class SeqEpisode:
    """Token-level view of an Episode for the sequence phenotypes."""
    tokens: torch.Tensor        # [L] long  (colour ids, 0..9)
    row: torch.Tensor           # [L] long  (position within grid)
    col: torch.Tensor           # [L] long
    role: torch.Tensor          # [L] long  (0=demo-in, 1=demo-out, 2=query-in)
    seq_idx: torch.Tensor       # [L] long  (index within its own grid, 0..hw-1)
    query_start: int            # position of first query token
    n_query: int                # S*S
    target: torch.Tensor        # [S*S] long (query output colours)
    grid_size: int


def episode_to_sequence(ep: Episode, device) -> SeqEpisode:
    """Flatten an Episode into a token sequence, TRUNCATING each demo grid to
    its true (unpadded) size so the sequence models only process real cells.

    Order: [demo0_in][demo0_out][demo1_in][demo1_out]...[query_in].  Padded demo
    slots (shape (0,0)) are skipped.  The query-in grid is kept at full S x S so
    the returned prediction is a uniform [1, out, S, S] map.

    Memoized: this is a pure function of the episode's grid tensors + shapes,
    and the in-context adaptation loop calls forward() hundreds of times over a
    FIXED set of episodes, so rebuilding the sequence every step is pure waste
    (a Python loop + meshgrids + host->device transfers, 300x per task).  The
    cache is keyed on episode identity plus the grid shapes/device, is bounded,
    and stores detached tensors (the sequence carries no gradient path to the
    weights -- only the embedder's parameters do), so it never affects
    correctness.
    """
    key = _seq_cache_key(ep, device)
    hit = _SEQ_CACHE.get(key)
    if hit is not None:
        return hit
    seq = _episode_to_sequence_uncached(ep, device)
    _seq_cache_put(key, seq)
    return seq


_SEQ_CACHE: "OrderedDict[tuple, SeqEpisode]" = OrderedDict()
_SEQ_CACHE_MAX = 512


def _seq_cache_key(ep: Episode, device) -> tuple:
    """Identity + shape signature for an Episode (the sequence depends only on
    the grid contents, which are fixed per Episode object during adaptation)."""
    return (
        id(ep),
        ep.demo_in.shape[0],
        tuple(ep.demo_in_shape),
        tuple(ep.demo_out_shape),
        ep.query_in_shape,
        ep.demo_in.shape[-1],
        str(device),
    )


def _seq_cache_put(key: tuple, seq: SeqEpisode) -> None:
    _SEQ_CACHE[key] = seq
    while len(_SEQ_CACHE) > _SEQ_CACHE_MAX:
        _SEQ_CACHE.popitem(last=False)


def clear_seq_cache() -> None:
    """Drop all memoized sequences (call between tasks if memory is a concern)."""
    _SEQ_CACHE.clear()


def _episode_to_sequence_uncached(ep: Episode, device) -> SeqEpisode:
    s = ep.demo_in.shape[-1]                    # == grid_size
    n_demo = ep.demo_in.shape[0]
    tokens, rows, cols, roles, seqs = [], [], [], [], []

    def append(grid, shape, role):
        h, w = shape
        if h <= 0 or w <= 0:
            return
        col_idx = (grid[:h, :w] * 9.0).round().long().reshape(-1)
        r, c = torch.meshgrid(
            torch.arange(h, dtype=torch.long),
            torch.arange(w, dtype=torch.long), indexing="ij")
        tokens.append(col_idx)
        rows.append(r.reshape(-1))
        cols.append(c.reshape(-1))
        roles.append(torch.full((h * w,), role, dtype=torch.long))
        seqs.append(torch.arange(h * w, dtype=torch.long))   # index within this grid

    for d in range(n_demo):
        append(ep.demo_in[d].squeeze(0), ep.demo_in_shape[d], 0)
        append(ep.demo_out[d].squeeze(0), ep.demo_out_shape[d], 1)
    # query-in stays full S x S so the prediction is a uniform S x S map
    append(ep.query_in.squeeze(0), (s, s), 2)

    query_start = sum(t.numel() for t in tokens[:-1])
    target = (ep.target.squeeze(0) * 9.0).round().long().reshape(-1)

    return SeqEpisode(
        tokens=torch.cat(tokens, 0).to(device),
        row=torch.cat(rows, 0).to(device),
        col=torch.cat(cols, 0).to(device),
        role=torch.cat(roles, 0).to(device),
        seq_idx=torch.cat(seqs, 0).to(device),
        query_start=query_start,
        n_query=s * s,
        target=target.to(device),
        grid_size=s,
    )


class CellEmbedder(nn.Module):
    """color + 2-D position + role (+ optional sequence position) -> hidden token.

    The per-grid sequence position (normalised to [0,1]) is added through a small
    linear layer so sequence models can attend by relative cell order.
    """
    def __init__(self, cfg: Config):
        super().__init__()
        d = cfg.attn_dim
        self.color = nn.Embedding(cfg.out_channels, d)
        self.pos_row = nn.Embedding(cfg.grid_size, d)
        self.pos_col = nn.Embedding(cfg.grid_size, d)
        self.role = nn.Embedding(3, d)
        self.seq = nn.Linear(1, d)

    def forward(self, tokens, row, col, role, seq_frac=None) -> torch.Tensor:
        x = (
            self.color(tokens) + self.pos_row(row) +
            self.pos_col(col) + self.role(role)
        )
        if seq_frac is not None:
            x = x + self.seq(seq_frac.to(x.dtype).unsqueeze(-1))
        return x


class ArcAttnPhenotype(nn.Module):
    """Few-shot ARC solver: self-attention over the cell-token sequence.

    Reads demo (in/out) and query-in cells, predicts query output colours.
    """
    def __init__(self, cfg: Config):
        super().__init__()
        d, H, L = cfg.attn_dim, cfg.attn_heads, cfg.attn_layers
        self.embed = CellEmbedder(cfg)
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=H, dim_feedforward=4 * d,
            dropout=0.0, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=L)
        self.head = nn.Linear(d, cfg.out_channels)
        self.out_channels = cfg.out_channels
        self.grid_size = cfg.grid_size

    def forward(self, ep: Episode) -> torch.Tensor:
        seq = episode_to_sequence(ep, self.head.weight.device)
        s = seq.grid_size
        seq_frac = (seq.seq_idx.float() / max(1, s * s - 1))
        x = self.embed(seq.tokens, seq.row, seq.col, seq.role,
                       seq_frac).unsqueeze(0)      # [1,L,d]
        h = self.encoder(x)                                   # [1,L,d]
        q = h[0, seq.query_start:seq.query_start + seq.n_query]  # [Q,d]
        logits = self.head(q)                                 # [Q, out]
        return logits.reshape(1, self.out_channels, s, s)


class PureAttnBlock(nn.Module):
    """One plain multi-head self-attention block with SEPARATE key/query/value
    projections (q, k, v each get their own nn.Linear instead of one fused
    in_proj) -- so a 3-output CPPN can encode the three projection weight
    matrices independently, one output channel per K/Q/V.

    The FFN part and head biases still come from CPPN output channel 3
    ("rest"), so exactly three CPPN outputs carry the k/q/v weight matrices.

    With ``residual_mix=True`` (attn_residual_mix), each of the two norm-first
    pre-add skips gets a CPPN-encoded scalar gate:
        x = x + res_attn * out_proj(a)
        x = x + res_ffn  * ff2(gelu(ff1(ln2(x))))
    The scalars are raw encoded values here; `encode()` maps them to
    [0, res_mix_range] via res_mix_range * sigmoid (never raw tanh -- see the
    Config comment).  res_mix_names() returns exactly the parameter names that
    carry that mapping so the substrate/encode dispatch can own them.
    """
    def __init__(self, d: int, H: int, residual_mix: bool = False,
                 res_mix_range: float = 2.0):
        super().__init__()
        assert d % H == 0
        self.d = d
        self.H = H
        self.head_dim = d // H
        self.k_proj = nn.Linear(d, d, bias=False)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.out_proj = nn.Linear(d, d)
        self.ff1 = nn.Linear(d, 4 * d)
        self.ff2 = nn.Linear(4 * d, d)
        self.ln1 = nn.LayerNorm(d)
        self.ln2 = nn.LayerNorm(d)
        self.residual_mix = residual_mix
        self.res_mix_range = res_mix_range
        if residual_mix:
            # init 0 -> sigmoid(0)=0.5 -> effective residual = range/2 = 1.0,
            # i.e. identity-equivalent to the fixed residual-1.0 block at init.
            self.res_attn = nn.Parameter(torch.zeros(1))
            self.res_ffn = nn.Parameter(torch.zeros(1))

    def res_mix_names(self):
        """Names of this block's residual-scalar params (empty if disabled)."""
        if not self.residual_mix:
            return ()
        return ("res_attn", "res_ffn")

    def _mix(self, raw: torch.Tensor) -> torch.Tensor:
        return self.res_mix_range * torch.sigmoid(raw)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [1, L, d]
        b, l, d = x.shape
        H, hd = self.H, self.head_dim
        q = self.q_proj(self.ln1(x)).view(b, l, H, hd).transpose(1, 2)
        k = self.k_proj(self.ln1(x)).view(b, l, H, hd).transpose(1, 2)
        v = self.v_proj(self.ln1(x)).view(b, l, H, hd).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v)
        a = a.transpose(1, 2).reshape(b, l, d)
        if self.residual_mix:
            x = x + self._mix(self.res_attn) * self.out_proj(a)
            x = x + self._mix(self.res_ffn) * self.ff2(F.gelu(self.ff1(self.ln2(x))))
        else:
            x = x + self.out_proj(a)
            x = x + self.ff2(F.gelu(self.ff1(self.ln2(x))))
        return x


class ArcPureAttnPhenotype(nn.Module):
    """Few-shot ARC solver: pure attention only (no conv, no DeltaNet).

    A stack of plain multi-head attention layers over the cell-token sequence
    plus a colour head.  Every layer exposes separate k_proj / q_proj /
    v_proj matrices; with `cppn_num_outputs=4` the CPPN emits a 4-channel
    output per substrate point -- channel 0 = key weights, 1 = query weights,
    2 = value weights, 3 = everything else (embeddings, FFN, norms, head,
    biases) -- so the HyperNEAT generator specialises its response surface
    for each of the three attention projections independently of the rest of
    the network.
    """
    def __init__(self, cfg: Config):
        super().__init__()
        d, H, L = cfg.attn_dim, cfg.attn_heads, cfg.attn_layers
        self.embed = CellEmbedder(cfg)
        self.blocks = nn.ModuleList([
            PureAttnBlock(d, H, residual_mix=cfg.attn_residual_mix,
                          res_mix_range=cfg.res_mix_range)
            for _ in range(L)])
        self.head = nn.Linear(d, cfg.out_channels)
        self.out_channels = cfg.out_channels
        self.grid_size = cfg.grid_size

    def forward(self, ep: Episode) -> torch.Tensor:
        seq = episode_to_sequence(ep, self.head.weight.device)
        s = seq.grid_size
        seq_frac = (seq.seq_idx.float() / max(1, s * s - 1))
        x = self.embed(seq.tokens, seq.row, seq.col, seq.role,
                       seq_frac).unsqueeze(0)        # [1,L,d]
        for blk in self.blocks:
            x = blk(x)
        q = x[0, seq.query_start:seq.query_start + seq.n_query]   # [Q,d]
        logits = self.head(q)                                    # [Q, out]
        return logits.reshape(1, self.out_channels, s, s)


# ---------------------------------------------------------------------------
# CMM phenotype -- port of the Continuous Memory Machine (SakanaAI,
# arXiv 2610.07907) from dgx-trader/scripts/cmm_fast.py, adapted from a
# continuous-feature daily scorer to the ARC few-shot solver.
#
# Same four-part core as the trading version:
#   SynapseMLP     -- per-step input model (token embedding + previous
#                     neuron-level state z) -> a new memory "write" vector
#   shift register -- M-slot short-term memory (STM), newest write at the end
#   MemoryUpdater  -- one norm-first Transformer block run over
#                     [sink | LTM | STM]; updates the L persistent long-term
#                     memory slots and returns refreshed STM states
#   NLM            -- neuron-level model: per-STM-slot GLU gates over the
#                     refreshed window -> state vector z
#   Synchronizer   -- exponentially-decayed pair-product statistics of z,
#                     RMS-normalised -> summary
# The trading version scores day t with a scalar head; here the summary feeds
# a 10-way colour head so every sequence position predicts a cell colour and
# the query-position logits form the answer grid, exactly like the other
# sequence phenotypes (attn / pure_attn / deltanet).  The model is still
# recurrent -- each step's prediction sees only info through that step --
# which is the property CMM adds over the (stateless per-window) baselines.
#
# Being a plain nn.Module, the CPPN encodes all of its weights through the
# existing flat-parameter machinery, like every other phenotype.
# ---------------------------------------------------------------------------
class CmmSynapseMLP(nn.Module):
    def __init__(self, d_in: int, d_model: int):
        super().__init__()
        self.l1 = nn.Linear(d_in, d_model, bias=True)
        self.l2 = nn.Linear(d_model, d_model, bias=True)
        self.ln = nn.LayerNorm(d_model)

    def forward(self, x):
        return self.ln(self.l2(torch.tanh(self.l1(x))))


class CmmMemBlock(nn.Module):
    """Norm-first multi-head attention + SwiGLU-style FFN over memory slots."""
    def __init__(self, D: int, H: int):
        super().__init__()
        self.H, self.d_h, self.scale = H, D // H, (D // H) ** -0.5
        self.attn_norm = nn.LayerNorm(D)
        self.ffn_norm = nn.LayerNorm(D)
        self.q = nn.Linear(D, D, bias=False)
        self.k = nn.Linear(D, D, bias=False)
        self.v = nn.Linear(D, D, bias=False)
        self.out = nn.Linear(D, D, bias=False)
        self.f1 = nn.Linear(D, D, bias=False)
        self.f2 = nn.Linear(D, D, bias=False)

    def forward(self, x, pe):
        B, S, D = x.shape
        normed = self.attn_norm(x)
        npe = normed + pe
        q = self.q(npe).view(B, S, self.H, self.d_h).transpose(1, 2)
        k = self.k(npe).view(B, S, self.H, self.d_h).transpose(1, 2)
        v = self.v(normed).view(B, S, self.H, self.d_h).transpose(1, 2)
        v[:, :, 0, :] = 0            # sink token contributes nothing as a value
        attn = (q @ k.transpose(-2, -1) * self.scale).softmax(-1)
        x = x + self.out((attn @ v).transpose(1, 2).reshape(B, S, D))
        return x + self.f2(F.silu(self.f1(self.ffn_norm(x))))


class CmmMemoryUpdater(nn.Module):
    def __init__(self, D: int, L: int, M: int, H: int):
        super().__init__()
        self.L = L
        self.sink = nn.Parameter(torch.zeros(1, 1, D))
        self.pos = nn.Parameter(torch.zeros(1, 1 + L + M, D))
        self.block = CmmMemBlock(D, H)
        self.ltm_norm = nn.LayerNorm(D)

    def forward(self, stm_t, ltm):
        B = stm_t.shape[0]
        x = torch.cat([self.sink.expand(B, -1, -1), ltm, stm_t], 1)
        x = self.block(x, self.pos)
        ltm = self.ltm_norm(x[:, 1:1 + self.L])
        return x[:, 1 + self.L:], ltm


class CmmNLM(nn.Module):
    """SuperLinear + GLU + LayerNorm over the refreshed STM window."""
    def __init__(self, M: int, D: int):
        super().__init__()
        self.w = nn.Parameter(torch.empty(M, 2, D))
        self.glu = nn.GLU(-1)
        self.ln = nn.LayerNorm(D)

    def forward(self, stm):                      # (B, D, M) -> (B, D)
        x = torch.einsum("BDM,MHD->BDH", stm, self.w)
        return self.ln(self.glu(x).squeeze(-1))


class CmmSynchronizer(nn.Module):
    def __init__(self, D: int, seed: int = 0):
        super().__init__()
        idx = np.random.default_rng(seed).choice(D * D, size=D, replace=False)
        idx.sort()
        self.register_buffer("idxL", torch.tensor(idx // D, dtype=torch.long))
        self.register_buffer("idxR", torch.tensor(idx % D, dtype=torch.long))
        self.r_raw = nn.Parameter(torch.zeros(D))
        self.rmsn = nn.RMSNorm(D)

    def forward(self, z, alpha, beta):
        zz = z[:, self.idxL] * z[:, self.idxR]
        e = torch.exp(-15.0 * torch.sigmoid(self.r_raw))
        alpha = e * alpha + zz
        beta = e * beta + 1.0
        return self.rmsn(alpha / (beta + 1e-8)), alpha, beta


class ArcCMMPhenotype(nn.Module):
    """Few-shot ARC solver: the recurrent CMM core over the cell-token sequence.

    Each step embeds the current cell token (CellEmbedder, shared input model
    with the sequence baselines), concatenates the previous neuron-level
    state z, and runs one CMM update.  The Synchronizer summary of the
    running state is mapped to the 10 colour logits at every position;
    query-position logits form the answer grid.
    """
    def __init__(self, cfg: Config):
        super().__init__()
        d = cfg.attn_dim
        D, M, L, H = cfg.cmm_dim, cfg.cmm_mem, cfg.cmm_ltm, cfg.cmm_heads
        assert D % H == 0, "cmm_dim must be divisible by cmm_heads"
        self.D, self.M, self.L = D, M, L
        self.embed = CellEmbedder(cfg)
        self.syn = CmmSynapseMLP(d + D, D)
        self.upd = CmmMemoryUpdater(D, L, M, H)
        self.ltm0 = nn.Parameter(torch.zeros(L, D))
        self.nlm = CmmNLM(M, D)
        self.sync = CmmSynchronizer(D, seed=cfg.seed)
        self.head = nn.Linear(D, cfg.out_channels)
        self.out_channels = cfg.out_channels
        self.grid_size = cfg.grid_size

    def forward(self, ep: Episode) -> torch.Tensor:
        device = self.head.weight.device
        seq = episode_to_sequence(ep, device)
        s = seq.grid_size
        seq_frac = (seq.seq_idx.float() / max(1, s * s - 1))
        x = self.embed(seq.tokens, seq.row, seq.col, seq.role,
                       seq_frac).unsqueeze(0)                 # [1,T,d]
        B, T, _ = x.shape
        D, M, L = self.D, self.M, self.L
        z = torch.zeros(B, D, device=device)
        stm = torch.zeros(B, D, M, device=device)
        ltm = self.ltm0.unsqueeze(0).expand(B, -1, -1).contiguous()
        alpha = torch.zeros(B, D, device=device)
        beta = torch.zeros_like(alpha)
        S = torch.empty(B, T, D, device=device)
        for t in range(T):
            pre = self.syn(torch.cat([x[:, t], z], -1))       # [B,D]
            stm = torch.cat([stm[:, :, 1:], pre.unsqueeze(-1)], -1)
            stm_t, ltm = self.upd(stm.transpose(1, 2), ltm)
            z = self.nlm(stm_t.transpose(1, 2))
            S[:, t], alpha, beta = self.sync(z, alpha, beta)
        q = S[0, seq.query_start:seq.query_start + seq.n_query]  # [Q,D]
        logits = self.head(q)                                     # [Q,out]
        return logits.reshape(1, self.out_channels, s, s)


class DeltaNetBlock(nn.Module):
    """A reusable DeltaNet layer that maps an embedded token sequence to
    per-position readouts.

    Takes ``x`` of shape [B, L, d] (embedded tokens) and returns [B, L, d]
    hidden states.  Each cell reads the fast-weight memory and writes an
    error-corrected key/value update:

        S_{t+1} = S_t P_t + A_t,   P_t = I - b_t k_t k_t^T,  A_t = b_t v_t k_t^T

    The affine recurrence is computed with a divide-and-conquer associative
    scan (numerically exact vs. the sequential loop).
    """
    def __init__(self, d: int):
        super().__init__()
        self.d = d
        self.q_proj = nn.Linear(d, d)
        self.k_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)
        self.beta_proj = nn.Linear(d, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, l, d = x.shape
        q = self.q_proj(x)
        # Unit-norm keys: P_t = I - b_t k_t k_t^T then has eigenvalues
        # {1 - b_t, 1} in (0, 1), so the fast-weight memory S stays bounded
        # over long sequences.  Unnormalised keys make ||k||^2 > 1 and S
        # grows exponentially (-> inf/NaN after a few hundred tokens).
        k = F.normalize(F.elu(self.k_proj(x)) + 1.0, dim=-1, eps=1e-6)
        v = self.v_proj(x)
        beta = torch.sigmoid(self.beta_proj(x))                 # [B, L, 1]
        bbeta = beta[..., None]                                 # [B, L, 1, 1]

        eye = torch.eye(d, device=x.device, dtype=x.dtype)      # [d,d]
        kk = k[:, :, None, :] * k[:, :, :, None]               # [B,L,d,d]  (k_t k_t^T)
        vk = v[:, :, :, None] * k[:, :, None, :]               # [B,L,d,d]  (v_t k_t^T)
        P = eye[None] - bbeta * kk                             # [B,L,d,d]
        A = bbeta * vk                                         # [B,L,d,d]

        # Inclusive prefix scan: B-part at position t = memory S_{t+1}.
        _, S_after = _deltanet_prefix_scan(P, A)                 # [B,L,d,d]
        return torch.einsum("btdk,btk->btd", S_after, q)         # [B,L,d]


class ArcDeltaNetPhenotype(nn.Module):
    """Few-shot ARC solver: a single DeltaNet block over the cell-token sequence.

    Each cell reads the fast-weight memory and writes an error-corrected
    key/value update.  Query cells are read out after the recurrence.
    """
    def __init__(self, cfg: Config):
        super().__init__()
        d = cfg.attn_dim
        self.embed = CellEmbedder(cfg)
        self.block = DeltaNetBlock(d)
        self.head = nn.Linear(d, cfg.out_channels)
        self.out_channels = cfg.out_channels
        self.grid_size = cfg.grid_size

    def forward(self, ep: Episode) -> torch.Tensor:
        seq = episode_to_sequence(ep, self.head.weight.device)
        s = seq.grid_size
        seq_frac = (seq.seq_idx.float() / max(1, s * s - 1))
        x = self.embed(seq.tokens, seq.row, seq.col, seq.role,
                       seq_frac).unsqueeze(0)                   # [1,L,d]
        H = self.block(x)                                       # [1,L,d]
        logits = self.head(H[0, seq.query_start:seq.query_start + seq.n_query])  # [Q,out]
        return logits.reshape(1, self.out_channels, s, s)


class ArcGatedPhenotype(nn.Module):
    """Few-shot ARC solver where the CPPN selects the active architecture.

    A pool of three distinct layer types runs in parallel, each producing its
    own full [1, out, S, S] logit map:
      1. DeltaNet fast-weight memory  (DeltaNetBlock + head)  -- contextual memory
      2. Self-attention                (TransformerEncoder + head) -- global reasoning
      3. Conv stem                     (Conv2d layers + 1x1 head) -- spatial local ops

    The final logits are a *gated* mixture:  logits = sum_i softmax(g)_i * logits_i
    where the gate vector g (3 values) is part of the encoded parameter vector.
    Because the CPPN substrate is task-shifted, the SAME genome can emit
    different gate values per task family -- e.g. gate ~ [1,0,0] for
    memory-style tasks, [0,0,1] for spatial tiling tasks.  The gate is also an
    ordinary phenotype parameter, so in-context SGD refines it per episode.

    This is the differentiable version of "the CPPN generates a different
    architecture per task": which layer type dominates is learned by the outer
    loop, not fixed.
    """
    def __init__(self, cfg: Config):
        super().__init__()
        d, H, L = cfg.attn_dim, cfg.attn_heads, cfg.attn_layers
        # shared input embedding for the sequence branches
        self.embed = CellEmbedder(cfg)
        # branch 1: DeltaNet
        self.deltanet = DeltaNetBlock(d)
        self.head_dn = nn.Linear(d, cfg.out_channels)
        # branch 2: attention
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=H, dim_feedforward=4 * d,
            dropout=0.0, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=L)
        self.head_attn = nn.Linear(d, cfg.out_channels)
        # branch 3: conv (operates on the grid images directly)
        self.conv_stem = nn.Conv2d(cfg.in_channels, cfg.channels, 3, padding=1)
        self.conv_mid = nn.Conv2d(cfg.channels, cfg.channels, 3, padding=1)
        self.conv_combine = nn.Conv2d(3 * cfg.channels, cfg.out_channels, 1)
        # branch 4 (optional, v2): per-cell demo-lookup.  The v1 branch (mean-
        # pool the whole grid -> one 32-d feature -> shared per-cell head)
        # scored LAST on unseen sets: a single global number per task is too
        # weak to carry real predictions.  v2 keeps the per-cell structure:
        # for each grid cell it gathers [query-colour, mean demo-in colour at
        # that cell, mean demo-out colour there, demo in->out change there,
        # row/S, col/S] and maps it through a small MLP to a 10-way colour
        # prediction.  This targets the dominant ARC rule family — "the demo
        # shows input cell -> output cell at the SAME position" (colour maps,
        # fills, replacements) — with a ~0.5k-param head the CPPN can encode
        # easily, and the conv/sequence branches cover the rest.
        self.lookup_fc1 = None
        self.lookup_fc2 = None
        if cfg.gated_branches >= 4:
            S = cfg.grid_size
            self.lookup_fc1 = nn.Linear(4 + 2, 24)
            self.lookup_fc2 = nn.Linear(24, cfg.out_channels)
            # row-major cell order: row value held for S cells (repeat_interleave),
            # column value cycles through the full range each row (repeat)
            rows = torch.linspace(0.0, 1.0, S).repeat_interleave(S)
            cols = torch.linspace(0.0, 1.0, S).repeat(S)
            self.register_buffer("_lookup_pos",
                                 torch.stack([rows, cols], dim=1))
        # per-architecture gate (encoded by the CPPN like any other weight)
        self.gate = nn.Parameter(torch.zeros(cfg.gated_branches))
        self.out_channels = cfg.out_channels
        self.grid_size = cfg.grid_size

    def _seq_logits(self, ep: Episode) -> Tuple[torch.Tensor, torch.Tensor]:
        seq = episode_to_sequence(ep, self.head_dn.weight.device)
        s = seq.grid_size
        seq_frac = (seq.seq_idx.float() / max(1, s * s - 1))
        x = self.embed(seq.tokens, seq.row, seq.col, seq.role,
                       seq_frac).unsqueeze(0)                   # [1,L,d]
        qstart = seq.query_start
        h_dn = self.head_dn(self.deltanet(x)[0, qstart:qstart + seq.n_query])
        h_attn = self.head_attn(self.encoder(x)[0, qstart:qstart + seq.n_query])
        return (h_dn.reshape(1, self.out_channels, s, s),
                h_attn.reshape(1, self.out_channels, s, s))

    def _conv_logits(self, ep: Episode) -> torch.Tensor:
        demo_in, demo_out, query_in = ep.demo_in, ep.demo_out, ep.query_in
        d = demo_in.shape[0]
        qi = query_in.unsqueeze(0).expand(d, *query_in.shape)   # [D,C,S,S]
        def enc(x):
            return self.conv_mid(self.conv_stem(x))
        x = torch.cat([enc(demo_in), enc(demo_out), enc(qi)], dim=1)   # [D,3k,S,S]
        return self.conv_combine(x).mean(dim=0, keepdim=True)          # [1,out,S,S]

    def _masked_demo_mean(self, ep: Episode, which: str) -> torch.Tensor:
        """Mean of the demo grids, excluding padded (0,0) demo slots -> [1,C,S,S]."""
        t = ep.demo_in if which == "in" else ep.demo_out        # [D,C,S,S] (or [C,S,S])
        shapes = ep.demo_in_shape if which == "in" else ep.demo_out_shape
        if t.dim() == 3:                                        # single demo
            keep = 1.0 if (shapes and shapes[0] != (0, 0)) else 0.0
            return t.unsqueeze(0).unsqueeze(0) * keep           # [1,1,S,S]
        keep = torch.tensor([(h, w) != (0, 0) for (h, w) in shapes],
                           device=t.device, dtype=t.dtype).view(-1, 1, 1, 1)
        n = keep.sum().clamp(min=1.0)
        return (t * keep).sum(dim=0, keepdim=True) / n          # [1,C,S,S]

    def _lookup_logits(self, ep: Episode) -> torch.Tensor:
        assert self.lookup_fc1 is not None and self.lookup_fc2 is not None
        lookup_pos = self._lookup_pos
        assert isinstance(lookup_pos, torch.Tensor)
        S = self.grid_size
        din = self._masked_demo_mean(ep, "in")
        dout = self._masked_demo_mean(ep, "out")
        q = ep.query_in.unsqueeze(0)                           # [1,C,S,S]
        feats = torch.cat([q, din, dout, dout - din], dim=1)   # [1,4,S,S]
        x = feats.permute(0, 2, 3, 1).reshape(1, S * S, 4)     # [1,S*S,4]
        pos = lookup_pos.unsqueeze(0).expand(1, S * S, -1)
        x = torch.cat([x, pos], dim=2)                         # [1,S*S,6]
        h = torch.relu(self.lookup_fc1(x))                     # [1,S*S,24]
        logits = self.lookup_fc2(h)                            # [1,S*S,out]
        return logits.reshape(1, S, S, self.out_channels).permute(0, 3, 1, 2)

    def forward(self, ep: Episode) -> torch.Tensor:
        logit_dn, logit_attn = self._seq_logits(ep)
        logit_conv = self._conv_logits(ep)
        g = torch.softmax(self.gate, dim=0)
        out = g[0] * logit_dn + g[1] * logit_attn + g[2] * logit_conv
        if self.lookup_fc2 is not None:
            out = out + g[3] * self._lookup_logits(ep)
        return out


class ArcMixedPhenotype(nn.Module):
    """Few-shot ARC solver mixing multiple layer types.

    Architecture (three distinct layer types):
      1. DeltaNet fast-weight memory  (DeltaNetBlock)  -- local/contextual memory
      2. Self-attention                (TransformerEncoder) -- global reasoning
      3. Linear readout head           (nn.Linear)      -- colour prediction

    The same CPPN substrate encodes the flat weights of all three layers; the
    layer-aware coordinates (see ``build_param_coords``) let the CPPN specialise
    each layer's region.
    """
    def __init__(self, cfg: Config):
        super().__init__()
        d, H, L = cfg.attn_dim, cfg.attn_heads, cfg.attn_layers
        self.embed = CellEmbedder(cfg)
        self.deltanet = DeltaNetBlock(d)
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=H, dim_feedforward=4 * d,
            dropout=0.0, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=L)
        self.head = nn.Linear(d, cfg.out_channels)
        self.out_channels = cfg.out_channels
        self.grid_size = cfg.grid_size

    def forward(self, ep: Episode) -> torch.Tensor:
        seq = episode_to_sequence(ep, self.head.weight.device)
        s = seq.grid_size
        seq_frac = (seq.seq_idx.float() / max(1, s * s - 1))
        x = self.embed(seq.tokens, seq.row, seq.col, seq.role,
                       seq_frac).unsqueeze(0)                   # [1,L,d]
        mem = self.deltanet(x)                                  # fast-weight memory
        h = self.encoder(mem)                                   # global attention
        q = h[0, seq.query_start:seq.query_start + seq.n_query]  # [Q,d]
        logits = self.head(q)                                    # [Q,out]
        return logits.reshape(1, self.out_channels, s, s)


def _deltanet_prefix_scan(R, B):
    """Inclusive prefix scan of affine transforms (R_t, B_t).

    ``R``, ``B`` are [B, L, d, d].  The combine operation
        (Ra, Ba) * (Rb, Bb) = (Ra@Rb, Ba@Rb + Bb)
    is associative with identity (I, 0), so the scan is a divide-and-conquer
    prefix sum.  Returns (prefix_R, prefix_B) where
        prefix_B[:, t] = B-part of (R_0@...@R_t, B_0@R_1@...@R_t + ... + B_t)
    which equals the fast-weight memory S_{t+1} after processing token t.
    """
    def rec(R, B):
        n = R.shape[1]
        if n == 1:
            return R, B
        m = n // 2
        LR, LB = rec(R[:, :m], B[:, :m])
        RR, RB = rec(R[:, m:], B[:, m:])
        tot_R = LR[:, -1]                                   # [B,d,d]  (left-half total transform)
        tot_B = LB[:, -1]                                   # [B,d,d]
        # right-half prefix = left-total o right-prefix = (tot_R @ Rr, tot_B @ Rr + Br)
        nR = tot_R.unsqueeze(1) @ RR                        # [B, n-m, d, d]
        nB = tot_B.unsqueeze(1) @ RR + RB                   # [B, n-m, d, d]
        return torch.cat([LR, nR], dim=1), torch.cat([LB, nB], dim=1)
    return rec(R, B)


# ---------------------------------------------------------------------------
# Parameter <-> CPPN substrate plumbing.
#
# The CPPN is queried at D-dimensional "substrate" points (4-D by default) to
# read off the phenotype's flat parameter vector.  There are two substrates:
#
#   * fixed substrate  -- a stable abstract hypercube, one point per parameter.
#   * dynamic substrate-- the same shape, but its CENTER is shifted by a
#     per-episode 4-D "task descriptor" derived from the query input grid.
#
# The shift lets the SAME genome encode different weights for different tasks:
# the CPPN sees the (shifted) coordinates and the descriptor's effect is
# baked into where on its response surface it is sampled.  The descriptor
# (query-grid geometry + demo count + colour statistics) is a frozen,
# hand-designed feature; a small learned net maps it to the 4-D shift.
# ---------------------------------------------------------------------------
@dataclass
class ParamCoords:
    """Stable flat parameter layout, D-D coords, and per-param init scale."""
    names: List[str]                 # flat param names, in parameters() order
    shapes: List[Tuple]              # per-parameter shape
    offsets: List[int]               # start index in the flat vector
    flat_size: int
    dim: int                         # substrate coordinate dimensionality (D)
    coords: torch.Tensor             # [N, D]  fixed substrate (abstract hypercube)
    scale: torch.Tensor              # [N]  per-param Xavier init scale
    # Per-coordinate CPPN output channel (multi-output encoding; None -> use
    # the name-prefix dispatch, i.e. the legacy kqv behaviour).
    channels: Optional[List[int]] = None
    # True where the coordinate's value passes through the residual-mix
    # sigmoid map (range * sigmoid(x)) instead of the raw tanh*scale.
    resmix: Optional[List[bool]] = None
    resmix_range: float = 2.0            # range for the sigmoid map above
    # Per-axis 0/1 mask for the dynamic task shift.  Identity axes (role
    # codes, depth) must NOT be shifted by task statistics: the shift radius
    # (0.25) is larger than the spacing between adjacent head role codes
    # (~0.06 at H=4), so a shifted role axis would silently merge heads.
    shift_mask: Optional[torch.Tensor] = None   # [D] float 0/1, None -> all 1


def _fan_in(shape, name: str) -> int:
    """Approximate fan-in for a layer parameter (0 for biases)."""
    if "bias" in name:
        return 0
    if len(shape) == 2:      # Linear (out, in)
        return shape[1]
    if len(shape) == 4:      # Conv2d (out_ch, in_ch, kh, kw)
        return shape[1] * shape[2] * shape[3]
    return 1


def build_param_scales(phen: nn.Module, device) -> torch.Tensor:
    """Per-element Xavier-uniform init scale, laid out flat like `parameters()`.

    The CPPN's tanh output is in [-1, 1]; multiplying it by this scale puts each
    encoded weight in a proper initialisation range (a few * std) so the
    phenotype starts at a sane init rather than near-constant.  This keeps the
    weight-delta loss well-conditioned.
    """
    flat = []
    for name, p in phen.named_parameters():
        if _fan_in(tuple(p.shape), name) == 0:
            s = 0.05
        else:
            s = math.sqrt(1.0 / max(1, _fan_in(tuple(p.shape), name)))
        flat.extend([s] * p.numel())
    return torch.tensor(flat, dtype=torch.float32, device=device)


def _element_positions(shape, flat_idx):
    """Fractional [0,1] position of a flat index along each tensor dim.

    For shape (a, b, c) and flat index i, returns [i//... fractions per dim],
    e.g. dim-0 fraction = row / (a-1).  1-D params get a single position.
    """
    nd = len(shape)
    rem = flat_idx
    pos = []
    for d in range(nd - 1, -1, -1):
        size = shape[d]
        digit = rem % size
        rem //= size
        pos.append(digit / max(1, size - 1) if size > 1 else 0.0)
    return list(reversed(pos))   # [frac_dim0, frac_dim1, ...]


_LAYER_TYPE_NAMES = ("bias", "linear", "embedding", "conv", "norm", "other")
_MAX_LAYER_TYPE = len(_LAYER_TYPE_NAMES) - 1


def _layer_type(name: str) -> int:
    """Map a parameter name to a discrete layer-type code in [0, _MAX_LAYER_TYPE]."""
    low = name.lower()
    if "bias" in low:
        return 0
    if "weight" in low and ("linear" in low or "proj" in low or "head" in low
                            or "fc" in low or "dense" in low or "gate" in low):
        return 1
    if "embedding" in low or "embed" in low:
        return 2
    if "conv" in low:
        return 3
    if "norm" in low or "gamma" in low or "weight" in low:
        return 4
    return _MAX_LAYER_TYPE


def build_param_coords(phen: nn.Module, dim: int, device,
                       schema: str = "layer") -> ParamCoords:
    """Assign each phenotype parameter a D-D coordinate in [0, 1]^D.

    ``schema`` selects the coordinate layout:

    * "layer" -- layer-aware 5-D schema: each coordinate encodes *which layer*
      a weight belongs to so the CPPN can specialise per layer type.
      5-D schema (``dim`` must be 5):
        axis 0  layer-type code   (bias/linear/embedding/conv/norm/other)
        axis 1  layer index       (position of the param within the network)
        axis 2  weight position along tensor dim 0 (row / out-channel)
        axis 3  weight position along tensor dim 1 (col / in-channel / height)
        axis 4  weight position along tensor dim 2 (conv depth; 0 for matrices)

    * "flat" -- the original abstract hypercube: a single mixed-radix grid
      over the flat parameter index.  A conv kernel and a DeltaNet beta
      projection are indistinguishable abstract points here.  Works for any
      ``dim``.

    * "kqv" -- kqv-aware 5-D schema for the pure_attn phenotype:
        axis 0  projection code   (k / q / v / other)
        axis 1  layer index
        axes 2-4  position within the tensor
      The key/query/value projection matrices get their own substrate
      regions, so a 4-output CPPN (one channel per k/q/v plus "rest") can
      specialise the generator per projection.

    * "heads" -- per-head / per-layer subdivision of the hypercube for the
      pure_attn phenotype (2026-12-08), paired with a multi-channel CPPN
      (one output channel per role).  Unlike "kqv", where a whole projection
      matrix sits at ONE axis-0 code and every layer shares axes 2-4:
        axis 0  (role, head) code: for q/k/v projections the code is
                (proj*H + head) / (3H) with proj in {q,k,v} and `head` read
                off the matrix ROW (row r belongs to head r // head_dim);
                residual-mix scalars get their own code; all other params
                share the "rest" code 1.0.
        axis 1  BLOCK index (the depth axis -- "subdividing the cube" to get
                deeper nets: layer 2's matrices occupy a different region
                from layer 1's even at identical within-tensor positions).
                Frozen from the task shift (see shift_axes) so the task can
                never move a layer-2 coordinate onto layer 1's region.
        axis 2  position within tensor dim 0 (row)
        axis 3  position within tensor dim 1 (col)
        axis 4  sub-role code inside "rest" (embed / out_proj / ff1 / ff2 /
                norm / head / bias), 0 for projections.
      Per-head separation is what makes per-head output channels carry
      information: without axis 0 carrying the head, two heads' weights are
      queried at IDENTICAL points and their channels are pure redundancy.

    Coordinates are normalised to [0, 1] per axis and built on the given device
    (CPU in practice, since the CPPN is kept on CPU).  The encoded vector is
    moved to the phenotype's device (differentiable) for the loss.  The CPPN is
    never moved with `.to()` because its node `children` lists would collide
    with `nn.Module.children()`.
    """
    names, shapes, offsets, flat = [], [], [], 0
    for name, p in phen.named_parameters():
        names.append(name)
        shapes.append(tuple(p.shape))
        offsets.append(flat)
        flat += p.numel()

    n = flat
    coords = torch.zeros(n, dim, dtype=torch.float32)
    channels = None      # per-coordinate CPPN output channel (heads schema)
    resmix = None        # per-coordinate residual-mix sigmoid flag (heads schema)

    if schema == "layer":
        if dim != 5:
            raise ValueError(
                f"layer-aware substrate requires dim=5, got {dim}")
        n_params = max(1, len(names))
        for idx, (name, shape, r0) in enumerate(zip(names, shapes, offsets)):
            ltype = _layer_type(name)
            ax0 = ltype / max(1, _MAX_LAYER_TYPE)             # layer type in [0,1]
            ax1 = idx / max(1, n_params - 1) if n_params > 1 else 0.0
            numel = 1
            for s in shape:
                numel *= s
            for i in range(numel):
                coords[r0 + i, 0] = ax0
                coords[r0 + i, 1] = ax1
                fracs = _element_positions(shape, i)
                for axis in range(2, dim):
                    if axis - 2 < len(fracs):
                        coords[r0 + i, axis] = fracs[axis - 2]
    elif schema == "flat":
        side = max(1, int(round(n ** (1.0 / dim))))
        for i in range(n):
            m = i
            for axis in range(dim - 1, -1, -1):
                base = side ** axis
                digit = (m // base) % side
                coords[i, axis] = digit / max(1, side - 1) if side > 1 else 0.0
    elif schema == "kqv":
        # kqv-aware schema for the pure_attn phenotype (``dim`` must be 5).
        #   axis 0  projection code:  k / q / v / other
        #   axis 1  layer index       (position of the param within the network)
        #   axes 2-4  position within the parameter tensor
        # The three projection matrices live in well-separated substrate
        # regions, so a (multi-output) CPPN can place the k/q/v response
        # surface structures independently of everything else.
        if dim != 5:
            raise ValueError(f"kqv substrate requires dim=5, got {dim}")
        n_params = max(1, len(names))
        for idx, (name, shape, r0) in enumerate(zip(names, shapes, offsets)):
            low = name.lower()
            if "k_proj" in low:
                ax0 = 0.0
            elif "q_proj" in low:
                ax0 = 1.0 / 3.0
            elif "v_proj" in low:
                ax0 = 2.0 / 3.0
            else:
                ax0 = 1.0
            ax1 = idx / max(1, n_params - 1) if n_params > 1 else 0.0
            numel = 1
            for s in shape:
                numel *= s
            for i in range(numel):
                coords[r0 + i, 0] = ax0
                coords[r0 + i, 1] = ax1
                fracs = _element_positions(shape, i)
                for axis in range(2, dim):
                    if axis - 2 < len(fracs):
                        coords[r0 + i, axis] = fracs[axis - 2]
    elif schema == "heads":
        # Per-head / per-layer subdivision for pure_attn (see docstring).
        # Discrete role codes are placed in [0.1, 0.9] (not [0, 1]) so the
        # dynamic task shift (radius <= ~0.1) cannot clamp two adjacent head
        # codes onto the same boundary value -- clamping at a shared boundary
        # would silently collapse per-head separation, which is the whole
        # point of this schema.
        if dim != 5:
            raise ValueError(f"heads substrate requires dim=5, got {dim}")
        if not hasattr(phen, "blocks") or not len(phen.blocks):
            raise ValueError("heads schema requires a phenotype with "
                             ".blocks attention layers (pure_attn)")
        blocks = list(phen.blocks)                       # type: ignore[attr-defined]
        H_heads = int(blocks[0].H)                       # type: ignore[attr-defined]
        head_dim = int(blocks[0].head_dim)               # type: ignore[attr-defined]
        n_layers = len(blocks)
        n_role = 3 * H_heads + 2          # q/k/v per head + res_attn + res_ffn
        # (axis 0, channel) for each discrete role id j in [0, n_role+1)
        #   j < 3H: (proj, head) with proj in {q,k,v}; j == 3H: res_attn;
        #   j == 3H+1: res_ffn; j == 3H+2: rest.
        def _role_code(j: int) -> float:
            return 0.1 + 0.8 * j / max(1, n_role)      # last code -> 0.9
        _SUBROLE_NAMES = ("embed", "out_proj", "ff1", "ff2", "norm",
                          "head", "seq")
        channels = [0] * n
        resmix = [False] * n
        for idx, (name, shape, r0) in enumerate(zip(names, shapes, offsets)):
            low = name.lower()
            m = re.match(r"blocks\.(\d+)\.", low)
            blk = int(m.group(1)) if m else -1
            numel = 1
            for s in shape:
                numel *= s
            proj = ("q" if "q_proj" in low else
                    "k" if "k_proj" in low else
                    "v" if "v_proj" in low else None)
            if proj is not None:
                pidx = {"q": 0, "k": 1, "v": 2}[proj]
                ax1 = 0.1 + 0.8 * (blk / max(1, n_layers - 1))
                for i in range(numel):
                    row = i // shape[-1] if len(shape) >= 2 else 0   # [out,in]: dim0 rows
                    head = row // head_dim
                    j = pidx * H_heads + head
                    coords[r0 + i, 0] = _role_code(j)
                    coords[r0 + i, 1] = ax1
                    coords[r0 + i, 2] = 0.0 if shape[0] <= 1 else (row / max(1, shape[0] - 1))
                    fracs = _element_positions(shape, i)
                    coords[r0 + i, 3] = fracs[1] if len(fracs) > 1 else 0.0
                    coords[r0 + i, 4] = 0.0
                    channels[r0 + i] = j
                    resmix[r0 + i] = False
            elif "res_attn" in low or "res_ffn" in low:
                j = n_role - 2 + (1 if "res_ffn" in low else 0)
                ax1 = 0.1 + 0.8 * (blk / max(1, n_layers - 1))
                for i in range(numel):
                    coords[r0 + i, 0] = _role_code(j)
                    coords[r0 + i, 1] = ax1
                    coords[r0 + i, 2] = 0.5
                    coords[r0 + i, 3] = 0.5
                    coords[r0 + i, 4] = 0.0
                    channels[r0 + i] = j
                    resmix[r0 + i] = True
            else:
                if "embed" in low or low.startswith("color") or "pos_row" in low \
                        or "pos_col" in low or "role." in low:
                    sub = 0
                elif "out_proj" in low:
                    sub = 1
                elif "ff1" in low:
                    sub = 2
                elif "ff2" in low:
                    sub = 3
                elif "ln" in low or "norm" in low:
                    sub = 4
                elif low.startswith("head"):
                    sub = 5
                elif "seq" in low:
                    sub = 6
                elif "bias" in low:
                    sub = 6                        # misc biases share seq's slot
                else:
                    sub = 0
                for i in range(numel):
                    fracs = _element_positions(shape, i)
                    row = i // shape[-1] if len(shape) >= 2 else 0
                    coords[r0 + i, 0] = _role_code(n_role)          # rest code
                    coords[r0 + i, 1] = (0.1 + 0.8 * (blk / max(1, n_layers - 1))) \
                        if blk >= 0 else 0.1
                    coords[r0 + i, 2] = 0.0 if shape[0] <= 1 else (row / max(1, shape[0] - 1))
                    coords[r0 + i, 3] = fracs[1] if len(fracs) > 1 else 0.0
                    coords[r0 + i, 4] = 0.1 + 0.8 * sub / max(1, len(_SUBROLE_NAMES) - 1)
                    channels[r0 + i] = n_role                      # rest channel
                    resmix[r0 + i] = False
    else:
        raise ValueError(f"unknown coordinate schema: {schema!r}")

    scale = build_param_scales(phen, device)
    rmr = 2.0
    shift_mask = None
    if resmix is not None and any(resmix) and hasattr(phen, "blocks"):
        for b in phen.blocks:
            if getattr(b, "residual_mix", False):
                rmr = float(b.res_mix_range)
                break
    if schema == "heads":
        # Keep the role axis (0) and the depth axis (1) frozen under the
        # dynamic task shift; only the within-tensor position axes (2-4)
        # move.  See ParamCoords.shift_mask for why shifting identity axes
        # would collapse the head separation.
        shift_mask = torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0],
                                  dtype=torch.float32)
    return ParamCoords(names, shapes, offsets, flat, dim, coords, scale,
                       channels=channels, resmix=resmix, resmix_range=rmr,
                       shift_mask=shift_mask)


# ---------------------------------------------------------------------------
# Deterministic dynamic substrate: shift the query coordinates by a per-task
# 5-D vector derived from simple statistics of the query input grid.  No
# learned parameters -- the shift is a closed-form map from grid geometry.
# Each substrate axis is given a meaningful interpretation:
#
#   axis 0 (x)  -> vertical   centre of mass of coloured cells
#   axis 1 (y)  -> horizontal centre of mass of coloured cells
#   axis 2     -> colour "balance"  (fraction in the high half of colours -
#                 fraction in the low half, signed, so it spans [-1, 1])
#   axis 3     -> coloured-cell density  (fraction of cells that are non-zero)
#   axis 4     -> spatial extent  (bbox diagonal of coloured cells / grid size)
#
# The result is in [-1, 1]^D; the substrate is then
#     coords + radius * shift   (clamped to the CPPN's [0, 1]^D domain).
# This is task-specific and deterministic: the same grid always yields the same
# shift, and different grids yield different shifts.
# ---------------------------------------------------------------------------
def task_shift(ep: Episode, device, dim: int = 5) -> torch.Tensor:
    """Closed-form 5-D substrate shift from the query input grid's statistics."""
    q = ep.query_in.squeeze(0)                       # [S, S] in [0, 1]
    cols = (q * 9.0).round().long()                  # [S, S] colour ids
    s = q.shape[0]
    nz = cols > 0
    if nz.any():
        ys, xs = torch.nonzero(nz, as_tuple=True)
        cy = ys.float().mean() / max(1, s - 1)        # vertical centre   [0,1]
        cx = xs.float().mean() / max(1, s - 1)        # horizontal centre [0,1]
        h = (ys.max() - ys.min()) / max(1, s - 1)     # vertical extent   [0,1]
        w = (xs.max() - xs.min()) / max(1, s - 1)     # horizontal extent [0,1]
        extent = float(torch.sqrt((h * h + w * w).clamp(max=2.0)) / 2.0)  # [0,1]
    else:
        cy, cx, extent = 0.5, 0.5, 0.0               # grid is empty
    # colour balance: high colours (5..9) minus low colours (1..4), signed [-1,1]
    cfloat = cols.float()
    high = (cfloat >= 5).float()
    low = (cfloat <= 4) & (cfloat > 0)
    total = max(1.0, float((cfloat > 0).float().sum()))
    balance = (high.sum() - low.sum()) / total
    density = float(nz.float().mean())
    # 5 meaningful axes, each centred in [-1, 1]:
    #   0: vertical centre of mass   1: horizontal centre of mass
    #   2: colour balance            3: coloured-cell density
    #   4: spatial extent of coloured cells
    vals = [2.0 * cy - 1.0, 2.0 * cx - 1.0, balance,
            2.0 * density - 1.0, 2.0 * extent - 1.0]
    while len(vals) < dim:
        vals.append(0.0)
    shift = torch.tensor(vals[:dim], dtype=torch.float32, device=device)
    return shift.unsqueeze(0)     # [1, D]


def dynamic_substrate(coords: torch.Tensor, shift: torch.Tensor,
                      radius: float,
                      shift_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Shift the fixed substrate by `shift` (in CPPN-domain units), clamped to
    [0, 1]^D.  `coords` is [N, D], `shift` is [1, D].  Uses a non-in-place
    clamp so the result stays differentiable if `shift` is trained.

    `shift_mask` (optional, [D] of 0/1) zeroes the shift on selected axes --
    used by the heads schema to keep discrete role / depth codes frozen while
    the within-tensor position axes still move with the task."""
    if shift_mask is not None:
        shift = shift * shift_mask
    return (coords + radius * shift).clamp(0.0, 1.0)


def encode(cppn: TorchCPPN, pc: ParamCoords, substrate: torch.Tensor) -> torch.Tensor:
    """Differentiable encode of the phenotype's flat parameter vector.

    `substrate` is [N, D] -- the (fixed or dynamic) query points.  The CPPN's
    tanh output is scaled per-parameter to a proper init magnitude.

    Multi-output CPPNs (4 channels for pure_attn: k / q / v / rest) are
    dispatched per parameter: each parameter's coordinates are fed to every
    output channel, and the channel owning that parameter (by name prefix)
    supplies its encoded values -- the other channels are evaluated on the
    same points but never selected, so they carry no gradient.
    """
    if pc.dim == 5 and hasattr(cppn, "output_nodes") and len(cppn.output_nodes) > 1:
        kwargs = {f"c{i}": substrate[:, i] for i in range(pc.dim)}
        outs = cppn(**kwargs)                          # output_mode="tensor" -> [N, C]
        if outs.dim() == 1:
            outs = outs.unsqueeze(1)
        elif outs.dim() == 2:
            outs = outs.transpose(0, 1)                # -> [C, N]
        chunks = []
        if pc.channels is not None:
            # heads schema: build_param_coords assigned the owning channel
            # PER COORDINATE (rows of one matrix span heads -> differ even
            # within a parameter).  Vectorized gather: out[n] = outs[ch[n], n].
            ch_idx = torch.as_tensor(pc.channels, dtype=torch.long,
                                     device=outs.device)
            out = outs[ch_idx, torch.arange(outs.shape[1], device=outs.device)]
        else:
            for name, shape, off in zip(pc.names, pc.shapes, pc.offsets):
                numel = int(np.prod(shape))
                # legacy kqv name-prefix dispatch (one channel per whole matrix)
                low = name.lower()
                if "k_proj" in low:
                    ch = 0
                elif "q_proj" in low:
                    ch = 1
                elif "v_proj" in low:
                    ch = 2
                else:
                    ch = outs.shape[0] - 1
                chunks.append(outs[ch, off:off + numel])
            out = torch.cat(chunks, dim=0)
    else:
        kwargs = {
            f"c{i}": substrate[:, i] for i in range(pc.dim)
        }
        out = cppn(**kwargs).reshape(-1)
    if out.shape[0] != pc.flat_size:
        raise RuntimeError(
            f"CPPN encoded {out.shape[0]} values but phenotype has "
            f"{pc.flat_size} parameters.")
    if pc.resmix is not None and any(pc.resmix):
        # Residual scalars: map the CPPN's [-1,1] output to
        # [0, res_mix_range] via range * sigmoid, then bypass the Xavier
        # scale (a residual coefficient is a dimensionless multiplier, not a
        # weight).  Non-residual coordinates keep tanh * scale.
        mask = torch.tensor([1.0 if r else 0.0 for r in pc.resmix],
                            dtype=out.dtype, device=out.device)
        out = mask * (pc.resmix_range * torch.sigmoid(out)) \
            + (1.0 - mask) * out
    return out * pc.scale


def load_param_vector(phen: nn.Module, pc: ParamCoords, vec: torch.Tensor) -> None:
    """Copy a flat parameter vector into `phen` (no grad)."""
    vec = vec.detach().to(next(phen.parameters()).device)
    for name, p, off, shape in zip(pc.names, phen.parameters(), pc.offsets, pc.shapes):
        p.data.copy_(vec[off:off + int(np.prod(shape))].reshape(shape))


def param_vector(phen: nn.Module, pc: ParamCoords) -> torch.Tensor:
    """Flatten the phenotype's current parameters (detached)."""
    parts = [p.detach().reshape(-1) for p in phen.parameters()]
    return torch.cat(parts, dim=-1) if parts else torch.zeros(0, device=next(phen.parameters()).device)


# ---------------------------------------------------------------------------
# ARC task loading (via arckit) and episode construction.
# ---------------------------------------------------------------------------
@dataclass
class Episode:
    task_id: str
    demo_in: torch.Tensor            # [D, C, S, S]
    demo_out: torch.Tensor           # [D, C, S, S]
    query_in: torch.Tensor           # [C, S, S]
    target: torch.Tensor             # [C, S, S]
    shape: Tuple[int, int]           # (h, w) of the true (unpadded) target grid
    n_demos: int
    # Per-grid TRUE (unpadded) shapes, for sequence truncation.
    demo_in_shape: List[Tuple[int, int]]   # [D] (h, w); padded demo slots are (0, 0)
    demo_out_shape: List[Tuple[int, int]]  # [D] (h, w); padded slots (0, 0)
    query_in_shape: Tuple[int, int]        # (h, w) of the query input grid


def _grid_to_tensor(grid, grid_size: int) -> Tuple[torch.Tensor, Tuple[int, int]]:
    arr = np.asarray(grid, dtype=np.float32)
    h, w = arr.shape
    out = np.zeros((grid_size, grid_size), dtype=np.float32)
    out[:h, :w] = arr / 9.0          # normalise colours to [0, 1]
    return torch.from_numpy(out).unsqueeze(0), (h, w)


@dataclass
class ARCStore:
    grid_size: int
    tasks: list
    eligible: list = field(default_factory=list)

    @classmethod
    def load(cls, grid_size: int, seed: int = 0):
        import arckit
        train, _test = arckit.load_data()
        tasks = list(train.tasks)
        rng = random.Random(seed)
        eligible = []
        for t in tasks:
            pairs = list(getattr(t, "train", []))
            if len(pairs) < 2:
                continue
            # filter to small grids so they fit grid_size and stay cheap
            ok = True
            for p in pairs:
                x, y = np.asarray(p[0]), np.asarray(p[1])
                if (x.shape[0] > grid_size or x.shape[1] > grid_size or
                        y.shape[0] > grid_size or y.shape[1] > grid_size):
                    ok = False
                    break
            if ok:
                eligible.append(t)
        rng.shuffle(eligible)
        return cls(grid_size, tasks, eligible)

    def make_episode(self, task, max_demos: int, rng: random.Random) -> Episode:
        """Challenge protocol: adapt on ALL train demos, predict the real test
        output (see make_challenge_episode).  `max_demos`/`rng` are accepted
        for call compatibility and ignored."""
        return self.make_challenge_episode(task, rng)

    def make_challenge_episode(self, task, rng: random.Random,
                               max_demos: Optional[int] = None) -> Episode:
        """ARC-challenge-protocol episode (the canonical training/eval unit).

        SGD adaptation runs on ALL of the task's train demo pairs (no
        held-out train query, no max_demos cap), and the scored target is
        the task's real test input/output pair -- the ARC challenge asks the
        solver to produce task.test output given the train demos and the test
        input.  `max_demos` is accepted for call compatibility and ignored
        (all demos are always used).  `rng` is unused (no sampling left).
        """
        pairs = list(getattr(task, "train", []))
        test_pairs = list(getattr(task, "test", []))
        if not pairs:
            raise ValueError(f"task {task.id} has no train pairs")
        if not test_pairs:
            raise ValueError(f"task {task.id} has no test pair")

        demo_pairs = list(pairs)          # ALL train demos, never capped

        d_in, d_out, din_sh, dout_sh = [], [], [], []
        for p in demo_pairs:
            x, y = p[0], p[1]
            ti, sh_x = _grid_to_tensor(x, self.grid_size)
            to, sh_y = _grid_to_tensor(y, self.grid_size)
            d_in.append(ti)
            d_out.append(to)
            din_sh.append(sh_x)
            dout_sh.append(sh_y)

        tx, ty = test_pairs[0]            # the real test input/output pair
        query_in, sh_qx = _grid_to_tensor(tx, self.grid_size)
        target, shape = _grid_to_tensor(ty, self.grid_size)

        return Episode(
            task_id=str(getattr(task, "id", "unknown")),
            demo_in=torch.stack(d_in, dim=0),
            demo_out=torch.stack(d_out, dim=0),
            query_in=query_in,
            target=target,
            shape=shape,
            n_demos=len(demo_pairs),
            demo_in_shape=din_sh,
            demo_out_shape=dout_sh,
            query_in_shape=sh_qx,
        )


def sample_sgd_task(store: ARCStore, cfg: Config, rng: random.Random,
                    exclude_ids: set) -> Episode:
    """Sample a single SGD training task, avoiding tasks in `exclude_ids`."""
    eligible = [i for i, t in enumerate(store.eligible)
                if str(getattr(t, "id", f"task{i}")) not in exclude_ids]
    if not eligible:
        eligible = list(range(len(store.eligible)))
    i = rng.choice(eligible)
    return store.make_episode(store.eligible[i], cfg.max_demos, rng)


def sample_tasks(store: ARCStore, cfg: Config, gen: int,
                 rng: random.Random) -> Tuple[Episode, List[Episode]]:
    """Pick the shared SGD task and the shared eval task sample for a generation."""
    idx = rng.sample(range(len(store.eligible)), min(len(store.eligible), 1 + cfg.n_eval))
    sgd_ep = store.make_episode(store.eligible[idx[0]], cfg.max_demos, rng)
    eval_eps = [
        store.make_episode(store.eligible[i], cfg.max_demos, rng)
        for i in idx[1:1 + cfg.n_eval]
    ]
    return sgd_ep, eval_eps


def sample_fixed_eval(store: ARCStore, cfg: Config,
                      rng: random.Random) -> List[Episode]:
    """Sample the shared eval task set ONCE, reused across all generations.

    With a stable selection signal (same eval tasks every generation), the
    population can actually climb toward the best genome for *those* tasks
    instead of chasing a different target each generation.
    """
    n = min(len(store.eligible), cfg.n_eval)
    idx = rng.sample(range(len(store.eligible)), n)
    return [store.make_episode(store.eligible[i], cfg.max_demos, rng) for i in idx]


# ---------------------------------------------------------------------------
# Phenotype adaptation (SGD) and accuracy.
# ---------------------------------------------------------------------------
def _ep_on_device(ep: Episode, device) -> Episode:
    """Return a copy of the Episode with all grid tensors on `device`."""
    import dataclasses
    return dataclasses.replace(
        ep,
        demo_in=ep.demo_in.to(device),
        demo_out=ep.demo_out.to(device),
        query_in=ep.query_in.to(device),
        target=ep.target.to(device),
    )


def sgd_adapt(phen: nn.Module, ep: Episode, steps: int, lr: float,
              device, optimizer: str = "sgd", adam_lr: Optional[float] = None,
              sched: str = "none") -> float:
    """Train the phenotype on one episode. Returns final task loss.

    optimizer="sgd" (default, established protocol): plain SGD, grad-norm
    clip 10.  optimizer="adam": Adam at adam_lr, unclipped — measured on the
    unseen set-13, Adam(lr 0.01) lifts the pop16-e12-s0 genome from 0.8544 to
    0.9837 at 300 steps (plain SGD underfits the hard tasks; the phenotype
    itself is not the bottleneck).

    sched: learning-rate schedule over the adaptation steps — "none"
    (constant lr, the established protocol), "cosine" (peak lr, annealed to
    5% of it by the last step, cosine shape — a generic decay that lets the
    inner loop take big early steps and refine late), or "linear" (linear
    decay to 5%).  Added 2026-12-21 for the h144/few-step experiment.
    """
    phen.train()
    sched_fn = None
    if sched == "cosine":
        sched_fn = (lambda t: 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * t)))
    elif sched == "linear":
        sched_fn = (lambda t: 0.05 + 0.95 * (1.0 - t))
    base = adam_lr if adam_lr is not None else lr
    if optimizer == "adam":
        opt = torch.optim.Adam(phen.parameters(), lr=base)
        clip = None
    else:
        opt = torch.optim.SGD(phen.parameters(), lr=base)
        clip = 10.0
    epd = _ep_on_device(ep, device)
    # Cross-entropy needs integer colour classes in [0, 9], shape [1, S, S].
    target = (epd.target.squeeze(0) * 9.0).round().long().unsqueeze(0)   # [1, S, S]
    last_loss = 0.0
    for i in range(steps):
        if sched_fn is not None:
            t = i / max(1, steps - 1)
            for pg in opt.param_groups:
                pg["lr"] = base * sched_fn(t)
        opt.zero_grad()
        pred = phen(epd)                             # [1, out_channels, S, S]
        loss = F.cross_entropy(pred, target)
        loss.backward()
        # clip at 10 (NOT 1): the healthy gated mix trains with grad norms
        # ~10-80, so clip 1.0 throttles it (12-step accuracy 0.24 vs 0.90
        # unclipped, measured on the same genome/task). The plain-attention
        # line DIVERGES unclipped (loss 6.8 -> 1e10 -> NaN by step 8, grad
        # norm 260+ at step 4); clip 10 tames it (loss converges to 0.25,
        # same genome/task) without touching the gated line, because the
        # divergence's first runaway step already exceeds norm 10 while
        # healthy training stays below it. This is what keeps the delta
        # meta-loss finite so the CPPN meta-optimizer never NaNs its
        # weights (which would make every genome encode "all-background"
        # and freeze fitness at the background fraction — the 30-gen
        # 0.57814 tie observed on the unfixed pure_attn run).
        # Adam (optimizer="adam") runs unclipped: adaptive per-param
        # step sizes keep grad norms in check without a hard clip.
        if clip is not None:
            torch.nn.utils.clip_grad_norm_(phen.parameters(), clip)
        opt.step()
        last_loss = float(loss.detach().cpu())
    phen.eval()
    return last_loss


def task_ce_loss(phen: nn.Module, epd: Episode) -> torch.Tensor:
    """Cross-entropy of the phenotype's prediction on one episode (differentiable)."""
    pred = phen(epd)                                 # [1, out_channels, S, S]
    target = (epd.target.squeeze(0) * 9.0).round().long().unsqueeze(0)   # [1, S, S]
    return F.cross_entropy(pred, target)


def maml_meta_loss(phen: nn.Module, ep: Episode, W_init: torch.Tensor,
                   pc: ParamCoords, steps: int, lr: float,
                   device) -> torch.Tensor:
    """FOMAML-style second-order meta-loss, differentiable in ``W_init``.

    First-order (delta) loss:  L = ||W_after - W_init||^2, with W_after
    detached -- the CPPN only feels "where the weights landed".

    Second-order (MAML) loss:  L = task_loss(W_after(W_init)), backpropagated
    through the SGD steps -- the CPPN feels "how to initialise so that the
    post-adaptation loss is low".  This is the standard fix for flat
    first-order plateaus.

    Implementation (FOMAML approximation, cheap on memory): the inner SGD
    steps run with the phenotype's leaf parameters loaded from the current
    weight vector; the per-step gradient is taken w.r.t. the parameters and
    *detached* before updating the weight vector (so ``W`` stays a
    differentiable function of ``W_init`` while no per-step activation graph
    is retained).  At the end, ``g_final = grad_params L_task(W_final)`` is
    computed and detached, and the meta-loss is
        meta = dot( g_final, W_init )
    whose gradient w.r.t. ``W_init`` is exactly ``g_final`` -- the first-order
    MAML meta-gradient  ∇_W L_task(W_after).  Using ``W_init`` (not ``W``) in
    the dot product is what drops the second-order Jacobian term.
    """
    epd = _ep_on_device(ep, device)
    params = list(phen.parameters())
    W = W_init
    for _ in range(steps):
        load_param_vector(phen, pc, W.detach())
        loss = task_ce_loss(phen, epd)
        grads = torch.autograd.grad(loss, params)
        g = torch.cat([g.reshape(-1).detach() for g in grads])
        W = W - lr * g                              # differentiable in W_init
    # final task loss at the adapted weights
    load_param_vector(phen, pc, W.detach())
    loss_final = task_ce_loss(phen, epd)
    grads_final = torch.autograd.grad(loss_final, params)
    g_final = torch.cat([g.reshape(-1).detach() for g in grads_final])
    # dot(g_final, W_init) -> d(meta)/d(W_init) = g_final  (FOMAML meta-grad)
    return (g_final * W_init).sum()


def episode_accuracy(phen: nn.Module, ep: Episode, device) -> float:
    """Cell-wise match rate of the phenotype's query prediction on the target grid."""
    phen.eval()
    epd = _ep_on_device(ep, device)
    with torch.no_grad():
        pred = phen(epd)
        pred = pred.argmax(dim=1).squeeze(0)          # [S, S] colour indices
    # target was normalised by /9; recover integer colours for the comparison.
    target = (epd.target.squeeze(0) * 9.0).round().long()   # [S, S]
    h, w = ep.shape
    match = (pred[:h, :w] == target[:h, :w]).float().mean()
    return float(match.item())


# ---------------------------------------------------------------------------
# Per-genome meta-training + fitness.
# ---------------------------------------------------------------------------
# ES-fitness instrumentation: last per-genome bias_frac + genome count,
# logged per generation by the evaluator (None/0 until an ES run populates it).
ES_FITNESS_STATS: dict = {}


def _substrate_for(ep: Episode, pc: ParamCoords, cfg: Config) -> torch.Tensor:
    """Return the [N, D] CPPN query substrate for this episode.

    Fixed mode -> the abstract hypercube.  Dynamic mode -> the hypercube shifted
    by a closed-form 4-D shift derived from the query grid's statistics (clamped
    to the CPPN domain).  Kept on CPU (the CPPN's device).
    """
    coords = pc.coords  # [N, D] on CPU
    if not cfg.dynamic_substrate:
        return coords
    shift = task_shift(ep, coords.device, pc.dim)     # [1, D]
    return dynamic_substrate(coords, shift, cfg.substrate_radius,
                             shift_mask=pc.shift_mask)


def evaluate_genome(genome, neat_cfg, pc: ParamCoords, sgd_ep: Episode,
                    eval_eps: List[Episode], cfg: Config, device,
                    return_bias_frac: bool = False):
    """Run the full per-genome pipeline and return fitness (mean eval accuracy).

    With return_bias_frac=True, returns (fitness, mean_bias_frac) so that
    parallel workers (separate processes) can hand ES stats back to the parent
    instead of mutating the parent's ES_FITNESS_STATS global (which the worker
    process cannot see through fork).

    The CPPN stays on CPU (TorchCPPN nodes carry a plain `children` list that
    would break `nn.Module.to()`).  The encoded vector is moved to `device` for
    the delta loss; the move is differentiable so grad still flows into the CPPN.

    In dynamic-substrate mode the CPPN is queried at a per-task shifted 4-D
    substrate (a closed-form function of the query grid's statistics), so the
    same genome encodes task-dependent weights.
    """
    dim = pc.dim
    n_out = cfg.cppn_num_outputs
    if n_out > 1 and pc.channels is not None:
        # heads schema: one channel per (proj, head) role + 2 residual
        # roles + rest.  Names are code-ordered to match pc.channels.
        node_names = [f"r{j}" for j in range(n_out)]
    else:
        node_names = ["k", "q", "v", "rest"][:n_out]
    cppn = create_torch_cppn(
        genome=genome,
        config=neat_cfg,
        leaf_names=[f"c{i}" for i in range(dim)],
        node_names=node_names,
        output_mode="tensor" if n_out > 1 else "auto",
    )  # CPU
    cppn_opt = torch.optim.SGD(cppn.parameters(), lr=cfg.cppn_lr)

    phen = build_phenotype(cfg)  # on `device`

    # --- meta-training over cppn_iters ---
    if cfg.meta_loss == "maml":
        # Second-order (FOMAML): minimise the post-adaptation task loss,
        # backpropagated through the inner SGD steps (detached inner grads).
        for _ in range(cfg.cppn_iters):
            substrate = _substrate_for(sgd_ep, pc, cfg)
            W_init = encode(cppn, pc, substrate).to(device)   # grad -> cppn
            loss = maml_meta_loss(phen, sgd_ep, W_init, pc,
                                  cfg.sgd_steps, cfg.sgd_lr, device)
            cppn_opt.zero_grad()
            loss.backward()
            cppn_opt.step()
    else:
        # First-order (delta): minimise ||W_after - W_init||^2 with W_after
        # detached -- the CPPN only feels where the weights landed.
        #
        # Two weightings (cfg.meta_loss_weight):
        #   "mean"      -- mean over all coordinates.  Tiny tensors (e.g. a
        #                  3-value gate) get ~N/3 * less gradient than a
        #                  24x24 projection, so they barely learn.
        #   "per_param" -- mean of per-tensor squared deltas.  Every parameter
        #                  tensor contributes equally, so small tensors like
        #                  architecture gates learn on the same timescale as
        #                  large weight matrices.
        #
        # cfg.gate_meta == "task": swap the gate's delta signal for the
        # post-adaptation task-loss gradient (see below in the loop).
        # cfg.gate_task_scale damps the swap: scale=1.0 is the full task
        # signal, 0.0 is pure delta; in between the gate feels
        #   (1-s) * delta_term + s * task_term
        # Pure task (s=1) over-commits the gate to one branch per task and
        # overfits the branch choice, so a damped blend is the default
        # experiment.
        gate_idx = None
        for _n, name in enumerate(pc.names):
            if name == "gate":
                gate_idx = _n
                break
        gate_slice = (pc.offsets[gate_idx], int(np.prod(pc.shapes[gate_idx]))) \
            if gate_idx is not None else None
        gate_scale = (float(cfg.gate_task_scale)
                      if cfg.gate_meta == "task" and gate_slice is not None
                      else 0.0)
        use_task_gate = gate_scale > 0.0
        for _ in range(cfg.cppn_iters):
            substrate = _substrate_for(sgd_ep, pc, cfg)
            W_init = encode(cppn, pc, substrate).to(device)   # [N], grad -> cppn (CPU)
            load_param_vector(phen, pc, W_init)
            sgd_adapt(phen, sgd_ep, cfg.sgd_steps, cfg.sgd_lr, device,
                      optimizer=cfg.in_context_optimizer, adam_lr=cfg.adam_lr,
                      sched=cfg.adapt_sched)
            if cfg.meta_loss_weight == "per_param":
                # per-tensor squared delta, equal weight per tensor
                wa_parts = [p.detach().reshape(-1) for p in phen.parameters()]
                wi_parts = [W_init[o:o + int(np.prod(s))]
                            for o, s in zip(pc.offsets, pc.shapes)]
                if use_task_gate:
                    off, size = gate_slice
                    gate_delta_mean = (((wi_parts[gate_idx] -
                                         wa_parts[gate_idx]) ** 2).mean())
                    epd = _ep_on_device(sgd_ep, device)
                    g_gate = torch.autograd.grad(
                        task_ce_loss(phen, epd), phen.gate)[0].detach()
                    # gate term inside the per-tensor mean: its weight is
                    # 1/T; the blend is (1-s)*delta + s*task, so multiply
                    # the replacement by 1/T too.
                    gate_term = ((1.0 - gate_scale) * gate_delta_mean
                                 + gate_scale
                                 * ((g_gate.reshape(-1)
                                     * W_init[off:off + size]).sum()
                                    / len(wa_parts)))
                    terms = [((w - i) ** 2).mean()
                             for _i, (w, i) in enumerate(zip(wa_parts, wi_parts))
                             if _i != gate_idx]
                    loss = torch.stack([*terms, gate_term]).mean()
                else:
                    loss = torch.stack([((w - i) ** 2).mean()
                                        for w, i in zip(wa_parts, wi_parts)]).mean()
            else:
                W_after = param_vector(phen, pc)       # on `device`, detached
                delta = W_after - W_init
                if use_task_gate:
                    # Blend between the two endpoints:
                    #   s=0 -> mean_all(delta^2)                        (pure delta)
                    #   s=1 -> mean_{non-gate}(delta^2) + dot(g, W_gate) (pure task,
                    #          as shipped in the first gate_meta=task run)
                    #   loss = (1-s)*mean_all + s*(mean_non_gate + dot)
                    off, size = gate_slice
                    epd = _ep_on_device(sgd_ep, device)
                    g_gate = torch.autograd.grad(
                        task_ce_loss(phen, epd), phen.gate)[0].detach()
                    n_all = delta.numel()
                    n_ng = n_all - size
                    part_all = (delta * delta).sum() / n_all
                    ng = torch.cat([delta[:off], delta[off + size:]])
                    part_ng = (ng * ng).sum() / n_ng
                    dot = (g_gate.reshape(-1) * W_init[off:off + size]).sum()
                    loss = ((1.0 - gate_scale) * part_all
                            + gate_scale * (part_ng + dot))
                else:
                    loss = (delta * delta).mean()
            # NaN guard: if the inner adaptation diverged (loss/W_after non-
            # finite), the delta loss is NaN and stepping the CPPN with it
            # NaNs the CPPN's own weights, which then makes EVERY genome
            # encode the "all-background" prediction and freezes the whole
            # run's fitness at the background fraction. Skip the meta-update
            # (leave the CPPN at its current weights) instead.
            if not torch.isfinite(loss):
                cppn_opt.zero_grad()
                continue
            cppn_opt.zero_grad()
            loss.backward()
            cppn_opt.step()

    # --- evaluation on the shared eval task sample ---
    # CHALLENGE PROTOCOL: every eval episode is a challenge-protocol episode
    # (make_challenge_episode): the phenotype is SGD-adapted on ALL of the
    # task's train demo pairs, then scored on how close its prediction of the
    # task's REAL test output is (cell accuracy vs task.test[0][1]).  The
    # episode's query_in IS the test input and its target IS the test output,
    # so the per-episode adaptation (sgd_adapt on demo_in/demo_out) and the
    # accuracy readout below are the competition's scoring procedure.
    # cfg.es_encode: score the SUBDIVIDED phenotype (ES-HyperNEAT real
    # fitness).  Bias-pruned module regions contribute their verified
    # constant, live regions the live CPPN response; a CPPN that flattens a
    # region is scored on what the pruned architecture actually does.
    phen_eval = build_phenotype(cfg)
    es_fn = None
    if cfg.es_encode:
        from experiments.es_hyperneat_lib import es_encode as es_fn  # noqa: F811
    accs = []
    es_bias_frac = []
    for ep in eval_eps:
        substrate = _substrate_for(ep, pc, cfg)
        with torch.no_grad():
            if es_fn is not None:
                W_init, st = es_fn(cppn, pc, substrate,
                                   max_depth=cfg.es_max_depth,
                                   var_eps=cfg.es_var_eps,
                                   prune_tol=cfg.es_prune_tol)
                es_bias_frac.append(st["bias_frac"])
                W_init = W_init.to(device)
            else:
                W_init = encode(cppn, pc, substrate).to(device)
        load_param_vector(phen_eval, pc, W_init)
        sgd_adapt(phen_eval, ep, cfg.eval_sgd_steps, cfg.sgd_lr, device,
                  optimizer=cfg.in_context_optimizer, adam_lr=cfg.adam_lr,
                  sched=cfg.adapt_sched)
        accs.append(episode_accuracy(phen_eval, ep, device))
    mean_bf = float(np.mean(es_bias_frac)) if es_bias_frac else None
    if es_bias_frac and not return_bias_frac:
        ES_FITNESS_STATS.setdefault("bias_fracs", []).append(mean_bf)

    if not accs:
        return (0.0, mean_bf) if return_bias_frac else 0.0
    if cfg.fitness == "trimmed" and len(accs) >= 5:
        fit = float(np.mean(sorted(accs)[1:-1]))
    elif cfg.fitness != "mean":
        raise ValueError(f"unknown fitness mode {cfg.fitness!r}")
    else:
        fit = float(np.mean(accs))
    return (fit, mean_bf) if return_bias_frac else fit


# ---------------------------------------------------------------------------
# Parallel per-generation evaluation (neat.ParallelEvaluator-style pool).
# ---------------------------------------------------------------------------
def _parallel_eval_one(args):
    """Worker entry point: full per-genome pipeline for one genome.

    Runs in a Pool worker process (fork start method on Linux, so the parent's
    imported modules are inherited).  The device is resolved INSIDE the worker
    (cfg.device_str is None in the parent; resolve_device() is lazy and cached
    per-process, so the first call in the worker initializes CUDA legally).
    evaluate_genome is a pure function of (genome, ctx), so order-independence
    holds; ES bias-fraction stats are returned alongside the fitness and merged
    back by the parent (worker processes cannot mutate the parent's globals).
    """
    genome, ctx = args
    # Lazy device resolution inside the worker (see device_str comment).
    if ctx.get("device_str") is None:
        ctx["device_str"] = str(ctx["cfg"].resolve_device())
    fit, bias_frac = evaluate_genome(
        genome, ctx["neat_cfg"], ctx["pc"], ctx["sgd_ep"],
        ctx["eval_eps"], ctx["cfg"], torch.device(ctx["device_str"]),
        return_bias_frac=True,
    )
    return fit, bias_frac


def _parallel_evaluate(genomes, neat_cfg, pc, sgd_ep, eval_eps, cfg, gen) -> None:
    """Evaluate all genomes concurrently via a multiprocessing.Pool.

    neat-python 2.x ships neat.ParallelEvaluator, but its Pool is created
    per evaluate() call and its eval_function signature cannot carry the
    per-generation task context without module-global mutation.  Instead we
    use the same primitive directly (multiprocessing.Pool.apply_async, one
    job per genome) with a reusable pool:

      * per-generation task sampling stays in the PARENT (fair comparison:
        every genome sees the same SGD task + eval set),
      * each worker gets (genome, ctx) explicitly -- no fork-inheritance
        assumptions about mutable state,
      * fitness is written back in genome order, identical to the sequential
        loop; the only difference is wall-clock,
      * workers run with OMP_NUM_THREADS=1 (set at import) so N workers do
        not oversubscribe CPU threads; phenotype adaptation is GPU-bound
        anyway (one process per worker, serialized by the driver).

    maxtasksperchild bounds worker memory drift over 100+ generations.
    """
    import multiprocessing as mp

    def _init_worker():
        # Cap per-worker BLAS/OpenMP threads: N parallel workers each grabbing
        # all cores would oversubscribe and SLOW the run (phenotype adaptation
        # is GPU-bound; CPU work here is CPPN forward + ES encode, single-op).
        import os
        for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ.setdefault(v, "1")

    ctx = {
        "neat_cfg": neat_cfg, "pc": pc, "sgd_ep": sgd_ep,
        "eval_eps": eval_eps, "cfg": cfg,
        # Pass the config's device STRING, resolved inside the worker:
        # calling cfg.resolve_device() here would initialize CUDA in the
        # parent before fork (hang).  resolve_device() is lazy and cached
        # per-process, so workers pick up the same "auto" decision safely.
        "device_str": None,
    }
    pool = globals().get("_PARALLEL_POOL")
    if pool is None:
        pool = mp.Pool(processes=min(cfg.parallel_workers, len(genomes)),
                       maxtasksperchild=20, initializer=_init_worker)
        globals()["_PARALLEL_POOL"] = pool
    jobs = [pool.apply_async(_parallel_eval_one, ((genome, ctx),))
            for _gid, genome in genomes]
    bias_fracs = []
    for job, (_gid, genome) in zip(jobs, genomes):
        try:
            fit, bf = job.get(timeout=7200)  # 2 h cap per genome
        except Exception as e:  # keep the population alive, as sequential does
            fit, bf = 0.0, None
            print(f"  [gen {gen}] genome {_gid} parallel failed: {e}")
        genome.fitness = fit
        if bf is not None:
            bias_fracs.append(bf)
    if bias_fracs:
        ES_FITNESS_STATS.setdefault("bias_fracs", []).extend(bias_fracs)


# ---------------------------------------------------------------------------
# Outer NEAT loop driver.
# ---------------------------------------------------------------------------
def make_evaluator(cfg: Config):
    neat_cfg = build_neat_config(cfg)
    # NOTE: do NOT call cfg.resolve_device() here.  In parallel mode the
    # parent must stay CUDA-free until the pool forks (line 2064 used to
    # touch CUDA via resolve_device(), causing the fork hang).  The device
    # is resolved lazily inside each worker (line 2036 device_str is computed
    # at ctx build time, which happens INSIDE the worker process for the
    # parallel path).  For the serial path, resolve_device() is called
    # directly in evaluate_genome().
    device = None  # resolved per-worker or per-call, not here

    # The CPPN lives on CPU, so its substrate is built on CPU too.
    # The encoded vector is moved to `device` (differentiable) for the loss.
    # Build the template phenotype on CPU.  The parent must NOT initialize
    # CUDA before the pool forks: forked workers inherit the parent's memory
    # image and cannot re-initialize a CUDA context ("Cannot re-initialize
    # CUDA in forked subprocess"), which deadlocks the run.  The template is
    # only used here for parameter names/shapes (n_types, build_param_coords),
    # all device-agnostic; the per-genome phenotype is built inside the
    # workers, where CUDA init is legal.
    _dev_backup = cfg.device
    try:
        cfg.device = "cpu"
        template = build_phenotype(cfg)
    finally:
        cfg.device = _dev_backup
    n_types = len({_layer_type(n) for n, _ in template.named_parameters()})
    schema = cfg.coord_schema
    if schema == "auto":
        # pure_attn: kqv-aware schema, so the key/query/value projection
        # matrices get their own substrate regions (matches the 4-output
        # CPPN: one channel per k/q/v plus "rest").  With residual mixing
        # ON, auto upgrades to the heads schema (per-head channels require it).
        if cfg.phenotype == "pure_attn":
            schema = "heads" if cfg.attn_residual_mix else "kqv"
        else:
            # A/B evidence (5 gens, seed 0, grid 10, dim 24): layer-aware clearly
            # wins for the mixed phenotype (4 types: .65 vs .43 winner) and
            # clearly LOSES for deltanet (3 types: .35 vs .65), because two of the
            # five substrate axes are near-constant when few types exist.  The
            # threshold is a heuristic calibrated on that single-seed comparison;
            # raise it (always-flat) if more seeds confirm the 3-type result.
            schema = "layer" if n_types >= 4 else "flat"
    if schema == "heads":
        if cfg.phenotype != "pure_attn":
            raise ValueError("the heads schema currently supports only the "
                             f"pure_attn phenotype (got {cfg.phenotype!r})")
        if not cfg.attn_residual_mix:
            raise ValueError("the heads schema requires --attn-residual-mix "
                             "(residual roles own channels 3H and 3H+1)")
        expected_out = 3 * cfg.attn_heads + 3     # q/k/v per head + 2 res + rest
        if cfg.cppn_num_outputs != expected_out:
            raise ValueError(
                f"heads schema needs cppn_num_outputs == 3*heads+3 == "
                f"{expected_out} (got {cfg.cppn_num_outputs})")
    if cfg.phenotype == "pure_attn" and schema not in ("kqv", "heads"):
        if cfg.attn_residual_mix:
            raise ValueError(
                "attn_residual_mix requires the heads schema (residual "
                "coordinates need their own channels)")
        raise ValueError(
            "pure_attn requires the kqv substrate schema "
            f"(got {schema!r})")
    if cfg.es_encode and schema != "heads":
        raise ValueError(
            "--es-encode requires the heads schema (per-coordinate CPPN "
            f"channels); got schema={schema!r}, phenotype={cfg.phenotype!r}. "
            "Use --phenotype pure_attn --attn-residual-mix.")
    pc = build_param_coords(template, cfg.substrate_dim, torch.device("cpu"),
                            schema=schema)

    store = ARCStore.load(cfg.grid_size, seed=cfg.seed)
    if len(store.eligible) < 1 + cfg.n_eval:
        raise RuntimeError(
            f"Only {len(store.eligible)} eligible ARC tasks (grid<= {cfg.grid_size}); "
            f"need at least {1 + cfg.n_eval}.")

    print(f"Phenotype: {cfg.phenotype}  |  params: {pc.flat_size}  "
          f"(channels={cfg.channels}, attn_dim={cfg.attn_dim}, "
          f"S={cfg.grid_size}, out={cfg.out_channels})")
    resolved = f" (auto, {n_types} layer types)" if cfg.coord_schema == "auto" else ""
    print(f"Substrate: dim={cfg.substrate_dim}  schema={schema}{resolved}  "
          f"mode={'dynamic (task stats)' if cfg.dynamic_substrate else 'fixed'}  "
          f"radius={cfg.substrate_radius}")
    print(f"Eligible ARC tasks: {len(store.eligible)}  |  pop={cfg.pop_size}  "
          f"cppn_hidden={cfg.cppn_num_hidden}  device={cfg.device}")

    state = {"gen": 0}

    # Fixed eval set: sampled once, reused for every generation so the
    # selection signal is stable.  The SGD task still varies per generation
    # but never collides with an eval task.
    fixed_eval = None
    fixed_eval_ids = set()
    if cfg.fixed_eval:
        fixed_rng = random.Random(cfg.seed + 99991)
        fixed_eval = sample_fixed_eval(store, cfg, fixed_rng)
        fixed_eval_ids = {e.task_id for e in fixed_eval}
        print(f"Fixed eval set ({len(fixed_eval)} tasks): "
              f"{[e.task_id for e in fixed_eval]}")

    def eval_genomes(genomes, config):
        state["gen"] += 1
        gen = state["gen"]
        ES_FITNESS_STATS.pop("bias_fracs", None)
        rng = random.Random(cfg.seed + gen * 7919)
        if fixed_eval is not None:
            sgd_ep = sample_sgd_task(store, cfg, rng, fixed_eval_ids)
            eval_eps = fixed_eval
        else:
            sgd_ep, eval_eps = sample_tasks(store, cfg, gen, rng)
        # Per-generation task sampling happens HERE (parent), so every genome
        # sees the same SGD task + eval set -- fair comparison preserved even
        # under parallel_workers > 1.
        if cfg.parallel_workers > 1:
            _t0 = time.time()
            _parallel_evaluate(genomes, neat_cfg, pc, sgd_ep, eval_eps, cfg, gen)
            dt = time.time() - _t0
        else:
            t0 = time.time()
            for genome_id, genome in genomes:
                try:
                    fit = evaluate_genome(genome, neat_cfg, pc, sgd_ep,
                                          eval_eps, cfg, cfg.resolve_device())
                except Exception as e:  # keep the population alive on any genome error
                    fit = 0.0
                    print(f"  [gen {gen}] genome {genome_id} failed: {e}")
                genome.fitness = fit
            dt = time.time() - t0
        fits = [g.fitness for _, g in genomes]
        best = max(fits) if fits else 0.0
        print(f"[gen {gen}] sgd_task={sgd_ep.task_id} eval={[e.task_id for e in eval_eps]} "
              f"best={best:.4f} mean={np.mean(fits):.4f} ({dt:.1f}s)")
        if gen % cfg.log_every == 0 and best > 0:
            print(f"    tasks solved (acc>0.99): "
                  f"{sum(1 for a in fits if a > 0.99)}/{len(fits)}")
        if ES_FITNESS_STATS.get("bias_fracs"):
            bfs = ES_FITNESS_STATS["bias_fracs"]
            print(f"    ES encode: bias_frac mean {np.mean(bfs):.3f} "
                  f"min {np.min(bfs):.3f} max {np.max(bfs):.3f} "
                  f"(n={len(bfs)} genomes)")

    population = neat.Population(neat_cfg)
    return population, eval_genomes, neat_cfg


def run(cfg: Config):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)
    # Parallel mode: the parent must stay CUDA-free (forking a
    # CUDA-initialized parent deadlocks the workers), so the device is
    # resolved INSIDE each pool worker instead.  Serial mode has no fork,
    # so resolving here is safe.
    if cfg.parallel_workers > 1:
        print(f"Using device: {cfg.device} (resolved inside pool workers)")
    else:
        print(f"Using device: {cfg.resolve_device()}")

    population, eval_genomes, neat_cfg = make_evaluator(cfg)

    population.add_reporter(neat.StdOutReporter(True))
    stats = neat.StatisticsReporter()
    population.add_reporter(stats)

    n = max(1, cfg.generations)

    # Per-generation checkpoint of the best genome SEEN SO FAR (raw fitness,
    # the value the NEAT reporter prints). `population.run` only returns/saves
    # the winner at the very end, so an interrupted multi-hour run otherwise
    # loses everything; this makes every completed generation recoverable.
    best_seen = {"fit": -1.0, "genome": None}

    def eval_genomes_ck(genomes, config):
        eval_genomes(genomes, config)
        for _id, genome in genomes:
            if genome.fitness is not None and genome.fitness > best_seen["fit"]:
                best_seen["fit"] = genome.fitness
                best_seen["genome"] = genome
        if best_seen["genome"] is not None:
            import pickle
            ckpt = os.path.join(_PROJECT_DIR, cfg.save_name + ".ckpt")
            with open(ckpt, "wb") as f:
                pickle.dump(best_seen["genome"], f)

    winner = population.run(eval_genomes_ck, n=n)

    if winner is None:
        print("No winner returned.")
        return None
    print("\n=== Done ===")
    print("Winner fitness:", winner.fitness)
    print("Winner genome:")
    print(winner)

    # Persist the winner for downstream inspection.
    import pickle
    out = os.path.join(_PROJECT_DIR, cfg.save_name)
    with open(out, "wb") as f:
        pickle.dump(winner, f)
    print(f"Saved winner genome -> {out}")
    return winner


def smoke(cfg: Config):
    """Tiny end-to-end check: 1 generation, few genomes, few steps."""
    import dataclasses
    cfg2 = dataclasses.replace(
        cfg,
        cppn_iters=2, sgd_steps=6,
        n_eval=2, eval_sgd_steps=4,
        pop_size=min(3, cfg.pop_size), cppn_num_hidden=6, generations=1,
        log_every=1,
    )
    print("Smoke test config:", cfg2)
    run(cfg2)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None):
    ap = argparse.ArgumentParser(description="CPPN -> phenotype weight-delta ARC meta-training")
    ap.add_argument("--smoke", action="store_true", help="tiny 1-gen smoke test")
    ap.add_argument("--generations", type=int, default=0, help="outer generations (0 = smoke default)")
    ap.add_argument("--pop-size", type=int, default=12)
    ap.add_argument("--parallel-workers", type=int, default=1,
                    help="evaluate this many genomes concurrently per generation "
                         "(neat.ParallelEvaluator-style multiprocessing pool; "
                         "1 = sequential). Task sampling stays parent-side, so "
                         "fitness semantics are unchanged -- wall-clock only.")
    ap.add_argument("--cppn-hidden", type=int, default=14)
    ap.add_argument("--cppn-outputs", type=int, default=0,
                    help="CPPN output channels (0 = auto: 4 for pure_attn "
                         "(k/q/v/rest), 1 otherwise)")
    ap.add_argument("--grid-size", type=int, default=15)
    ap.add_argument("--phenotype", type=str, default="mixed",
                    choices=["conv", "attn", "deltanet", "mixed", "gated",
                             "pure_attn", "cmm"],
                    help="phenotype architecture the CPPN encodes; 'gated' = "
                         "parallel deltanet+attention+conv branches with a "
                         "CPPN-encoded per-task architecture gate; "
                         "'pure_attn' = plain attention stack with separate "
                         "k/q/v projections, encoded by a 4-output CPPN "
                         "(one channel each for k, q, v, and the rest); "
                         "'cmm' = recurrent Continuous Memory Machine core "
                         "(ported from dgx-trader scripts/cmm_fast.py)")
    ap.add_argument("--channels", type=int, default=8)
    ap.add_argument("--attn-dim", type=int, default=48)
    ap.add_argument("--attn-heads", type=int, default=4)
    ap.add_argument("--attn-layers", type=int, default=2)
    ap.add_argument("--max-demos", type=int, default=3)
    ap.add_argument("--cppn-iters", type=int, default=6)
    ap.add_argument("--sgd-steps", type=int, default=12)
    ap.add_argument("--eval-sgd-steps", type=int, default=6)
    ap.add_argument("--adapt-sched", type=str, default="none",
                    choices=["none", "cosine", "linear"],
                    help="lr schedule over the adaptation steps: none (constant, "
                         "established protocol), cosine, or linear (both decay to "
                         "5%% of peak by the last step)")
    ap.add_argument("--n-eval", type=int, default=6)
    ap.add_argument("--fitness", choices=("mean", "trimmed"), default="mean",
                    help="aggregate of per-task eval accuracies for NEAT fitness")
    ap.add_argument("--dynamic-substrate", dest="dynamic_substrate",
                    action="store_true", default=None,
                    help="condition the CPPN query substrate on the task")
    ap.add_argument("--no-dynamic-substrate", dest="dynamic_substrate",
                    action="store_false",
                    help="use the fixed abstract substrate (original behaviour)")
    ap.add_argument("--substrate-dim", type=int, default=5,
                    help="CPPN coordinate dimensionality (5D layer-aware points)")
    ap.add_argument("--substrate-radius", type=float, default=0.25,
                    help="half-size of the per-task substrate shift window")
    ap.add_argument("--coord-schema", type=str, default="auto",
                    choices=["auto", "layer", "flat", "kqv", "heads"],
                    help="coordinate layout: auto (pure_attn -> kqv, or heads "
                         "with --attn-residual-mix; layer-aware if >=4 layer "
                         "types, else flat), layer, flat, kqv (k/q/v "
                         "projection regions), or heads (per-head q/k/v + "
                         "residual channels + frozen depth axis)")
    ap.add_argument("--sgd-lr", type=float, default=5e-2)
    ap.add_argument("--cppn-lr", type=float, default=5e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-name", type=str, default="cppn_arc_winner.pkl",
                    help="filename for the saved winner genome")
    ap.add_argument("--fixed-eval", dest="fixed_eval", action="store_true",
                    help="sample the eval task set once and reuse it every "
                         "generation (stable selection signal)")
    ap.add_argument("--meta-loss", type=str, default="delta",
                    choices=["delta", "maml"],
                    help="outer meta-loss: 1st-order weight delta or 2nd-order "
                         "FOMAML (backprop through the inner SGD steps)")
    ap.add_argument("--meta-loss-weight", type=str, default="mean",
                    choices=["mean", "per_param"],
                    help="delta-loss weighting: mean over all coordinates (default) "
                         "or equal weight per parameter tensor (lets tiny tensors "
                         "like architecture gates learn on equal footing)")
    ap.add_argument("--gate-meta", type=str, default="delta",
                    choices=["delta", "task"],
                    help="meta-signal for the gated phenotype's architecture gate: "
                         "delta (default) keeps it in the weight-delta loss; task "
                         "swaps it for the post-adaptation task-loss gradient")
    ap.add_argument("--gate-task-scale", type=float, default=0.5,
                    help="with --gate-meta task, blend factor s in (1-s)*delta + "
                         "s*task for the gate (1.0 = full task signal, 0.0 = pure "
                         "delta). Full task over-commits the branch choice; damp "
                         "toward delta if that happens.")
    ap.add_argument("--in-context-optimizer", type=str, default="sgd",
                    choices=["sgd", "adam"],
                    help="optimizer for in-context adaptation (inner SGD task and "
                         "eval): sgd (clipped, established protocol) or adam "
                         "(unclipped at --adam-lr). Adam lifts the fixed pop16-e12-s0 "
                         "genome 0.8544 -> 0.9837 at 300 steps on set-13 (2026-11-23).")
    ap.add_argument("--adam-lr", type=float, default=1e-2,
                    help="Adam lr when --in-context-optimizer adam (default 1e-2, "
                         "measured best; 1e-3 is worse)")
    ap.add_argument("--gated-branches", type=int, default=3, choices=[3, 4],
                    help="gated phenotype: 3 = memory/attention/conv (default, "
                         "original); 4 adds a global whole-grid linear branch "
                         "(counting/global-statistics aimed)")
    ap.add_argument("--cmm-dim", type=int, default=32,
                    help="cmm phenotype: memory width D (divisible by --cmm-heads)")
    ap.add_argument("--cmm-mem", type=int, default=8,
                    help="cmm phenotype: STM shift-register slots M")
    ap.add_argument("--cmm-ltm", type=int, default=4,
                    help="cmm phenotype: persistent long-term memory slots L")
    ap.add_argument("--cmm-heads", type=int, default=4,
                    help="cmm phenotype: heads in the memory-updater attention")
    ap.add_argument("--attn-residual-mix", dest="attn_residual_mix",
                    action="store_true", default=False,
                    help="pure_attn: give each block two CPPN-encoded residual "
                         "scalars (attention + FFN pre-add skips) instead of "
                         "the fixed 1.0; requires/implies the heads schema. "
                         "Encoded as range*sigmoid so residuals stay in [0, "
                         "res-mix-range] with init 1.0.")
    ap.add_argument("--res-mix-range", type=float, default=2.0,
                    help="upper bound of the encoded residual coefficient "
                         "(residual = range * sigmoid(encoded)); init sits at "
                         "range/2. Keep ~2 so a residual of 1.0 is reachable.")
    ap.add_argument("--es-encode", dest="es_encode", action="store_true",
                    default=False,
                    help="fitness pass encodes under ES-HyperNEAT response-"
                         "variance subdivision (experiments/es_hyperneat_lib."
                         "es_encode): module regions the CPPN cannot vary are "
                         "pruned to a verified constant, live regions keep "
                         "per-point weights. NEAT selects on the SUBDIVIDED "
                         "phenotype's accuracy — the real fitness of the ES "
                         "strategy. Requires the heads schema (pure_attn + "
                         "--attn-residual-mix). The meta-training loop is "
                         "unchanged (dense delta).")
    ap.add_argument("--es-max-depth", type=int, default=4,
                    help="ES subdivision depth cap (fitness pass)")
    ap.add_argument("--es-var-eps", type=float, default=1e-4,
                    help="sampled-variance threshold for the bias screen")
    ap.add_argument("--es-prune-tol", type=float, default=2e-3,
                    help="exhaustive max-deviation tolerance a region must "
                         "meet to be pruned to its mean")
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args(argv)
    dyn = Config().dynamic_substrate if args.dynamic_substrate is None else args.dynamic_substrate
    if args.phenotype == "pure_attn" and (args.attn_residual_mix
                                          or args.coord_schema == "heads"):
        default_outputs = 3 * args.attn_heads + 3   # q/k/v per head + 2 res + rest
    elif args.phenotype == "pure_attn":
        default_outputs = 4
    else:
        default_outputs = 1
    cppn_outputs = (args.cppn_outputs if args.cppn_outputs > 0
                    else default_outputs)

    if args.smoke:
        cfg = Config(grid_size=args.grid_size, max_demos=args.max_demos,
                     phenotype=args.phenotype, attn_dim=args.attn_dim,
                     attn_heads=args.attn_heads, attn_layers=args.attn_layers,
                     channels=args.channels, seed=args.seed, device=args.device,
                     dynamic_substrate=dyn, substrate_dim=args.substrate_dim,
                     substrate_radius=args.substrate_radius,
                     coord_schema=args.coord_schema,
                     gated_branches=args.gated_branches,
                     cmm_dim=args.cmm_dim, cmm_mem=args.cmm_mem,
                     cmm_ltm=args.cmm_ltm, cmm_heads=args.cmm_heads,
                     attn_residual_mix=args.attn_residual_mix,
                     res_mix_range=args.res_mix_range,
                     es_encode=args.es_encode,
                     es_max_depth=args.es_max_depth,
                     es_var_eps=args.es_var_eps,
                     es_prune_tol=args.es_prune_tol,
                     cppn_num_outputs=cppn_outputs,
                     parallel_workers=args.parallel_workers,
                     save_name=args.save_name)
        smoke(cfg)
        return

    cfg = Config(
        grid_size=args.grid_size, max_demos=args.max_demos,
        phenotype=args.phenotype, channels=args.channels,
        attn_dim=args.attn_dim, attn_heads=args.attn_heads,
        attn_layers=args.attn_layers,
        cmm_dim=args.cmm_dim, cmm_mem=args.cmm_mem,
        cmm_ltm=args.cmm_ltm, cmm_heads=args.cmm_heads,
        cppn_iters=args.cppn_iters, sgd_steps=args.sgd_steps,
        sgd_lr=args.sgd_lr, cppn_lr=args.cppn_lr,
        adapt_sched=args.adapt_sched,
        n_eval=args.n_eval, eval_sgd_steps=args.eval_sgd_steps,
        fitness=args.fitness,
        pop_size=args.pop_size, cppn_num_hidden=args.cppn_hidden,
        parallel_workers=args.parallel_workers,
        cppn_num_outputs=cppn_outputs,
        generations=args.generations, seed=args.seed, device=args.device,
        dynamic_substrate=dyn, substrate_dim=args.substrate_dim,
        substrate_radius=args.substrate_radius,
        coord_schema=args.coord_schema,
        gated_branches=args.gated_branches,
        attn_residual_mix=args.attn_residual_mix,
        res_mix_range=args.res_mix_range,
        es_encode=args.es_encode,
        es_max_depth=args.es_max_depth,
        es_var_eps=args.es_var_eps,
        es_prune_tol=args.es_prune_tol,
        save_name=args.save_name,
        fixed_eval=args.fixed_eval,
        meta_loss=args.meta_loss,
        meta_loss_weight=args.meta_loss_weight,
        gate_meta=args.gate_meta,
        gate_task_scale=args.gate_task_scale,
        in_context_optimizer=args.in_context_optimizer,
        adam_lr=args.adam_lr,
    )
    run(cfg)


if __name__ == "__main__":
    # Fork start method: pool workers inherit the parent's imported torch
    # state without re-executing this module's main(); spawn would re-import
    # and need CUDA re-init per worker (slower, more fragile).
    import multiprocessing as mp
    try:
        mp.set_start_method("fork")
    except RuntimeError:
        pass  # already set
    main()
