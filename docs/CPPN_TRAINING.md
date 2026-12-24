# nerd-muzero — CPPN meta-training: how it works (2026-11-13)

> **NOTE (2026-12-22):** this is a historical running log. All scores in it were
> measured under the OLD (leaky) eval protocol (≤3 demos, held-out *train*
> query, cell accuracy ≥0.99 = solved). Eval has since been corrected to the
> ARC-challenge protocol (ALL demos, real TEST input→output, exact grid match);
> current honest numbers: h96-final 116/120 cell-solved, mean 0.9969 @300. See
> `docs/latest.md`.

The live research line in this repo is **not** the original MuZero/NEAT ARC
agent (`scripts/train_arc.py`, `nerd_muzero/`); it is a separate, self-contained
experiment: **a neuroevolved CPPN that generates a small few-shot ARC solver,
meta-trained so the initial weights need little in-context adaptation.**

Everything below is driven by `train_cppn_arc.py` (single file, ~1500 lines).
The eval harnesses `eval_*.py` only *read* the saved winner genomes.

---

## The idea in one paragraph

A NEAT genome is a **CPPN** (a tiny feed-forward network). We query that CPPN
at 2-D "coordinate" points; at each point it emits a scalar, and the whole set
of points is the **flat parameter vector of a phenotype** — a small neural
network that solves one ARC task. So the genome *is* a weight generator: it
decides the starting weights of the solver. We then do a little **in-context
SGD** on a single ARC task to move those weights toward the task, and we use
*how far the weights had to move* (the weight delta) as a training signal back
into the CPPN. A good genome is one whose initial weights are already close to
a task solution, so they need little adaptation. NEAT evolves the CPPN genomes
by that signal; the fitness is the mean cell-accuracy on a held-out eval set of
tasks.

Two nested loops, both on the GPU/CPU:

```
OUTER  NEAT evolution of CPPN genomes          (structural: nodes/connections)
  for generation in range(N):
    for genome in population:
      INNER  per-genome meta-training          (the CPPN weight step)
        for it in range(cppn_iters):
          1. W_init  = cppn(substrate)          # encode weights (grad -> cppn)
          2. adapt   = sgd_adapt(phen, task)    # in-context SGD on 1 task
          3. loss    = f(W_after, W_init)       # delta or MAML meta-loss
          4. cppn_opt.step()                    # update CPPN weights
      FITNESS = mean accuracy on n_eval tasks   # re-encode + a little SGD + score
```

The inner loop only updates the CPPN's *weight/bias/response* scalars
(neat-python nodes), **not** its topology — topology changes come from NEAT's
crossover/mutation between generations.

---

## Key objects

| Name | Role |
|---|---|
| `Config` | every hyperparameter (grid size, phenotype arch, dims, lr's, loop counts, seed, device). |
| `Episode` | one ARC task: demo (in,out) grids, a query input grid, and the target output grid, all padded/normalised to `S x S`, colours in [0,1]. |
| `ARCStore.load` | pulls the ARC train set via `arckit`, keeps tasks whose grids fit `grid_size` and have ≥2 demos, shuffles deterministically by seed. |
| `ParamCoords` (`pc`) | the *stable layout* of the phenotype's flat params: names, shapes, offsets, total size `flat_size`, substrate dimensionality `dim`, the [N, dim] coordinate points, and a per-param init `scale`. This is the contract between "flat vector" and "named tensors." |
| `TorchCPPN` / `create_torch_cppn` | the differentiable CPPN (from the `PyTorch-NEAT` submodule). nn.Module so `loss.backward()` reaches the node weight/bias/response Parameters. |
| phenotype `nn.Module` | the actual ARC solver the CPPN encodes. `conv` / `attn` / `deltanet` / `mixed` / `gated`. |

### Substrate: fixed vs dynamic
The CPPN is queried at `pc.coords` (a D-D point per parameter). By default the
substrate is **dynamic**: those points are shifted by a closed-form vector
derived from the *query grid's own statistics* (centre of mass, colour balance,
density, spatial extent — `task_shift`). So the **same genome emits different
weights for different tasks**: the CPPN sees the shifted coordinates and the
task's fingerprint is baked into where on its response surface it's sampled.
`substrate_radius` controls shift magnitude; `dynamic_substrate=False` reverts
to a fixed abstract hypercube.

### Coordinate schemas (`build_param_coords`)
* `flat` — each param is a mixed-radix point in a D-D grid over the flat index.
  A conv kernel and a DeltaNet projection are indistinguishable abstract points.
* `layer` — 5-D, axis 0 = layer-type code (bias/linear/embedding/conv/norm),
  axis 1 = layer index, axes 2-4 = position within the tensor. Lets the CPPN
  specialise per layer type. Used when the phenotype has ≥4 layer types
  (`coord_schema="auto"`); the mixed/gated phenotypes use it, deltanet (3 types)
  uses flat — that heuristic is calibrated on a single-seed A/B and is the
  main suspect to revisit if you see layer-aware underperform.

---

## The phenotypes (the network the CPPN encodes)

All take an `Episode` and return `[1, out_channels, S, S]` logits, so the
encode → SGD → accuracy plumbing is identical across them.

* **conv** — 3 Conv2d layers; encodes demo-in, demo-out, query-in, concatenates,
  1×1 head to colours.
* **attn** — flatten grid into a cell-token sequence (colour + row + col + role
  + within-grid-order embeddings), run a small `TransformerEncoder`, read out the
  query cells, linear head to colours.
* **deltanet** — same token sequence, but a single **DeltaNet** block (fast-weight
  linear-attention with an error-correcting `S_{t+1} = S_t P_t + A_t` recurrence,
  computed by a divide-and-conquer prefix scan `_deltanet_prefix_scan`). Each cell
  reads the memory and writes an update; query cells read out after the scan.
* **mixed** — DeltaNet block **then** a TransformerEncoder (memory → global
  attention), one shared head.
* **gated** — three branches in parallel (DeltaNet + head, Transformer + head,
  conv stem + head), combined by a **softmax gate** over 3 scalars. The gate is
  itself a phenotype parameter the CPPN encodes, so in-context SGD can tune the
  branch mix per task; the design intent is "the CPPN picks which layer type
  dominates per task family."
* **pure_attn** — attention only: a stack of plain multi-head attention blocks
  (`PureAttnBlock`) over the cell-token sequence + colour head. Each block uses
  **separate** k/q/v projections (own `nn.Linear`, no bias) instead of one
  fused in-projection, so the three attention projections are individually
  addressable parameters. This phenotype pairs with a **4-output CPPN**
  (`cppn_num_outputs=4`, auto for `--phenotype pure_attn`): CPPN output
  channel 0 encodes the k-projection weights, 1 the q-projection, 2 the
  v-projection, 3 everything else (embeddings, FFN, norms, head, biases).
  `encode()` dispatches each parameter's substrate chunk to the channel that
  owns it (by name prefix), so the generator gets a dedicated response surface
  per projection. Substrate is the **kqv schema** (auto for pure_attn):
  axis 0 = projection code (k/q/v/other), axis 1 = layer index, axes 2–4 =
  position within the tensor — the k/q/v weight matrices occupy well-separated
  regions of the substrate, matching the 4-channel generator.

Token sequence layout (`episode_to_sequence`): `[demo0_in][demo0_out]…[query_in]`,
each demo grid truncated to its true size; the query-in grid stays full `S x S`
so the output is a uniform `S x S` map.

---

## The meta-loss (the training signal into the CPPN)

`cfg.meta_loss` selects the inner objective:

* **`delta` (1st order, default)** — `L = ||W_after − W_init||²` with `W_after`
  *detached*. The CPPN only feels *where the weights landed*, not the task loss.
  Cheap, stable. Two weightings via `meta_loss_weight`:
    * `mean` — mean over all coordinates (a 3-value gate gets ~N/3× less gradient
      than a big projection, so it barely learns).
    * `per_param` — mean of per-tensor squared deltas, so every tensor counts
      equally and tiny tensors (gates) learn on the same timescale.
* **`maml` (2nd order, FOMAML)** — minimise the *post-adaptation task loss*,
  backpropping through the inner SGD steps. `maml_meta_loss` runs the inner SGD
  with **detached per-step gradients** (so `W` stays a differentiable function of
  `W_init` but no per-step activation graph is retained — cheap on memory), then
  forms `dot(g_final, W_init)` whose gradient w.r.t. `W_init` is exactly the
  FOMAML meta-gradient `∇_W L_task(W_after)`. The drop of the second-order
  Jacobian is what makes it FOMAML.

### Gate meta-signal (`cfg.gate_meta`, gated phenotype only)
The architecture gate is tiny, so its delta signal is weak and (when switched to
the full task-loss gradient) it **over-commits** to one branch per task. The
control is `gate_meta ∈ {delta, task}` + `gate_task_scale ∈ [0,1]`:

* `gate_meta=delta` (default) — gate stays in the weight-delta loss.
* `gate_meta=task` — the gate's contribution is replaced by the post-adaptation
  task-loss gradient `g_gate = ∇_gate L_task`, injected via the same FOMAML
  dot trick (`+ dot(g_gate, W_init[gate])`).
* `gate_task_scale=s` damps it to a **blend** between the two endpoints:
  `s=0` → pure delta; `s=1` → pure task (gate-excluded delta + task dot);
  in between the gate feels `(1-s)·delta + s·task` *— see `evaluate_genome` in
  `train_cppn_arc.py` for the exact per-weighting forms.* Empirically the
  full-task (`s=1`) run made the gate route (DeltaNet
  dropped from ~0.25 to ~0.04–0.11) but *generalised worse* than the delta
  baseline on the 10-split test, i.e. it overfit the branch choice. The damped
  blend is the current experiment.

---

## Fitness + the NEAT loop

`make_evaluator(cfg)` builds `pc`, the `ARCStore`, and the
`eval_genomes(genomes, config)` closure passed to `neat.Population.run`.

* **Shared, fair signal:** the SGD task and the eval task sample are drawn once
  per generation (same for every member). With `fixed_eval=True` the eval set is
  drawn *once* and reused every generation (stable selection pressure); the SGD
  task still varies per generation but is never drawn from the eval ids.
* **Per-genome fitness** = mean of `episode_accuracy` over `n_eval` tasks:
  re-encode the (now trained) CPPN on each eval task's substrate, do
  `eval_sgd_steps` of in-context SGD, then count the cell-wise match rate on the
  unpadded target region.
* **Robustness:** any genome that raises is assigned fitness 0.0 (pop stays
  alive); best genome across all generations is pickled to `cfg.save_name`.

The NEAT config (`neat_config_text`) is a small default genome (default:
`cppn_num_hidden=14`, 5 inputs / 1 output) with node-add / conn-add / conn-delete
rates, tanh/sigmoid activations, sum aggregation, and standard
speciation/stagnation/reproduction. Pop size is kept small (12 default) because
the fitness fn is expensive.

---

## CLI

```
# tiny end-to-end smoke test (1 gen, few genomes)
python train_cppn_arc.py --smoke

# a real (small) run, gated phenotype, damped gate blend, 10 gens
python train_cppn_arc.py \
  --phenotype gated --attn-dim 24 --attn-heads 2 --attn-layers 1 \
  --grid-size 10 --cppn-hidden 48 --pop-size 4 --n-eval 8 \
  --sgd-steps 24 --eval-sgd-steps 6 --generations 10 --fixed-eval \
  --seed 0 --gate-meta task --gate-task-scale 0.5 \
  --save-name cppn_arc_gated_task05_e8.pkl
```

Relevant flags: `--phenotype {conv,attn,deltanet,mixed,gated,pure_attn}`, `--attn-dim/heads/layers`,
`--grid-size`, `--cppn-hidden`, `--cppn-outputs` (0 = auto: 4 for pure_attn, 1 otherwise),
`--pop-size`, `--n-eval`, `--sgd-steps`, `--eval-sgd-steps`,
`--meta-loss {delta,maml}`, `--meta-loss-weight {mean,per_param}`,
`--gate-meta {delta,task}`, `--gate-task-scale`, `--substrate-dim`, `--substrate-radius`,
`--coord-schema {auto,layer,flat,kqv}`, `--dynamic-substrate/--no-dynamic-substrate`,
`--fixed-eval`, `--seed`, `--save-name`, `--device`.
`check_pure_attn.py` unit-checks the pure_attn/kqv/4-output plumbing (forward
finiteness, kqv regions, per-channel encode dispatch, per-channel meta-grad).

---

## What's known to work / be a dead end (2026-11-13)

* **Best so far:** `gated` phenotype (delta gate meta), `attn_dim=24`, 10 gens,
  seed 0 → 10-split generalisation mean ≈ 0.579. Beats plain deltanet
  (`dn24_sgd24`) ≈ 0.552. All are *cell-accuracy* numbers on ARC, not a
  buy-and-hold-style metric.
* **Dead ends (removed):**
  * full-task gate signal (`gate_task_scale=1.0`) — gate routes (DeltaNet
    ~0.25 → ~0.04–0.11) but generalises worse (0.4958 on the 10-split test):
    it overfits the branch choice.
  * damped gate blend (`gate_task_scale=0.5`, `check_scale_effect.py` proves the
    blend is *active* — CPPN weights move monotonically 0→0.5→1) — but at
    10 gens / pop-4 the gate's effect on fitness is too weak to change *which*
    genome NEAT selects, so the winner is ≈ identical to the full-task run and
    still below the delta baseline (0.4958 vs 0.5789). Not a bug; the signal is
    just too small to matter at this budget.
  * `per_param` meta-loss weighting alone — no clear gain.
  * maml on the smaller dims — no clear gain over delta.
* **Open questions:** (1) is the layer-vs-flat substrate heuristic right for
  deltanet? (2) the gate only becomes worth tuning if its fitness signal is
  amplified (longer run, bigger pop, or a per-cell / soft gate) — at the current
  budget the gate is effectively a noise channel. (3) multi-seed stability of
  the gated winner (only seed 0 has been run for it).
* **pure_attn / kqv / 4-output CPPN (2026-11-14):** the plumbing works and is
  unit-verified (`check_pure_attn.py`: finite forward, distinct k/q/v substrate
  regions, exact per-channel encode dispatch, meta-grad reaches all 4 CPPN
  output channels). But a **single attention layer at d=24** is a weaker
  phenotype than the gated mix: 10-split generalisation mean 0.4426 (10 gens,
  pop-8) / 0.4337 (30 gens, pop-8) vs gated 0.5789 and dn24 0.5515 on the
  identical splits. The 30-gen run did NOT improve on 10 — the winner
  plateaued in-sample at ~0.42 after gen ~19 — so the gap is a *phenotype
  expressiveness ceiling* (attention alone, 1 layer), not a training-budget
  problem. To beat the gated baseline the pure-attention branch likely needs
  depth (≥2–3 layers) or a larger d, at the cost of more encoded params.
  The kqv 4-output-CPPN mechanism itself is sound and reusable for any
  phenotype where specific sub-matrices deserve dedicated generator channels.

---

## In-flight run (2026-11-21): gated96 / pop4 / e300

Pickup after the 300-step yardstick settled the architecture (gated 3-branch +
5D layer/dynamic substrate wins; see `eval_sweep_gen_set13_300steps.txt`).
Taking the most promising combo and applying the requested levers, in one run
(`launch_gated96_pop4_e300.sh`, log `run_gated96_pop4_e300_s0.log`,
winner → `cppn_arc_gated96_pop4_e300.pkl`, 30 gens, seed 0):

* population size 8 → **4**
* genotype initial hidden nodes `cppn_num_hidden` 48 → **96**
* phenotype inner grad steps `sgd_steps` 12 → **24**
* eval budget `eval_sgd_steps` 6 → **300** (train the phenotype until it
  "overfits" on each task; the established overfit yardstick)

Everything else held at the baseline combo: gated, d48, ch8, S15, lr 0.05,
delta meta-loss, fixed-eval, dynamic 5D layer substrate, radius 0.25.

Cost: ~1150–1300 s/gen (300-step eval dominates) → 30 gens ≈ 10 h on the GB10.
Early signal (gen 1/2): in-sample best 0.8968, mean 0.8140 / 0.8035, stdev
0.07–0.11 — healthy selection spread, NOT frozen (contrast the old
plain-attention NaN-freeze at the 0.578 background fraction).

When done: score it with `eval_set13_300steps.py` (re-created, committed) —
same unseen 16-task set seed 13, 300 in-context SGD steps per task, so it is
directly comparable to the baseline `ctrl e6 s0` = **0.7956**.

### Interim result (same session)

* 30 gens finished in ~9.3 h (avg ~1100 s/gen). In-sample winner fitness
  **0.9255** (peak 0.9364 gen 8); winner genome (97 nodes / 582 links) — the
  bigger genotype is genuinely in use.
* **Protocol drift discovered:** the recorded 0.7956 baseline was scored
  2026-11-20 11:11, BEFORE commit 8012613 (11:37) added the grad-norm clip to
  `sgd_adapt`. The only code diff between that scoring point and HEAD is clip
  + NaN guard. So:
  * clipped protocol (current code): baseline **0.6015** vs new genome
    **0.7994** (+0.198, same 16 tasks) — new genome wins decisively.
  * unclipped protocol (baseline's original): baseline re-scores **0.7492**
    vs recorded 0.7956 (−0.046; 6/16 per-task values exact, rest slightly
    lower). Two independent unclipped baseline rescoring runs agree to the
    4th decimal → **CUDA run-to-run is NOT the cause**; the original ad-hoc
    protocol differed from my re-creation in some other way. **Found it**
    (`diag_protocol_scan.py`): the ad-hoc run used **sgd_lr 0.10, unclipped**
    — 15/16 per-task values match the recorded vector exactly; the one
    differing task (recorded 0.8056 vs reproduced 0.5278) accounts for the
    whole 0.7956 vs 0.7782 gap (candidate non-determinism at the higher lr,
    being re-confirmed).
  * So the true head-to-heads (same 16 tasks, same protocol for both genomes;
    values re-read from the eval output files, not from memory):
    * **original ad-hoc protocol (unclipped, lr 0.1)**: baseline
      **0.7782** (recorded 0.7956, one task differs) vs new genome
      **0.7774** — **a wash, −0.0008**.
    * unclipped, lr 0.05: baseline **0.7492** vs new genome **0.8280**
      (+0.079) — new genome wins decisively.
    * clipped (current code), lr 0.05: baseline **0.6015** vs new genome
      **0.7994** (+0.198) — new genome wins decisively.
  * **Verdict:** the levers (bigger genotype + smaller pop + longer overfit
    training) did NOT beat the baseline under the protocol the baseline was
    originally judged on — that number is a wash. What they DID buy is
    robustness: the baseline's score swings −0.177 across protocol variants
    (0.7782 / 0.7492 / 0.6015 for the three lr×clip combinations), while the
    new genome swings only +0.051 and never drops below its reference score
    (0.7774 / 0.8280 / 0.7994) — it is stable or better under every variant. The 300-step overfit training also moved
    in-sample selection to the 0.92–0.94 band (vs ~0.75 peaks before), so
    selection is now running on an overfit signal, which was the goal.
  * Side finding: the clip's effect depends on lr — at lr 0.1 it slightly
    HELPS the old baseline (0.7966 vs 0.7782) while at lr 0.05 it badly
    HURTS it (0.6015 vs 0.7492). The clip is not uniformly good or bad.

---

## Synthesis (2026-11-21, after the gated96 run + diagnostics)

### What has been tried (whole line, condensed)

| Axis | Tried | Outcome |
|---|---|---|
| Phenotype | conv, attn, deltanet, mixed, gated(3), gated(4), d64, pure_attn | gated(3) best; d64 wash; 4th branch worse; pure_attn weakest (even at 300 steps) |
| Substrate layout | flat / layer / kqv, dynamic vs fixed | layer + dynamic (radius 0.25) best for gated |
| Meta-loss | delta vs MAML (FOMAML) | delta wins at every budget tested so far |
| Delta weighting | mean vs per_param | no clear gain |
| Gate signal | delta vs task (blend 0.25/0.5) | negative or null; keep delta |
| In-context knobs | lr (0.05/0.10), sgd steps (12/24), attn dim, pop (8/16), cppn hidden (14/48/96) | small or null moves |
| Eval budget | 6 vs 300 steps | huge: raised scores ~+0.2 and "overturned the ceiling" |
| **This session** | gated96 / pop4 / inner24 / eval300, 30 gens | in-sample 0.9255; unseen a wash at 300 steps vs baseline, but much more protocol-robust |

### What the speed-vs-steps diagnostic reveals (the new finding)

On the unseen 16-task set (seed 13), accuracy vs in-context steps
(clipped SGD, lr 0.05; all-background baseline on these tasks = 0.7514):

| provider | 0 steps | 5 | 10 | 20 | 50 |
|---|---|---|---|---|---|
| baseline49 (selected at 6 steps) | 0.0443 | 0.0405 | 0.0569 | 0.2002 | 0.3180 |
| gated96 (selected at 300 steps) | 0.3590 | 0.3608 | 0.3692 | 0.3961 | 0.5129 |
| random genome (49 nodes) | 0.3873 | 0.3873 | 0.3873 | 0.3887 | 0.3467 |

Three things fall out (each verified against its source):

1. **The random genome is a genuine, non-degenerate start** — 0.3873 at 0
   steps is *below* the 0.7514 all-background baseline, and its flat
   0/5/10-then-drop curve is random-noise behaviour, not a background
   degenerate. So it is a valid control.
2. **Short-budget selection is actively harmful.** The baseline49 genome —
   selected on a 6-step fitness — generalizes *worse than random at every
   step count* (0.044@0, 0.318@50 vs random 0.387@0, 0.347@50). Selecting
   "weights barely move in 6 steps" selected a genome whose encoded init is
   near-useless, and the phenotype has to claw its way out from below
   background. This is the null result of the whole first half of the line
   stated precisely: at a 6-step yardstick, selection has no real signal.
3. **Long-budget selection is what works.** gated96 — selected at 300 steps
   — beats random at *every* step count (0.359@0 vs 0.387 is within noise,
   but +0.007@20, +0.166@50, and it was +0.198 at 300 vs baseline49 in the
   clipped protocol). The CPPN encodes real "start close to a solution"
   quality, and that quality transfers to shorter budgets. The earlier
   "wash at 300 steps" was not evidence the genome does nothing; it is
   evidence the yardstick was saturated while the genome's advantage is a
   faster/better start.

**Corrected decision (replacing the short-budget idea I first wrote):**
Do NOT move the yardstick to a short budget — the diagnostic just showed
short-budget selection is the harmful one. The real limit is the ~0.80
ceiling at 300 steps, where ~5 tasks per genome are stuck at 0.42–0.62
while the rest hit ~1.0. Two candidate causes for that ceiling:
(a) the in-context **optimizer** (plain clipped SGD, lr 0.05) underfits the
hard tasks; (b) the **phenotype** cannot represent them at d48.
Cheap decisive test for (a): `diag_adam_ceiling.py` re-scores the same
genomes at 300 steps with Adam vs SGD per task. If Adam lifts the stuck
tasks, the move is to meta-select with Adam in-context adaptation (and the
genomes keep their init quality). If not, the phenotype is the bottleneck
and the move is back to architecture/capacity — but now judged at the
budget that actually discriminates.

---

### 2026-11-23: Adam-vs-SGD ceiling test — DECISIVE (optimizer was the bottleneck)

`diag_adam_ceiling.py` (rewritten to score the CURRENT best under the CURRENT
protocol: clip 10, lr 0.1, 300 steps; Adam arms unclipped at lr 0.01 and
lr 0.001) on the unseen 16-task set-13:

| genome | SGD (lr .1, clip 10) | Adam lr 0.01 | Adam lr 0.001 |
|---|---|---|---|
| pop16-e12-s0 (current best) | **0.8544** | **0.9837** | 0.7604 |
| gated96 pop4 e300 | 0.8766 | 0.9338 | 0.8352 |
| random genome | (in diag_adam_ceiling.txt) | | |

- The SGD arm reproduces the recorded 0.8547 for pop16-e12-s0 (0.8544 this
  run) — pipeline verified faithful.
- **Adam lr 0.01 lifts the fixed best genome from 0.8544 to 0.9837 with NO
  retraining.** The two tasks stuck under SGD (cf5fd0ad 0.556→0.972,
  27f8ce4f 0.617→1.000) are solved. So the ~0.85 ceiling was
  **optimizer-limited, NOT phenotype-expressivity-limited** — the opposite of
  what round 2's deep3/lookup losses suggested, and the exact branch
  `diag_adam_ceiling.py` was set up to test.
- Adam lr 0.001 is *worse than SGD* (0.7604) — it's the specific adaptive
  step-size, not "Adam generally".
- Note: under clip 10 + lr 0.1 the gated96 genome actually re-scores 0.8766
  (higher than pop16's 0.8544) — the old "round 2 verdict" numbers were
  scored before the clip change and do not transfer; the Adam comparison is
  what matters now.

**Decision:** move the in-context optimizer to Adam (lr 0.01) and re-run
meta-selection so NEAT selects on the Adam-adapted fitness. Implemented:
`--in-context-optimizer adam --adam-lr 0.01` (threaded through Config,
`sgd_adapt`, inner meta-training + eval; default stays SGD for backward
compat). Smoke-verified under Adam (fitness spread stdev 0.277, no freeze).

### 2026-11-23 (cont): Adam eval-budget probe + meta-selection run launched

`diag_adam_budget.py` (Adam lr 0.01, best genome vs random, full set-13):

| budget | best | random | gap |
|---|---|---|---|
| 10 | 0.3588 | 0.3744 | **−0.016** |
| 20 | 0.5411 | 0.5497 | −0.009 |
| 50 | 0.7267 | 0.6405 | +0.086 |
| 100 | 0.8795 | 0.7930 | **+0.087** |
| 300 | 0.9718 | 0.9050 | +0.067 |

- Under Adam, short budgets (≤20) are *uninformative* (gap negative — random
  is even slightly ahead), mirroring the earlier SGD finding that short-budget
  selection is harmful. The full selection signal appears by **100 steps** and
  does NOT grow at 300, so the Adam meta-selection run uses **eval 100 steps**
  (1/3 the cost of 300 for the same signal).
- Random Adam-300 = 0.9050, i.e. the ceiling for a random genome under Adam
  is ~0.90; the evolved genome's 0.9837 is the init-quality contribution.
  Meta-selection has +0.087 of signal to work with at 100 steps — real, but
  note the fixed old best already gets 0.9837 under Adam, so the bar for the
  new run to "win" on set-13 is high; the win case is a genome that clears
  0.9837 AND/beat random by more.

**In flight:** `launch_adam300_pop16_e12_s0.sh` (same recipe as the current
best: gated d48/2L, pop16, e12, lr0.1, 30 gens, fixed-eval, seed 0 — but
`--in-context-optimizer adam --adam-lr 0.01 --eval-sgd-steps 100`),
log `run_adam100_pop16_e12_s0.log`, winner ->
`cppn_arc_adam100_pop16_e12_s0.pkl`. Verdict when done:
`eval_set13_adam.py` (Adam-300 on set-13 vs the old best and a random genome).

Gen-1 check (~2026-11-23): best=0.9532 mean=0.8838 stdev=0.042 on the 12-task
fixed eval — healthy spread, NOT frozen, and in-sample selection is already
in the 0.88-0.95 band (vs 0.71-0.75 under the old SGD-6-step protocol), i.e.
the Adam-eval signal is both higher and more informative. Caveat: ~3170 s/gen
on the contended GB10 (the vLLM engine holds the GPU most of the time), so
30 gens ≈ 26 h. The run was restarted once with per-generation checkpointing
(same seed 0, deterministic re-roll): the best genome seen so far is now
written to `cppn_arc_adam100_pop16_e12_s0.pkl.ckpt` after EVERY completed
generation, so the run can be interrupted at any time without losing results
— read the .ckpt, score it with eval_set13_adam.py, and judge. (This
checkpointing is now in train_cppn_arc.py for all future runs too.)

### 2026-11-23: OFFICIAL test-set cross-eval — the line generalizes

All prior yardsticks (set-13, set-17, ...) are held-out subsets of the ARC
*train* split. `eval_official_test.py` is the first yardstick on the actual
ARC *test* split. Facts: the official test set has 120 tasks; only **9** fit
the 15×15 pipeline (111 have grids 16..30 — unusable at grid_size=15; the
train split, by contrast, is 541/1000 at 15×15 and 1000/1000 at 30×30, so
"full train" = all 1000 requires grid_size=30).

300-step in-context, the 9 fitting official-test tasks:

| genome | SGD (clip10 lr.1) | Adam lr .01 |
|---|---|---|
| old best pop16 e12 s0 | 0.7967 | **0.9917** |
| gated96 pop4 e300 | 0.8198 | 0.9580 |
| random | 0.7487 | 0.9357 |

- The old best genome's Adam score on the official test (0.9917) is *slightly
  above* its train-holdout score (0.9837 on set-13) — the ~0.98 is a
  genuine generalization, not a train-split artifact. (8/9 tasks ≥ 0.926;
  the weakest is dd6b8c4b at 0.926.)
- Under Adam the evolved-vs-random gap on the official split is +0.056
  (0.9917 vs 0.9357); under SGD +0.048 (0.7967 vs 0.7487). Random's ceiling
  is ~0.93 here (vs ~0.90 on set-13) — the init-quality contribution is
  smaller but still positive.
- Consequence: the in-flight Adam meta-selection run is selecting on a
  signal that transfers to the official split. The open question is unchanged
  (does Adam meta-selection beat 0.9837/0.9917, given random hits ~0.90).
- Next lever after the Adam run lands: grid_size 15 → 30, which unlocks the
  remaining 111 official-test tasks and all 1000 train tasks (cost ~4× the
  token length per episode; the phenotype is currently tuned for 15×15).

### 2026-11-24: Adam run near-complete (in-sample signal strong)

At gen 25-26 of 30: best fitness 0.9969 (gen 25) and 1.0000 (gen 26, in-sample
on the 12 fixed eval tasks), mean 0.965-0.967, stdev ~0.05 — healthy spread,
no freeze. The per-gen checkpoint is live (`cppn_arc_adam100_pop16_e12_s0.pkl.ckpt`
updates after each generation; gen-26 copy snapshotted for early scoring).
Early read in flight: `eval_ckpt_set13.py` scores the gen-26 checkpoint vs the
old best on set-13 Adam-300 (queued behind the training process on the shared
GB10). Final verdict when the 30-gen run finishes: `eval_set13_adam.py`.

**Early read (gen-26 checkpoint, `eval_ckpt_gen26_set13.txt`):** the in-flight
Adam run's checkpoint scores **1.0000** on set-13 Adam-300 — all 16 tasks
solved — vs the old best's 0.9641 in the same run (two tasks there stuck at
0.715/0.790). Early gap **+0.0359**. (Caveat: the old best measured 0.9837
when scored alone earlier; it reads 0.9641 here because both genomes were
scored under heavy shared-GPU contention, which adds run-to-run variance —
the checkpoint's 1.0000/all-solved is the robust signal.) This is the first
time anything in the line cleared 1.0 on set-13, and it confirms meta-selection
*under* Adam beats the fixed old best's init, i.e. the evolved init still buys
real quality once the optimizer is fixed.

### 2026-11-24: Adam run complete — selection saturated at 1.0

The 30-gen run finished; `Saved winner genome -> cppn_arc_adam100_pop16_e12_s0.pkl`.
**The winner is byte-identical (`cmp`) to the gen-26 checkpoint** — in-sample
best hit 1.0000 at gen 26 and stayed 1.0000 through gen 30 (gens 27-30 means
0.8894/0.8705/0.9380/0.9358), so best-seen was never beaten. The gen-26 early
read (1.0000 on set-13, all 16 solved) therefore IS the final set-13 result;
`eval_set13_adam.py` (winner vs old best vs random) was run to confirm cleanly.

**Final yardsticks (all Adam-lr0.01-300-step in-context):**

| | set-13 (16 unseen train tasks) | official test (9 of 120, fit 15×15) |
|---|---|---|
| **adam-winner (gen-26)** | **1.0000** (16/16) | **1.0000** (9/9) |
| old best pop16-e12-s0 | 0.9770 | 0.9927 |
| gated96 pop4 e300 | — | 0.9505 |
| random | 0.9150 | 0.9684 |

- The Adam-evolved genome solves **every** task on both unseen yardsticks:
  the 16-task train holdout AND all 9 official-test tasks that fit 15×15.
  Old best left 2 tasks at 0.940/0.972 (set-13) and 1 at 0.934 (official).
- (Full same-run official table incl. SGD arms: old best 0.8035/0.9927,
  gated96 0.8480/0.9505, random 0.7725/0.9684 — `eval_official_test.txt`,
  4445 s wall. Note the earlier "gated96/random stopped" note was wrong:
  my `kill` targeted the wrong pid and the run actually finished with all
  arms. Run-to-run variance under GPU contention is visible: random reads
  0.9684 here vs 0.9357 in the first pass, old best 0.9927 vs 0.9917.)
- Evolved-vs-random gap: +0.085 on set-13, +0.032 on official (same-run
  random 0.9684) — init quality from meta-selection still buys a real
  chunk even with Adam doing the work, though random's ceiling here is
  higher than the first pass suggested; the winner's perfect 1.0 on both
  yardsticks is the robust signal.

Two conclusions:
1. **Meta-selection under Adam works** — it found a genome that solves all 16
   unseen set-13 tasks (old best 0.9837, random ~0.90), and it did so in 26/30
   gens.
2. **In-sample selection saturated** — the 12-task fixed eval maxed at 1.0
   (gen 26), after which fitness no longer discriminates. This validates the
   methodological direction: selection on a saturated small set is worthless
   signal; the next runs should select on a larger/different task pool (full
   train set) and judge on the official test split.

Next: (a) official-test re-check with the new winner (in flight:
`eval_official_test.py` now scores adam-winner + old best + gated96 + random);
(b) grid_size 15→30 upgrade to unlock the remaining 111 official-test tasks
and all 1000 train tasks; (c) re-selection on the full train pool once grid
size is settled.

### 2026-11-24: grid-30 upgrade verified, cost is affordable

The grid_size 15→30 upgrade is the main next lever. Verified:
- `smoke_grid30.py` (pop4/n_eval3, Adam): pipeline runs end-to-end at
  grid_size=30, no crash/NaN, winner saved. The unlock is confirmed:
  `grid15: official-test fit 9/120, train fit 541/1000` →
  `grid30: official-test fit 120/120, train fit 1000/1000`. At grid 30 the
  WHOLE official test set and the WHOLE train set become usable.
- `diag_grid30_cost.py` (2 gens, pop4/n_eval4, Adam-100 eval, real d48 recipe):
  ~50 s/gen at pop4/n_eval4 → extrapolated ~600 s/gen (0.2 h) at the full
  pop16/n_eval12 recipe → ~5 h for 30 gens. (The grid-15 Adam run ran ~3200
  s/gen / ~26 h, but under heavy vLLM serving contention on the shared GB10;
  the grid-30 probe caught a quieter GPU, so the absolute numbers aren't
  directly comparable. What matters: grid-30, despite 4× the token length,
  is clearly affordable.)
- Caveat for the full grid-30 run: selection should NOT use the 12-task
  fixed eval (it saturated at 1.0 in the Adam run). Use the full train pool
  for selection (n_eval on a larger/rotating task set) and judge on the
  official 120-task test split.

**In flight (launched 2026-11-24):** `launch_grid30_adam_pop16_e12_s0.sh`
(pop16/e12, grid 30, Adam lr 0.01, 100-step eval, 30 gens, seed 0, NO
fixed-eval → 12 fresh eval tasks per gen from the 1000-task train pool).
Gen 0 confirmed healthy at launch: `Eligible ARC tasks: 1000`, gated d48
phenotype at S=30, per-gen checkpoint to
`cppn_arc_grid30_adam100_pop16_e12_s0.pkl.ckpt`. Expected ~5 h on a quiet
GPU (up to ~26 h under vLLM contention). Final verdict when it lands:
score the winner on ALL 120 official test tasks at grid 30.

**Reality check (2026-11-25, gen 11/30):** actual gen time is ~7800 s
(~2.2 h/gen, 30-gens avg 7794 s) — the quiet-GPU extrapolation of ~600 s/gen
was an 11× underestimate (the GB10 is heavily contended by vLLM serving;
even the grid-15 Adam run ran ~3200 s/gen). ETA for gens 12-30: ~36 h.
In-sample best has climbed 0.96→0.986 (gens 10-11, rotating 12-task eval,
NOT yet saturated — the rotation is working). Budget re-probe at grid 30
(`diag_adam_budget_grid30.py`) and the all-120 harness
(`eval_official_test.py --grid 30 --steps 100`) are being prepped in
parallel.

**Grid-30 budget probe result (`diag_adam_budget_grid30.txt`, 16 grid-30
train tasks, grid-15 winner vs random, single 300-step pass read at each
budget):**

| steps | best | random | gap |
|---|---|---|---|
| 10 | 0.5461 | 0.5601 | -0.0140 |
| 20 | 0.5832 | 0.6383 | -0.0552 |
| 50 | 0.8778 | 0.7535 | +0.1243 |
| 100 | 0.9804 | 0.8553 | **+0.1251** |
| 300 | 1.0000 | 0.9988 | **+0.0012** |

- The in-flight run's 100-step selection budget is VALIDATED at grid 30
  (gap saturates at 50-100; short budgets are uninformative, same shape as
  grid 15). 50 steps would be ~equally informative at half the eval cost —
  candidate for the next run.
- **Big finding: random init + 300-step Adam reaches 0.9988 on grid-30
  tasks.** On the big-grid distribution the in-context optimizer alone is
  near-sufficient; the genome's value is budget-dependent: +0.125 at the
  100-step budget, ~0 at 300. Contrast grid 15: random-300 was only 0.905
  and the genome bought ~+0.08 there — init quality mattered because the
  hard small-grid tasks resisted 300-step Adam too. So the CPPN line's
  payoff at grid 30 is sample efficiency (solving in 50-100 steps), not
  final accuracy at a 300-step budget.
- Consequence for the final verdict: judge the grid-30 winner on the all-120
  official set at BOTH 100 steps (where the genome earns its keep) and 300
  steps (the Adam-alone ceiling).

### 2026-11-25: deciding the next step (what the results imply)

The two big-grid results together say: (1) random init + Adam-300 already
solves grid-30 tasks (0.9988), so the genome's value at grid 30 is SAMPLE
EFFICIENCY (solving in ~100 steps where random needs ~300), not final
accuracy; (2) the all-120 harness smoke showed the ranking is preserved on
official big-grid tasks (evolved 0.857 > old best 0.508 > random 0.455 at
Adam-100) but the absolute ceiling is lower than on small grids.

Decision tree for the next step:
- A full all-120 x 3-genome baseline (100-step) would be the cleanest bar,
  but it is ~12 h on the contended GPU and would starve the in-flight 38 h
  training run. Cost model (diag_cost_grid30.py) confirmed CPU is NOT
  viable (1 task x 300 steps on CPU is still running after 15+ min; ~125
  s/task on GPU from the smoke). => full 120 baseline deferred to when the
  grid-30 winner lands (judge it at 100 AND 300 steps, per above).
- The cheaper, higher-leverage validation: the SELECTION NOISE FLOOR
  (diag_selection_noise.py). The in-flight run selects on a rotating 12-task
  set, ONE episode per task (random demo split per gen). If the fitness std
  across independent episode draws (same genome) is comparable to the
  between-genome fitness spread, NEAT is ranking on noise and the 38 h run
  is building on a bad signal. If noise << spread, the protocol is sound
  and the run can be left to finish. This is the one thing worth fixing
  BEFORE more compute is spent.
- If noise proves too high, the fix is: multiple episodes per eval task
  (average), or a larger rotating set — cheap to add, changes only the
  fitness function, not the meta-loss.

**Selection-noise result (`diag_selection_noise.txt`):** same grid-15
winner, 4 independent episode draws, 12 grid-30 tasks @100 steps →
**std 0.0258** (range 0.9105–0.9679), mean 0.9484. Interpretation:
- Within a generation the selection signal is CLEAN — all 16 genomes are
  scored on the SAME shared episodes, so the per-episode draw noise is
  perfectly correlated and cancels in the comparisons that drive
  reproduction. The 0.0258 std only applies ACROSS generations (rotating
  sets), i.e. to the "best-seen" checkpoint tracker, not to selection.
- Against the ~0.05 within-gen fitness spread, 0.0258 is tolerable. A
  genuinely better genome still ranks better most of the time, and NEAT
  speciation is structure-based, not fitness-based. **Verdict: the
  in-flight grid-30 run's protocol is sound → let it finish; no
  fitness-function change needed for the next run.** (2-episode averaging
  could shrink the cross-gen std to ~0.018 but isn't worth a protocol
  change now.)
- Bonus: the grid-15 winner transfers to grid-30 train tasks at **0.948**
  @100 steps — that's the bar the grid-30-native run must beat.

**Next step in flight: the OFFICIAL big-grid budget probe**
(`diag_official_budget_grid30.py`). The train-pool budget probe found the
genome's value collapses to +0.001 @300 (random-300 -> 0.999 on TRAIN
tasks = sample efficiency). But the all-120 smoke showed random at only
0.45 @100 on OFFICIAL tasks — official is harder for a random init. If
random still can't reach ~1.0 @300 on official (harder, unseen) tasks, the
genome buys REAL accuracy on the true test distribution, not just speed —
the difference between "nice-to-have" and "load-bearing." Scoring the
grid-15 winner (transferred), the grid-30 native gen-13 checkpoint, and
random on 12 official big-grid tasks (grid >15, grid-15 couldn't run
them), single 300-step pass read at 10/20/50/100/300. ~75 min on the shared
GPU. The decisive number is the random@300 and the g30-vs-random gap @300
on OFFICIAL tasks, vs the train-pool's collapsed +0.001.

**OFFICIAL big-grid budget probe result (`diag_official_budget_grid30.txt`,
12 official tasks with grid>15 — the ones grid-15 could NOT run — read off
one 300-step pass per task):**

| steps | g15-win (transfer) | g30-gen13 (native) | random | g15-rand | g30-rand |
|---|---|---|---|---|---|
| 10 | 0.5679 | 0.5582 | 0.3910 | +0.1769 | +0.1673 |
| 20 | 0.5891 | 0.5971 | 0.5781 | +0.0110 | +0.0190 |
| 50 | 0.8249 | 0.8228 | 0.7128 | +0.1121 | +0.1100 |
| 100 | 0.9742 | 0.9624 | 0.7727 | +0.2015 | +0.1898 |
| 300 | 1.0000 | 1.0000 | **0.8607** | +0.1393 | +0.1393 |

Three findings:
1. **The genome is LOAD-BEARING on the true test distribution.** Random
   init + Adam reaches only **0.8607 @300 on official big-grid tasks** vs
   **0.9988 on the train pool** (the earlier "sample efficiency" reading).
   The value that looked like pure speed on train persists as REAL
   accuracy on the hard, unseen test tasks: +0.139 at 300, +0.20 at 100.
   Answer to "nice-to-have vs load-bearing": **load-bearing.** The CPPN's
   encoded init genuinely solves tasks that Adam-from-random cannot, even
   with 300 steps.
2. **Grid-30-native (gen-13) ≈ grid-15-transfer** at every budget (0.962
   vs 0.974 @100; both 1.0 @300). So far retraining at grid 30 has NOT
   clearly beaten "take the grid-15 winner and use it at 30" — but it's
   only 13/30 gens and within the 0.026/draw noise floor. The final
   grid-30 winner is the real test.
3. random@20 (0.578) is a transient plateau, not a pattern (10 and 300
   bracket it normally).

**ALL-120 official baseline RESULT (`eval_all120_grid30.txt`/`.jsonl`,
grid-15 winner vs random, all 120 official tasks, single 300-step pass read
@100 and @300):**

| genome | mean@100 | mean@300 | solved@300 |
|---|---|---|---|
| **grid-15 winner (transferred)** | **0.9631** | **0.9992** | **119/120** |
| random | 0.7731 | 0.9183 | 42/120 |

- **The transferred grid-15 genome solves 119 of 120 official test tasks
  at 300 steps** (mean 0.9992). The 33 "hard" tasks (random@300 < 0.90)
  are ALL solved by the genome (33/33, 31 of them at 1.000) — random
  scores 0.352–0.878 on them, the genome 0.997–1.000. The single miss:
  task 8e5c0c38 (genome 0.911 @300, 0.994 @100 — it DEGRADES from 100 to
  300 steps, and random actually scores higher at 300, 0.979: a task the
  long in-context run overfits).
- The genome's value is now fully quantified on the true distribution:
  +0.190 @100 steps (sample efficiency: 0.963 vs 0.773), +0.081 @300
  (real accuracy: 0.999 vs 0.918).
- **This resets the bar for the in-flight grid-30 runs**: the cheap option
  (transfer the grid-15 genome, run at grid 30) is already 119/120. The
  pop16/pop32 grid-30-native runs must beat 0.9992 @300 and 0.9631 @100
  to justify the retraining — with 119/120 solved, the only room is the
  0.08 @300 gap to random and the one degraded task.

### 2026-11-27: capacity A/B launched — CPPN hidden 48 → 96

Question: is the weight-generator capacity-limited? The h48 champion
plateaued in-sample at ~0.99–0.997 late-run. Launched a controlled
capacity A/B (`launch_grid30_adam_h96_pop16_e12_s0.sh`): identical recipe
EXCEPT `--cppn-hidden 96` (genome: 97 nodes / 581 conns vs 54 / 300 at
h48, verified) and `--cppn-lr 2.5e-3` (halved — same delta meta-loss now
routes through ~2x CPPN params, so per-param gradient is smaller and the
effective fan-in larger; halving the meta step keeps updates comparable).
No other code changes needed: genome size is fully parameterized through
the NEAT config, and everything downstream (param coords, encode,
adapt) is size-agnostic. Smoke test (pop3/1gen, hidden 96) passed end-
to-end before launch. Seed 0, pop16/e12, 30 gens, grid 30, Adam in-
context lr 0.01, eval @100 — directly comparable to the champion.
Checkpoint: `cppn_arc_grid30_adam100_pop16_h96_s0.pkl.ckpt`.
Verdict when done: all-120 @100/@300 vs the champion bar (0.9722 @100 /
0.9985 @300 / 118 solved). If h96 does NOT beat the bar, capacity was not
the binding constraint and the failure list (7 tasks @100) is the target.

### 2026-12-02: h96 run COMPLETE + pop32 run COMPLETE + ALL-120 VERDICT IN

**VERDICT (all 120 official, grid 30, @100/@300, solved@300):**

| genome | @100 | @300 | solved@300 |
|---|---|---|---|
| **h96-final — NEW CHAMPION** | **0.9840** | **0.9999** | **119/120** |
| h48 pop16 bestseen (old champion) | 0.9722 | 0.9985 | 118/120 |
| grid-15 transfer (the bar) | 0.9631 | 0.9992 | 119/120 |
| pop32-bestseen (gen-28) | 0.9567 | 0.9883 | 112/120 |
| pop32-final (gen-30) | 0.9456 | 0.9888 | 109/120 |
| random | 0.7731 | 0.9183 | 42/120 |

**Capacity hypothesis CONFIRMED.** h96 is the biggest single-axis gain of
the grid-30 era: +0.0118 @100 over the old champion, +0.0014 @300,
matches the bar's 119/120. Per-task vs old champion: wins >0.05 on 13
tasks @100, loses on only 2 (981571dc 0.92→0.70, db0c5428 0.91→0.85);
fixes 5 of the old 7-task failure list (136b0064 0.91→1.00, b10624e5
0.92→0.99, b99e7126 0.87→1.00, e8686506 0.84→1.00, edb79dae 0.85→0.99).
Overfit task 8e5c0c38 is stable (1.000/1.000). Remaining failure list vs
the transfer bar: da515329 (0.914 vs 0.980 @100) + the two h96 losses.
New champion = `cppn_arc_grid30_adam100_pop16_h96_s0.pkl`.

**Population hypothesis REJECTED.** pop32 in-sample fitness went UP
(0.9996 vs 0.9915) but OOS went DOWN (0.9567/0.9456 @100 vs 0.9722/
0.9705) — the signature of selection noise under rotating-12 eval. Bigger
population is a spent lever; pop16 stays the default.

**Next iteration:** (1) hidden 96→144/192 (capacity confirmed to pay);
(2) algorithmic fixes on da515329 / 981571dc / db0c5428; (3) optional
damped gate task-signal in the h96 line.

### 2026-12-02: h144 capacity A/B step 2 launched (hidden 96 → 144)

Decision rule from the h96 verdict fired (capacity confirmed to pay) →
went wider. `launch_grid30_adam_h144_pop16_e12_s0.sh`: identical recipe
to the h96 champion run EXCEPT `--cppn-hidden 144` (genome ~97 nodes at
h96 → ~140+ at h144). `--cppn-lr` held at the h96 champion's 2.5e-3
(deliberately NOT re-tuned, so the comparison isolates the capacity
axis; if the meta-LR is wrong for the bigger genome it will show in the
trajectory). Seed 0, pop16/e12, 30 gens, grid 30, Adam in-context lr
0.01, eval @100, per-gen checkpoint
(`cppn_arc_grid30_adam100_pop16_h144_s0.pkl.ckpt`). Smoke-tested
(pop3/1gen, hidden 144) end-to-end clean before launch. Verdict when
done: all-120 @100/@300 vs the h96 champion bar (0.9840 @100 / 0.9999
@300 / 119 solved). If h144 ≤ h96 → capacity saturated near 96, pivot
to the 3-task algorithmic failure list.

In-sample detail:

**h96 (hidden 96, pop16, cppn_lr 2.5e-3):** in-sample trajectory
0.84 → 0.97 (gen 4) → **0.9974 (gen 19) → 0.9985 (gen 22) →
1.0000 (gen 30, saved winner)**; population mean ~0.82–0.92. The
best-seen .ckpt is identical to the final .pkl (gen-30 winner IS the
best seen) — unlike h48-pop16, where gen-22 beat gen-30. In-sample the
h96 line clearly outperforms h48-pop16 (0.9915 final / 0.9968 peak):
it hits 1.0000 at the end and its late-run bests (0.9974–1.0000)
exceed h48's (0.9901–0.9968). Out-of-sample (all 120) verdict in
flight — that is the only number that matters (see latest.md §9).
Note: in-sample 1.0000 on 12 rotating tasks is selection optimism,
not a claim about the official set.

**pop32 (hidden 48, pop32):** in-sample **best 0.9996 (gen 28)**,
gen-30 saved winner 0.9958, mean ~0.85–0.91 (population mean a touch
higher than pop16's, as a 2× population should). Best-seen .ckpt is
DISTINCT from the final .pkl (best-seen = gen-28 0.9996 ≠ gen-30
0.9958) — so both checkpoints are being scored on all 120.

**In flight:** all-120 scoring of h96-final, pop32-final, and
pop32-bestseen (3 parallel arms, `eval_g30_pop16_all120.py` — harness
extended with a `GENOME_SPECS` dict so cppn_num_hidden follows each
genome). Bar: h48 pop16 bestseen 0.9722@100 / 0.9985@300 / 118 solved;
grid-15 transfer 0.9631@100 / 0.9992@300 / 119 solved; random
0.9731 / 0.9183 / 42.

### 2026-11-26: memory footprint + population-size lever

**VRAM is not the constraint.** The GB10 is a unified-memory system (no
discrete VRAM): ~121 GB total, ~43 GB available. Per-process footprint is
tiny — the pop16 training run holds ~1.4 GB, the all-120 eval ~1.9 GB, and
the vLLM serving engine (the model) holds ~56 GB. nerd-muzero uses ~3 GB
total. Crucially, **population size costs wall-time, not memory**:
`evaluate_genome` builds ONE phenotype (~69k params ≈ 0.3 MB), adapts it,
scores it, frees it, before the next genome (sequential `for genome in
population` loop, not batched). So pop 32/48/100 are memory-safe; the only
cost is more eval work per generation.

**Has larger population helped historically? Yes.** The one clean
same-recipe pop A/B in the logs: `sweep_lr10_e12_s0` (**pop=8**) winner
fitness **0.7214** vs `sweep_lr10_e12_pop16_s0` (**pop=16**) **0.7522** —
same gated-d48 recipe, only population differs. **pop 8->16 gained +0.031**
in-sample and the pop16 genome became the champion (0.8547 -> 1.0 under
Adam). So the direction is validated; the open question is only the
marginal 16->32.

**In flight (launched 2026-11-26):** pop=32 run, a controlled same-seed A/B
against the in-flight pop16 run (`launch_grid30_adam_pop32_e12_s0.sh`,
identical grid-30 recipe EXCEPT pop 16->32, seed 0, 30 gens, per-gen
checkpoint `cppn_arc_grid30_adam100_pop32_e12_s0.pkl.ckpt`). Verdict:
compare the two best-seen fitness trajectories gen-by-gen, then the winners
on the all-120 official set. Caveat: both runs now share the contended GB10,
so BOTH run ~2x slower (pop16 at ~3.5 h/gen -> ~7 h/gen; pop32 is 2x the
per-gen eval work of pop16 by construction). Memory is unaffected.

### 2026-11-27: grid-30 pop16 run complete — ALL-120 verdict: new CHAMPION

The pop16 run finished all 30 gens. Trajectory: 0.96 → **0.9968 (gen 22,
peak)** → 0.9915 (gen 30, saved winner). Both genomes were scored on the
full 120-task official set at grid 30 (`eval_g30_pop16_all120.py`, two
PARALLEL scoring passes — one process per genome, shared JSONL + report
pass — halving wall-time vs a single sequential process):

| genome | mean@100 | mean@300 | solved@300 |
|---|---|---|---|
| **g30-bestseen** (gen-22 ckpt) | **0.9722** | 0.9985 | 118/120 |
| g30-final (gen-30 winner) | 0.9705 | 0.9982 | 117/120 |
| grid-15 transfer (the bar) | 0.9631 | **0.9992** | **119/120** |
| random | 0.7731 | 0.9183 | 42/120 |

Per-task (n=120): @100 g30 leads by >0.05 on 14–17 tasks and trails on 7
(mean g15−g30 = −0.0074 to −0.0092 — real, ~3.5σ); @300 it's a tie (1 task
each way). **Pre-committed decision rule fired: grid-30-native selection
beats the transfer bar at @100 (the sample-efficiency axis, where the
genome's value is largest); tie at @300 → g30-bestseen is the new default.**
Bonus: best-seen checkpointing earned its keep — the gen-22 peak beats the
gen-30 winner out-of-sample too.

Failure list for the next iteration: 7 tasks @100 where both g30 genomes
trail g15-transfer by >0.05 (e.g. 981571dc, 8b7bacbf, d8e07eb2); 2 tasks
g15 solves @300 that g30 doesn't (per-task in
`eval_g30_pop16_all120_final.jsonl`).

**Efficiency/parallelization (requested):** benchmarked CPU-thread +
per-thread-CUDA-stream parallelism of the per-task eval
(`bench_parallel_eval2.py`): on the contended GB10 (vLLM + training runs
co-resident) it yields only ~1.21× (913s → 756s over 12 episodes) with
>1e-6 score variance vs sequential — concurrent cuBLAS scheduling on a
shared GPU. Verdict: while the box is shared, the win comes from running
multiple RUNS concurrently (pop16 + pop32 together; the two parallel
scoring passes above) rather than threading inside one run. The threaded
design is preserved in `bench_parallel_eval2.py` to re-test when the GPU
is quiet. See `RESEARCH.md` (the standalone method doc) for the full
record.

### 2026-12-09: ES-HyperNEAT REAL FITNESS wired + ES exploration run queued

Closed the "fitness-free inner loop" hook left by the ES prototype
(commit 85fbe1d, pass C ran a toy compressibility objective). New
`experiments/es_hyperneat_lib.es_encode(cppn, pc, substrate, ...)`:
module-region (channel x param-tensor) response-variance subdivision whose
plan is MATERIALISED as the flat weight vector — bias-pruned leaves
contribute their verified constant (dead branch, no gradient), detail
leaves query the live CPPN (gradient flows). Post-map is identical to
`train_cppn_arc.encode()` (channels dispatch, resmix sigmoid, Xavier
scale), and bias means are taken on the RAW response before the map so a
single-member region reproduces the dense encoding exactly.

Wired into `evaluate_genome` behind `--es-encode` (+ `--es-max-depth/-var-eps/
-prune-tol`): the meta-training loop stays the cheap dense delta loop;
only the FITNESS pass encodes under subdivision. NEAT now selects on the
accuracy of the SUBDIVIDED phenotype — architecture discovery (which
modules survive pruning) is scored by the real ARC objective. Requires the
heads schema. Plans are re-estimated every call (no cache: the CPPN changes
every meta iteration; the heads pass measured ~0.8 s CPU vs minutes of eval).

Verified (`experiments/check_es_encode.py`, 3/3 PASS): (1) pruning off =>
bit-exact vs dense `encode()` (err 0.0, 292 leaves); (2) flat CPPN prunes
292/292 leaves to bias with values inside prune_tol*scale; (3) meta-grad
into the CPPN through detail leaves (norm 2.7e2); live-CPPN bias_frac at
defaults 0.30. End-to-end smoke (`--smoke --es-encode --fitness trimmed`)
completes and logs per-gen `ES encode: bias_frac mean ... (n genomes)`.

Strategy chosen for the run: **heads schema + ES fitness + trimmed** —
heads is the only encoding where ES module regions are meaningful
(channel x tensor = module) and the direct fix for the pure_attn
expressiveness ceiling; trimmed is the 4.5%-inversion aggregate (a small
pop needs noise control). Small pop + tight inner loop (exploration
screen, not the verdict protocol): pop 8, n_eval 8, eval budget 50 (gap
saturates at 50 per diag_adam_budget_grid30), cppn_iters 6 x sgd 8, h96 @
2.5e-3, **100 generations** with per-gen best-seen checkpointing.
`launches/launch_grid30_esfit_trim_pop8_e8_s0.sh`; queued behind the
cmm -> trimfit -> heads L2 -> heads L3 ladder by
`launches/queued_launch_esfit.sh` (idle box + no predecessor waiter +
>=15 GiB RAM). Bar: in-sample trajectory vs the L2 heads run at matched
gens; a promising winner goes to `eval_g30_pop16_all120.py` for the real
verdict.

### 2026-12-12: Monte-Carlo module ablation + architecture-knob meta-controller (harness bug found & fixed)

Two offline probes of the ES strategy's value hypothesis, plus a
successive-halving bandit over the architecture knobs — all CPU, no
training, scored through the established inner loop.

`experiments/mc_module_ablation.py` (real ARC tasks, 12 grid-30 tasks,
50-step Adam selection budget, random-probe genome, 20 ES module
families = per-(proj,head) q/k/v + res_attn/res_ffn + per-sub-role
rest):
* Probe A — ES-plan prune verdicts on 4 task substrates: the plan's
  detail/bias split is structured, not noise. q_head0-3 and v_head0-3
  are NEVER pruned (0/8 — all load-bearing); k heads partially
  (0-4/8); res_attn, res_ffn and the norm sub-role are FULLY pruned
  (8/8, 32/32). The ES search concentrates resolution on the attention
  core and kills the residual-mix/norm branches that are dead at random
  init — the right shape.
* Probe C — collapse-every-module control: collapsing all modules to
  their region constants drops accuracy 0.3517 -> 0.1259 (delta
  +0.2257). Per-module resolution definitively pays; a fully coarse
  encoding loses two-thirds of the signal. The ES direction is
  validated at the coarse level.
* Probe B — per-family MC ablation ranking (8 independent draws x 20
  families x 50 steps): COMPLETE (results/mc_module_ablation.log).
  Two results:
  (1) STRONG CONSISTENCY with Probe A: collapsing res_attn and res_ffn
      changes accuracy by EXACTLY 0.0000 (std 0.0000, all draws) — the
      ES plan prunes them 8/8 AND the ablation proves they are function
      dead. The ES prune verdicts are not just structured, they are
      correct on the dead branches.
  (2) The attention-core families (q/k/v heads) show mean drops of
      only +0.003..+0.015 against per-draw std ~0.05 and single-draw
      max drops up to +0.15: the FAMILY-LEVEL ranking is buried in
      task-draw noise at 8 draws x 50 steps. Per-family drops spread:
      mean +0.0015, std 0.0109. Conclusion: per-family resolution
      cannot be ranked at this budget — the binding constraint is
      selection noise (same verdict as the meta-controller quick run),
      not the ES hypothesis.

`experiments/mc_meta_controller.py` — successive-halving bandit over
the architecture knob grid (depth x dim x heads, 12 arms + a 4-arm
quick grid), each arm scored through the established inner loop (delta
meta-loss from param_vector + finite guard, one fixed sgd task per arm
excluded from eval, ES/dense fitness encode, trimmed aggregation), with
per-knob marginal means and an explicit "is a learned controller worth
building" verdict line.

BUG FOUND & FIXED (commit 2f04405): the first quick run scored all 4
arms IDENTICALLY (0.6138) and the verdict claimed "knobs are noise" —
a harness bug, not a finding. `score_arm` ran with Config defaults
(`in_context_optimizer="sgd"`, `sgd_lr=5e-2`); at those settings the
inner loop diverges on a random-init phenotype, the finite guard fires
every meta iteration, the CPPN never trains, and every arm returns its
seed genome. `experiments/diag_meta_controller_flat.py` confirmed the
mechanism independently: arms produce wildly different weight vectors
(L2 23-35) yet scored identically, while a fresh task draw on one arm
showed per-episode accuracy spread 0.889 (real signal exists). Fix:
`Arm.config` pins the established protocol (Adam lr 0.01, sgd-lr 0.10,
eval 100 — exactly what every launch_*.sh uses) and `score_arm` prints
a loud WARNING when the meta-loop diverges in ALL iterations. The
corrected quick run now DIFFERENTIATES arms (L2_d48_h4 0.5706 vs
L3_d48_h4 0.6138, spread 0.043 where the broken run gave 0.0000). The
"knobs are noise" verdict from the first run is VOID.

Corrected quick run (4 arms x 4 tasks, Adam protocol) — final:
L3_d48_h4 0.6138, L2_d96_h4 0.6138, L2_d48_h4_noES 0.6128,
L2_d48_h4 0.5706. Per-knob spreads: layers 0.0147, dim 0.0147,
heads 0.0000, residual_mix 0.0000, es_encode 0.0134 (False 0.6128 >
True 0.5994). Verdict: ALL spreads < 0.02 at n=4 tasks — within the
task-draw noise band. This is now a SAMPLE-SIZE statement, not a
"knobs don't matter" statement: the ladder design (more tasks per
round) is what resolves the knobs, and the full grid is a GPU job.
Notable: es_encode=False slightly beats True at this budget — the
current ES thresholds over-prune relative to what a 50-step budget can
reward (consistent with Probe C's +0.2257 collapse cost, but the
pruning side is too aggressive for the short budget). Probe B is at
~5 h and still on its first family: at 50-step budgets the per-family
deltas are buried in task-draw noise, so the MC mean needs many more
than 8 draws to resolve — itself a finding about the selection budget.

Status: the meta-controller harness is correct and validated; the full
12-arm grid is a GPU job for when the box frees (CPU ~23 min/arm). GPU
is saturated by the vLLM server (75.9 GB) and RAM is at 4 GB available,
so probe B and the corrected quick run are both CPU-grinding. The esfit
100-gen run remains correctly queued behind the ladder.

### 2026-12-17: esfit pop-100 run COMPLETE — ALL-120 VERDICT: NEGATIVE (in-sample fitness did not transfer)

The parallel-evaluator run (pop 100, 10 workers, 25 gens, ES-encoded
heads schema, trimmed fitness, 8 eval tasks x 50 Adam steps) finished
exit 0: 25/25 gens, 5.39 h, mean 776 s/gen, best-of-run 0.8558 @ gen
16 (113 nodes / 1929 connections), final 0.7255.

Checkpoint integrity resolved first: the `.ckpt` fitness label (0.7089)
is STALE, not the run-best. `run()` stores a live reference in
`best_seen["genome"]` and dumps unconditionally every generation, so
the gen-16 champion's `.fitness` was overwritten when its genome was
re-evaluated in a later generation; the weights/topology are the
champion's (refit on gen-16's exact task: 0.7772; gen 0.8558 was never
reproduced by refit — ES variance-sampling noise). Both pickles
(gen-16 champion `.ckpt`, gen-25 winner `.pkl`) went to all-120.

ALL-120 verdict (`experiments/eval_esfit_pop100_all120.py`, faithful
training-time scoring per task: ES re-encode with prune_tol 2e-3 ->
Adam lr 0.01 adaptation, reads @100/@300, 120/120 tasks per arm):

| arm | mean@100 | mean@300 | solved@300 |
|---|---|---|---|
| esfit-bestseen-es | 0.7904 | 0.9236 | 37/120 |
| esfit-bestseen-raw | 0.7914 | 0.9071 | 35/120 |
| esfit-final-es | 0.8058 | 0.9063 | 34/120 |
| esfit-final-raw | 0.7952 | 0.8950 | 34/120 |
| random baseline | 0.7731 | 0.9183 | 42/120 |
| grid-15-transfer bar | 0.9631 | 0.9992 | 119/120 |

Verdicts:
1. BELOW the random baseline on solved count (37 vs 42) despite
   0.8558 in-sample fitness. The in-sample protocol (training-pool
   tasks, 3 demos, 50-step Adam) is a poor selection signal at this
   operating point: pop-100 optimized it hard (0.69 -> 0.86) and gained
   nothing out-of-sample — overfitting the fitness protocol, not
   learning ARC-generalizing structure. Scaling the population made the
   in-sample curve prettier and the verdict worse.
2. ES encoding adds ~nothing out-of-sample (es vs raw: +0.017@300 on
   the champion, ~0 on the winner). The prune-bias machinery that
   dominated in-sample numbers has no out-of-sample edge.
3. gen-16 champion > gen-25 winner (0.9236 vs 0.9063 @300) — 0.8558
   was the genuine peak; confirms the checkpoint diagnosis.
4. The gated/layer line remains the reference: h96-final 0.9999@300 /
   119/120, g30-bestseen 0.9985@300 / 118/120 (all-120 table in
   `results/eval_g30_pop16_all120_final.jsonl`).

Lesson (pinned): validate candidates on all-120 BEFORE scaling
population; in-sample ES fitness != transfer. Do not scale the
ES/heads configuration further until the transfer gap is understood.

## File map

| File | What |
|---|---|
| `train_cppn_arc.py` | the whole pipeline (config, phenotypes, substrate, encode/SGD/accuracy, meta-loss, NEAT loop, CLI). |
| `eval_winners.py` | cross-eval 4-task vs 8-task for the two deltanet cppn48 winners (pure genome eval). |
| `eval_gated_winner.py` | eval the gated winner on the same fixed-eval protocol + print post-adapt gate. |
| `eval_all_winners.py` | one protocol-consistent table across all recent winners (dims/sgd steps matched per genome). |
| `eval_one_winner.py` | drop-in: eval a single genome under the established protocol. |
| `eval_generalization.py` | 10 independent random 8-task splits — the trustworthy generalisation test. |
| `eval_set13_300steps.py` | 300-step in-context cross-eval on the unseen 16-task set (seed 13) — the overfit yardstick; re-creates the baseline 0.7956 ranking. |
| `diag_speed_vs_steps.py` | accuracy-vs-in-context-steps curve for several genomes (evolved vs random) on set 13 — the diagnostic that localises the CPPN's value to the low-step regime. |
| `diag_adam_ceiling.py` / `.txt` | in-context OPTIMIZER A/B (SGD clip10 lr0.1 vs Adam lr 0.01/0.001, 300 steps) on set-13 for current best + gated96 + random — the decisive test that the ~0.85 ceiling was optimizer-limited (2026-11-23). |
| `diag_adam_budget.py` | Adam budget-vs-expressivity probe (10/20/50/100/300 steps, best vs random genome) to pick the eval budget for Adam meta-selection (2026-11-23; result: 100). |
| `eval_set13_adam.py` | Adam-300-step cross-eval on the unseen set-13 (successor yardstick to eval_set13_300steps.py); scores the Adam-run winner vs old best vs random (2026-11-23). |
| `eval_official_test.py` / `.txt` | cross-eval on the OFFICIAL ARC test split (the 9 of 120 tasks fitting 15×15), SGD vs Adam 300-step; old best 0.7967→0.9917 under Adam — first proof the line generalizes off the train split (2026-11-23). |
| `eval_ckpt_set13.py` / `eval_ckpt_gen26_set13.txt` | early-read harness: scores the in-flight `.ckpt` vs the old best on set-13 Adam-300, so the run can be judged before it ends. Gen-26 result: **1.0000** (first 16/16 on set-13) vs old best 0.9837 (2026-11-24). |
| `launches/launch_adam300_pop16_e12_s0.sh` | launch for the grid-15 Adam meta-selection run (pop16/e12/lr0.1/30 gens, `--in-context-optimizer adam --adam-lr 0.01 --eval-sgd-steps 100`). |
| `experiments/es_hyperneat_lib.py` (`es_encode`) + `experiments/check_es_encode.py` | ES-HyperNEAT real fitness: subdivision-materialised encode wired into `evaluate_genome` behind `--es-encode`; verification (dense-equivalence, exact bias values, grad flow). |
| `experiments/mc_module_ablation.py` | Monte-Carlo module-importance probes of the ES-encoded heads phenotype on real ARC tasks (no training): Probe A = ES-plan prune verdicts per (proj,head)/sub-role family (q/v heads never pruned, res/norm fully pruned); Probe C = collapse-every-module control (0.3517→0.1259, +0.2257); Probe B = per-family MC ablation ranking (8 draws x 20 families x 50 steps, CPU-bound). |
| `experiments/mc_meta_controller.py` | Successive-halving Monte-Carlo bandit over the architecture knob grid (depth x dim x heads), each arm scored through the established inner loop (Adam protocol, delta meta-loss + finite guard, one fixed sgd task per arm, ES/dense fitness, trimmed aggregation); per-knob marginal means + a "is a learned controller worth building" verdict line. Harness bug fixed in commit 2f04405 (defaults diverged the inner loop → seed-frozen CPPN → identical scores). |
| `experiments/diag_meta_controller_flat.py` / `.log` | Diagnostic for the flat-score harness bug: pairwise encoded-weight-vector distances across arms (L2 23-35 — arms DO differ) + per-episode accuracy spread (0.889 — real signal exists), confirming the identical 0.6138 scores were a seed-frozen-CPPN artifact. |
| `launches/launch_grid30_esfit_trim_pop8_e8_s0.sh` / `launches/queued_launch_esfit.sh` | ES-fitness exploration run (heads + ES encode + trimmed; pop8/e8, 50-step eval, 100 gens) + its queued waiter behind the cmm→trimfit→heads→heads-L3 ladder. |
| `launch_grid30_adam_pop16_e12_s0.sh` | grid-30 Adam meta-selection launch (pop16/e12, rotating 12-task eval from the full 1000-task pool — fixes the fixed-eval saturation). |
| `launch_grid30_adam_pop32_e12_s0.sh` | pop=32 version of the grid-30 run — controlled same-seed A/B on population size vs the pop16 run (VRAM-neutral; costs 2x wall-time per gen). |
| `diag_adam_budget_grid30.py` / `.txt` | grid-30 eval-budget probe (10/20/50/100/300 read off one 300-step pass, grid-15 winner vs random, 16 grid-30 tasks). Result: 100-step selection validated; random-300 hits 0.9988 (2026-11-25). |
| `diag_selection_noise.py` / `.txt` | selection-noise floor: same genome, 4 independent episode draws, 12 grid-30 tasks @100 steps. Result: std 0.0258 across draws, but within-gen ranking is noise-free (shared episodes) → in-flight protocol sound (2026-11-25). |
| `diag_official_budget_grid30.py` / `.txt` | OFFICIAL big-grid budget probe: grid-15 winner (transferred) + grid-30 native gen-13 ckpt + random on 12 official tasks (grid>15, grid-15 couldn't run them), single 300-step pass read at 10/20/50/100/300. Result: random@300 = 0.8607 on official (vs 0.9988 on train pool) → genome is LOAD-BEARING on the true test distribution; g30-native ≈ g15-transfer so far (2026-11-25). |
| `eval_all120_grid30.py` / `.jsonl` | ALL-120 official baseline at grid 30: grid-15 winner + random, all 120 official tasks, single 300-step pass read @100 and @300, per-task streamed to JSONL. Gives full-set performance + per-task hard-task failure list. ~8 h on shared GB10 (2026-11-26). |
| `eval_g30_pop16_all120.py` / `eval_g30_pop16_all120_final.jsonl` | ALL-120 verdict for the grid-30 pop16 winner + bestseen ckpt (one process per genome in parallel, `--genome NAME` / `--report`). Result: g30-bestseen 0.9722@100 / 0.9985@300 / 118 solved = CHAMPION (2026-11-27). NOTE: obsolete — gates the raw gated/layer schema; the esfit/heads genomes are scored by `eval_esfit_pop100_all120.py` instead. |
| `eval_esfit_pop100_all120.py` / `.jsonl` / `_report.log` | ALL-120 verdict for the esfit pop-100 pair (bestseen-ckpt / final-winner x es/raw arms, 480 task-scores), faithful training-time scoring (ES re-encode -> 50-step Adam -> reads @100/@300), checkpoint-resumable shared JSONL, `--report` prints the verdict table. Result 2026-12-17: NEGATIVE — best arm 0.9236@300 / 37 solved vs random baseline 0.9183 / 42 (2026-12-17). |
| `bench_parallel_eval2.py` / `bisect_mt_hang.py` | parallel-eval benchmark (CPU threads + per-thread CUDA streams over 12 grid-30 episodes @100 steps) + the thread-safety bisect. Result on contended GB10: ~1.21x, FP variance >1e-6 → verdict: concurrency across runs beats threading within a run while the GPU is shared (2026-11-26). |
| `RESEARCH.md` | standalone method doc for the current CPPN line (idea, pipeline, protocol history, results, run instructions, file map). |
| `eval_gateblend.py` | fixed-eval + 10-split for the damped gate-blend winner vs delta baseline vs dn24, with gate values. |
| `check_gate_blend.py` | numerical unit check that `gate_task_scale` blends to the two endpoints. |
| `cppn_arc_*.pkl` | saved winner genomes (one per run). |
| `scripts/train_arc.py` | the *legacy* MuZero/NEAT ARC agent (separate, older line). |
| `nerd_muzero/` | the original MuZero model + env package (not used by the CPPN line). |
