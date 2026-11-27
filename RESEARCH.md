# CPPN Meta-Learner for Few-Shot ARC — Method & Current State

> The live research in this repo is **not** the original MuZero/NEAT ARC agent
> (see `README.md` for that). It is a separate, single-file experiment in
> `train_cppn_arc.py`: a neuroevolved CPPN that generates a small few-shot ARC
> solver, meta-trained so its initial weights need little in-context
> adaptation. This document describes that method, the current results, and
> how to run it. Last updated: 2026-11-26.

---

## 1. The idea in one paragraph

A **NEAT genome is a CPPN** (a tiny feed-forward network, ~50–90 nodes). We
query that CPPN at 2-D (really 5-D, "layer-aware") *coordinate* points; at each
point it emits a scalar, and the set of all emitted scalars is the **flat
parameter vector of a phenotype** — a small neural network that predicts an
ARC task's output grid from its input grid plus a few demo
(input, output) pairs. So the genome *is* a weight generator: it decides the
**starting weights** of the solver. At solve time we do a little
**in-context adaptation** (Adam, ~100–300 steps) on the single task to move
those weights toward it, and score cell-wise accuracy. We **meta-train** the
CPPN so that the initial weights need *little* adaptation: the genome that
produces a solver that reaches high accuracy after few adaptation steps wins.
NEAT does the outer selection; the CPPN is the thing being optimized.

The payoff, verified on the official ARC test set: the best genome
**solves 119 of 120 official tasks** at 300 in-context steps (0.9992 mean),
while a random init reaches only 0.9183. The CPPN's encoded init is
*load-bearing* — it solves 33 tasks (the "hard" ones) that Adam-from-random
cannot, even with 300 steps.

---

## 2. The pipeline (what one generation does)

Everything is driven by `train_cppn_arc.py`. For each generation:

1. **Sample tasks.** Pick one *SGD task* (the meta-training task) and a shared
   *eval set* of `n_eval` tasks from the eligible ARC train pool. The whole
   population sees the same tasks (fair comparison). With the default
   `fixed_eval=False` the eval set *rotates* each generation (the fix that
   removed the in-sample saturation that a fixed 12-task set caused).

2. **For each genome (sequential, `evaluate_genome`):**

   a. **Build the CPPN** (`create_torch_cppn`) from the NEAT genome — a
      differentiable PyTorch module on CPU.

   b. **Meta-train** it for `cppn_iters` inner iterations on the shared SGD
      task:
      - **Encode** the initial weights: query the CPPN at the task's
        *dynamic substrate* → `W_init` (a flat vector, differentiable in the
        CPPN). The substrate is a 5-D grid of "coordinate" points, one per
        phenotype parameter, whose axes are *shifted per task* by the query
        grid's own statistics (so one genome emits different weights for
        different tasks — this is what makes the genome task-general).
      - **Load** `W_init` into the phenotype (`load_param_vector`).
      - **In-context adapt** the phenotype on the task: `sgd_adapt` — now
        Adam (lr 0.01) for the established protocol, or clipped SGD (clip 10,
        lr 0.1) for backward compatibility.
      - **Meta-loss** (default `delta`): `L = ‖W_after − W_init‖²` with
        `W_after` detached (first-order). The CPPN only feels *where the
        weights landed*, so it learns to initialize them so that little
        movement is needed. An alternative `maml` loss (post-adaptation task
        loss, backpropped through the inner steps) was tried and lost at every
        budget.
      - **NaN guard:** if the inner adaptation diverges (non-finite loss),
        skip the meta-update for that iteration — otherwise the CPPN's own
        weights NaN and every genome collapses to the all-background
        prediction (a failure mode actually observed and documented).
      - **CPPN step:** SGD on the CPPN weights (lr 5e-3).

   c. **Evaluate** (fitness): re-encode the now-trained CPPN on each of the
      `n_eval` eval tasks, in-context adapt (`eval_sgd_steps`, default 100
      Adam steps), and score cell-wise accuracy. Mean accuracy is the
      genome's fitness.

3. **NEAT outer loop** selects the next generation (speciation, elitism,
   stagnation handling). The **best-seen genome is checkpointed after every
   generation** (`<save_name>.pkl.ckpt`) so an interrupted multi-hour run is
   always recoverable.

The per-genome work is **sequential, not batched**: one phenotype (~69k
params ≈ 0.3 MB) is built, adapted, scored, freed, then the next genome.
Population size therefore costs **wall-time, not memory** — there is plenty of
room on the GB10's unified memory.

---

## 3. The phenotype (the thing the CPPN generates)

`--phenotype gated` (the winner; the others — conv, attn, deltanet, mixed,
pure_attn — were all tried and lost). Three parallel branches over the
flattened grid:

- a **DeltaNet** linear-attention memory branch,
- a **Transformer** attention branch (2 layers, 48-dim, 4 heads),
- a **conv** stem branch,

combined by a **softmax gate** whose per-branch weights are *themselves*
emitted by the CPPN (tiny selector tensors). Default: `attn_dim=48`,
`attn_layers=2`, `channels=8`, `grid_size=30`, 10 output colour classes.
Total ~69k parameters. The phenotype is re-built fresh per task per genome
(no weights are shared across tasks), which is why memory stays tiny.

**Grid size.** `grid_size` is the padded square the grids are placed in. At
15×15 only 9 of 120 official test tasks (and 541/1000 train) fit; at 30×30
**all 120 official and all 1000 train tasks fit** (verified). The
dynamic-substrate mechanism and every eval protocol carry over unchanged to
grid 30.

---

## 4. The substrate (how one genome → many task-specific solvers)

The CPPN is queried at `N` points (one per phenotype parameter). Each point
is a 5-D coordinate. The axes encode which parameter (and, in the "layer"
schema, which layer type) it belongs to. Crucially, the whole coordinate
hypercube is **shifted per task** by a closed-form function of the *query
grid's* statistics (`task_shift` → `dynamic_substrate`), clamped to a
`substrate_radius=0.25` window. Two consequences:

- The same genome **emits different initial weights for different tasks** —
  it is a *function* of the task, not a fixed init.
- The encoding stays smooth and generalizing: small changes in the task →
  small changes in the emitted weights.

This is the core of why the approach works: the genome learns a *mapping*
"task → good starting weights," and in-context Adam then only has to travel a
short distance to the solution.

---

## 5. Protocol history (what actually moved the numbers)

Condensed from `CPPN_TRAINING.md`. The axes that mattered, in order of impact:

| Axis | Tried | Outcome |
|---|---|---|
| **Eval / in-context budget** | 6 vs 300 steps | **HUGE.** ~+0.2. The "ceiling" was just an under-trained phenotype. |
| **In-context optimizer** | clipped SGD vs Adam lr 0.01 | **DECISIVE.** Adam lr 0.01 lifts the fixed best genome from 0.8544 → 0.9837 with *no retraining*. Adam lr 0.001 is worse (0.7604). The ~0.85 ceiling was optimizer-limited, not expressivity-limited. |
| **Phenotype** | conv / attn / deltanet / mixed / gated(3) / gated(4) / d64 / pure_attn | gated(3-branch) best; d64 a wash; 4th branch worse; pure_attn weakest even at 300 steps. |
| **Substrate** | flat / layer / kqv, dynamic vs fixed | layer-aware + dynamic (radius 0.25) best for gated. |
| **Meta-loss** | delta vs MAML (FOMAML) | delta wins at every budget. |
| **Grid size** | 15 vs 30 | 30 unlocks the full test+train sets; the genome transfers (a grid-15 genome at grid-30 still solves 119/120). |
| **Population size** | 8 vs 16 | pop 8→16 gained +0.031 in-sample; the pop16 genome became the champion. |
| In-context lr, sgd steps, cppn hidden (14/48/96) | small or null moves | |

**The decisive Adam-vs-SGD A/B** (unseen 16-task set, 300 in-context steps):

| genome | SGD (clip10, lr .1) | Adam lr .01 | Adam lr .001 |
|---|---|---|---|
| pop16-e12-s0 (best) | 0.8544 | **0.9837** | 0.7604 |

**The decisive budget probe** (best vs random gap by in-context steps,
grid-30 train pool): gap saturates by ~100 steps (+0.125) and *collapses* by
300 (random alone → 0.9988). So the genome's value at 300 is real accuracy on
*hard* tasks, and at 100 it is also **sample efficiency** (solving in 100
steps where random needs 300).

---

## 6. Current results (all on the real ARC data)

| Setting | genome | score |
|---|---|---|
| 16-task unseen train holdout (set-13), Adam-300 | grid-15 Adam winner | **1.0000** (16/16) |
| 9 official-test tasks fitting 15×15, Adam-300 | grid-15 Adam winner | **1.0000** (9/9) |
| **All 120 official test tasks, grid 30, Adam-300** | **grid-15 winner, transferred** | **119/120 (mean 0.9992)** |
| All 120 official, grid 30, Adam-300 | random init | 42/120 (mean 0.9183) |
| All 120 official, grid 30, Adam-100 | grid-15 winner | 0.9631 |

- The **single miss** is task `8e5c0c38` (0.911 @300; it *degrades* from
  0.994 @100 — an overfit task, and random is actually higher there).
- **All 33 "hard" tasks** (random@300 < 0.90) are solved by the genome.
- The genome's value on the true distribution: **+0.190 @100 steps** (sample
  efficiency), **+0.081 @300** (real accuracy).
- **Selection is sound:** within-generation ranking is noise-free (all genomes
  see the same episodes); the cross-generation noise floor is std 0.026, well
  below the ~0.05 within-gen fitness spread.

---

## 7. What is in flight (2026-11-26)

- **grid-30 pop=16 meta-selection run** — 30 gens, seed 0, rotating 12-task
  eval from the full 1000-task pool, 100-step Adam selection, per-gen
  checkpoint. (Gen ~20/30 at writing.)
- **grid-30 pop=32 run** — identical recipe, only population 16→32, same
  seed 0, so it is a controlled A/B on population size. (VRAM-neutral; costs
  2× wall-time per gen.)
- **Grid-30 pop16 run RESULT (30 gens done, 2026-11-27):** trajectory
climbed 0.96 → **0.9968 (gen 22, the peak) → 0.9915 (gen 30, saved
winner)**. In-sample selection kept finding signal all the way through
(no saturation, rotating 12-task eval from the 1000-task pool did its
job). The saved winner is NOT the best-seen (0.9915 < 0.9968) —
`best_seen` checkpointing is exactly why that peak is recoverable;
both genomes are now being scored on the all-120 official set
(`eval_g30_pop16_all120.py`) to answer: did grid-30-native selection
beat the grid-15-transfer bar (0.9631@100 / 0.9992@300 / 119 solved)?

**Grid-30 pop32 run (still in flight):** gen 5/30, early best 0.9924
(gen 5) — already at the pop16 run's final-gen in-sample level in one
sixth of the generations, though in-sample fitness is not the final
yardstick (all-120 is). Slower per gen than pop16 (~14–18k s vs ~8–12k
s): double the genomes to evaluate + shared GPU.

**Efficiency work — result (2026-11-26):** the eval loop IS the bottleneck
(~69k-param phenotype adapted 100–300 steps per task per genome, all
sequential). Tested CPU-thread + per-thread-CUDA-stream parallelization of
the per-task eval (`bench_parallel_eval2.py`, 12 grid-30 episodes, 100 Adam
steps): on the **contended** GB10 (vLLM engine + 2 training runs co-resident)
it yields only **~1.2x** (sequential 913s → 2 threads 756s), and the
threaded scores differ from the sequential reference by >1e-6 (concurrent
cuBLAS kernel scheduling on a shared GPU adds low-order FP variance). The
bisect (`bisect_mt_hang.py`) confirmed threads + streams + CPPN encode are
all safe (no deadlocks at small scale; the first bench's stall was the
bench's own per-thread full-list bug, not a torch issue). **Verdict: not
worth a protocol change while the GPU is shared** — the parallel win on this
box comes from running multiple runs concurrently (the pop16 + pop32 runs
are exactly that) rather than from threads inside one run. Re-test the
threaded path when the GPU is less contended; if it then shows a clean 2x+
with identical results, wire it into `evaluate_genome`'s eval loop (design
is in `bench_parallel_eval2.py`).

**The bar the grid-30 runs must clear:** the *cheap* option — transfer the
grid-15 genome and just run it at grid 30 — already scores 119/120 @300
(0.9992) and 0.9631 @100. A grid-30-native genome must beat that to justify
the retraining.

---

## 8. How to run

```bash
# Activate the venv (has torch, neat, arckit).
.venv/bin/python train_cppn_arc.py \
  --phenotype gated --attn-dim 48 --attn-heads 4 --attn-layers 2 \
  --grid-size 30 --channels 8 \
  --pop-size 16 --n-eval 12 --generations 30 \
  --sgd-steps 12 --eval-sgd-steps 100 --sgd-lr 0.10 \
  --in-context-optimizer adam --adam-lr 0.01 \
  --cppn-hidden 48 --seed 0 \
  --save-name cppn_arc_grid30_adam100_pop16_e12_s0.pkl
```

Key flags:
- `--in-context-optimizer {sgd,adam}` + `--adam-lr` — the in-context
  optimizer for the SGD-task and eval adaptation. **Adam 0.01 is the
  established protocol**; SGD (clip 10) is the default for backward compat.
- `--eval-sgd-steps` — in-context steps used for fitness (selection budget).
  100 is validated. `--sgd-steps` — in-context steps per inner meta iteration.
- `--fixed-eval` — sample the eval set once and reuse it (OFF by default;
  rotating is the current protocol).
- `--grid-size` — 15 or 30 (30 = full train+test pools).
- `--pop-size`, `--n-eval`, `--generations`, `--seed` — outer NEAT knobs.
- `--smoke` — a tiny 1-gen end-to-end check.

Judging a saved genome (no training): `eval_all120_grid30.py` (all 120
official tasks, read at 100 and 300 steps), `eval_official_test.py`
(grid-15 subset), and `eval_set13_adam.py` (the 16-task train holdout).

---

## 9. File map (current line)

| File | What |
|---|---|
| `train_cppn_arc.py` | The whole pipeline (config, phenotypes, substrate, encode/adapt/accuracy, meta-loss, NEAT loop, CLI, per-gen checkpointing). |
| `CPPN_TRAINING.md` | Full running research log (every experiment, result, and decision). |
| `eval_all120_grid30.py` / `.jsonl` | All-120 official baseline at grid 30 (genome vs random, @100 and @300, per-task). |
| `eval_official_test.py` | Grid-15 subset of the official test set (9 tasks), SGD vs Adam. |
| `eval_set13_adam.py` | 16-task unseen train holdout (the set-13 yardstick). |
| `diag_adam_budget_grid30.py` | Eval-budget probe at grid 30 (10/20/50/100/300). |
| `diag_selection_noise.py` | Selection-noise floor (episode-draw variance). |
| `diag_official_budget_grid30.py` | Official big-grid budget probe (load-bearing test). |
| `launch_grid30_adam_pop16_e12_s0.sh` | The grid-30 pop16 run. |
| `launch_grid30_adam_pop32_e12_s0.sh` | The grid-30 pop32 A/B. |
| `bench_parallel_eval.py` | Benchmark for the parallel-eval speedup. |
| `cppn_arc_*.pkl` | Saved winner genomes (one per run). |
