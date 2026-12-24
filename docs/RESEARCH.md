# CPPN Meta-Learner for Few-Shot ARC — Method & Current State

> **SCORING CORRECTION (2026-12-22).** Every "119/120", "0.9999", and
> "held-out test grid" number below was produced under the OLD eval protocol:
> adapt on ≤3 demos with a held-out *train* pair as the query, and count
> cell accuracy ≥0.99 as "solved". That was leaky. The eval has since been
> corrected to the **ARC-challenge protocol** — adapt on ALL train demos,
> predict the real TEST output, and score an **exact grid match** (every cell
> correct), the way the ARC team scores. Under the corrected protocol the
> hidden-96 champion scores **0.9711 @100 / 0.9969 @300 mean cell accuracy /
> 116-of-120 cell-solved**, with the exact-match solve count lower still (see
> `results/eval_h96_challenge_all120.jsonl`, field `exact_match_300`). The
> historical tables in this doc are kept as an accurate record of the OLD
> protocol; do not quote them as current. See `docs/latest.md` §9 for the
> current recipe and numbers.

> The live research in this repo is **not** the original MuZero/NEAT ARC agent
> (see `README.md` for that). It is a separate, single-file experiment in
> `train_cppn_arc.py`: a neuroevolved CPPN that generates a small few-shot ARC
> solver, meta-trained so its initial weights need little in-context
> adaptation. This document describes that method, the current results, and
> how to run it. Last updated: 2026-12-02.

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
**solves 119 of 120 official tasks** at 300 in-context steps (0.9999 mean
for the hidden-96 champion) and beats a random init by **+0.190 at just
100 steps** (sample efficiency) and **+0.081 at 300** (real accuracy). The
CPPN's encoded init is *load-bearing* — it solves 33 "hard" tasks that
Adam-from-random cannot, even with 300 steps. The current champion is the
**hidden-96 genome** (`genomes/cppn_arc_grid30_adam100_pop16_h96_s0.pkl`):
0.9840 @100 / 0.9999 @300 / 119 solved — it beats the cheaper grid-15
transfer option at @100 by +0.021 and the old hidden-48 champion by
+0.012.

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
| **Population size** | 8 vs 16 vs 32 | 8→16 gained +0.031 (pre-rotating-eval era). **16→32 HURT out-of-sample** (0.9722 → 0.9567 @100, in-sample fitness went UP while OOS went DOWN = selection noise). pop16 is the ceiling under the rotating-12 protocol. |
| **CPPN hidden** | 14/48/96 | **48→96 was a BIG move (+0.0118 @100, the biggest single-axis gain of the grid-30 era) and made h96 the new champion** (0.9840 @100 / 0.9999 @300 / 119 solved). Capacity was binding — the weight generator was under-sized. Next: 96→144/192. |
| In-context lr, sgd steps | small or null moves | |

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
| All 120 official, grid 30, Adam-100 | **h96-final (CHAMPION)** | **0.9840** |
| All 120 official, grid 30, Adam-100 | grid-30 pop16 h48 bestseen (former champion) | 0.9722 |
| All 120 official, grid 30, Adam-100 | grid-30 pop16 gen-30 winner | 0.9705 |
| All 120 official, grid 30, Adam-100 | grid-15 winner, transferred | 0.9631 |
| **All 120 official test tasks, grid 30, Adam-300** | **h96-final** | **119/120 (mean 0.9999)** |
| All 120 official, grid 30, Adam-300 | grid-15 winner, transferred | 119/120 (0.9992) |
| All 120 official, grid 30, Adam-300 | grid-30 pop16 h48 bestseen | 118/120 (0.9985) |
| All 120 official, grid 30, Adam-300 | pop32 final / bestseen | 109 / 112 (0.9888 / 0.9883) |
| All 120 official, grid 30, Adam-300 | random init | 42/120 (mean 0.9183) |

- **Champion: h96-final** (CPPN hidden 96, gen-30 saved winner = best-seen)
  — 0.9840 @100 / 0.9999 @300 / 119 solved. Biggest single-axis gain of the
  grid-30 era: capacity (genome 54→97 nodes) was binding. Fixes 5 of the
  old champion's 7-task @100 failure list; remaining failure list:
  da515329, 981571dc, db0c5428.
- **pop32 confirmed harmful:** 0.9567 / 0.9456 @100 — worst of every
  grid-30 genome. Bigger population + 12 rotating eval tasks = selection
  noise, not signal. pop16 stays the default.
- The **single miss** for the transfer genome is task `8e5c0c38` (0.911 @300;
  it *degrades* from 0.994 @100 — an overfit task, and random is actually
  higher there).
- **All 33 "hard" tasks** (random@300 < 0.90) are solved by the genome.
- The genome's value on the true distribution: **+0.190 @100 steps** (sample
  efficiency), **+0.081 @300** (real accuracy).
- **Selection is sound:** within-generation ranking is noise-free (all genomes
  see the same episodes); the cross-generation noise floor is std 0.026, well
  below the ~0.05 within-gen fitness spread.
- **Current failure list** (both g30 genomes lose to g15-transfer by >0.05 on
  7 tasks @100; examples: 981571dc, 8b7bacbf, d8e07eb2) — the target for the
  next iteration.

---

## 7. Verdicts — all-120 scores for every A/B run

### 2026-12-06: data audit + fitness-function analysis (`experiments/_audit_data.py`, `experiments/_fitness_analysis.py`)

Data audit (offline, against the real arckit load): train/test IDs are
disjoint (0 overlap); no ARC grid exceeds 30x30, so the grid-30 filter drops
**zero** train tasks (1000/1000 eligible — the ~599 figure was the grid-15
era); all 120 official test tasks fit at grid 30. Pair counts: 158/1000
train tasks have only 2 pairs, so 15.8% of episodes carry a single real demo
(the rest zero-pad the 3-slot tensor; mean 0.94 empty slots). No leakage
found; the split is sound.

Fitness-function study (bootstrap on the existing per-task @100 jsonl, no
GPU): under 12-task resampled eval sets, the two best genomes swap their
NEAT ranking in **12.3%** of draws with the current mean-cell-accuracy
fitness. A **trimmed mean** (drop the single best and worst of the 12) cuts
ranking inversions to **4.5%** — clearly the best of the candidates
(background-corrected 12.8%, solved-fraction 13.1%, mean+solved blend
15.6%). Background gaming is real but small: mean worst-case background
fraction of a target grid is 0.463 (so an all-background prediction averages
~0.46, never near 1). Conclusion: the pop32 selection-noise result (§7) has
a concrete mechanism — one outlier eval task per generation can flip
selection — and trimming directly addresses it without changing what is
measured. Wired as `--fitness {mean,trimmed}` (default `mean`, protocol
unchanged); A/B prepared in
`launches/launch_grid30_adam_h96_trimfit_pop16_e12_s0.sh` (identical to the
h96 champion recipe except `--fitness trimmed`; hold until the h144 eval
finishes and RAM has headroom — host was at 4 GiB free + swap on 2026-12-06).

### h144 capacity run — CLOSED (2026-12-07): capacity saturated near 96

30 gens, finished at the gen-29 fitness threshold. In-sample best 0.99865
(gen 9), final winner fitness 0.98920; genome (145 nodes, 812 conns).
Genomes in `genomes/cppn_arc_grid30_adam100_pop16_h144_s0.pkl` (+ `.ckpt`
best-seen). All-120 verdict (2026-12-07, `h144-bestseen`,
`results/eval_g30_pop16_all120_final.jsonl`):

| genome | @100 | @300 | solved@300 |
|---|---|---|---|
| **h96-final (champion)** | **0.9840** | **0.9999** | **119/120** |
| h144-bestseen | 0.9443 | 0.9821 | 86/120 |

h144 is WORSE than h96 on every axis (-0.040 @100, -0.018 @300, 33 fewer
solved) despite the best in-sample fitness of any run (0.99865) — the
second instance of the in-sample-up/out-of-sample-down signature (after
pop32). Hidden 96→144 is REJECTED: capacity saturated near 96 nodes.
`h144-final` was not scored (best-seen, the run's best-ever genome, already
fails the bar decisively; scoring it is optional). Both h144 pickles are
kept as the evidence for this verdict, same policy as pop32.
Pivot: the trimmed-fitness A/B and the 3-task failure list (da515329,
981571dc, db0c5428).

### 2026-12-02: h96 capacity + pop32 A/B verdicts

| genome | @100 | @300 | solved@300 |
|---|---|---|---|
| **h96-final — NEW CHAMPION** | **0.9840** | **0.9999** | **119/120** |
| h48 pop16 bestseen (old champion) | 0.9722 | 0.9985 | 118/120 |
| grid-15 transfer (the bar) | 0.9631 | 0.9992 | 119/120 |
| pop32-bestseen (gen-28) | 0.9567 | 0.9883 | 112/120 |
| pop32-final (gen-30) | 0.9456 | 0.9888 | 109/120 |
| random | 0.7731 | 0.9183 | 42/120 |

**Capacity hypothesis CONFIRMED.** Hidden 48→96 (genome 54→97 nodes) is the
biggest single-axis gain of the grid-30 era: +0.0118 @100 over the old
champion (the sample-efficiency axis, where genome value is largest),
+0.0014 @300, and it matches the transfer bar's 119/120. The new champion
is `genomes/cppn_arc_grid30_adam100_pop16_h96_s0.pkl` (gen-30 saved winner; here
best-seen = final, so no distinct ckpt). Per-task: h96 wins >0.05 @100 on
13 tasks, loses on only 2 (981571dc 0.92→0.70, db0c5428 0.91→0.85), and
fixes 5 of the old champion's 7-task @100 failure list (136b0064,
b10624e5, b99e7126, e8686506, edb79dae). The known overfit task
`8e5c0c38` is stable in h96 (1.000/1.000). It still trails the transfer
bar by >0.05 on exactly ONE task @100: `da515329` (0.914 vs 0.980) — the
remaining failure list is now da515329 + 981571dc + db0c5428.

**Population hypothesis REJECTED.** pop 16→32 (same h48 genomes) made
things WORSE out-of-sample: pop32-bestseen 0.9567 @100 (vs pop16's
0.9722) and pop32-final 0.9456 — the worst of every grid-30 genome,
trailing the transfer bar by 12–14 tasks @100. In-sample fitness went UP
(0.9996 vs 0.9915) while out-of-sample went down: the signature of
selection noise — a bigger population on 12 rotating tasks lets NEAT
select for the sampled 12, not the true distribution. Population scaling
is a spent lever; pop16 stays the default (cheaper wall-time, better
out-of-sample). Note the earlier 8→16 gain (+0.031) predates the rotating
eval; under the current protocol population size hurts.

**Next iteration (capacity is now confirmed to pay):**
1. **DONE 2026-12-07: hidden 96→144 REJECTED** — see the closed h144
   section above; capacity saturated near 96, h96 stays the champion recipe.
2. Trimmed-fitness A/B (`launches/launch_grid30_adam_h96_trimfit_pop16_e12_s0.sh`)
   — launch when RAM has headroom (host at ~4 GiB free + swap on 2026-12-07),
   or run on the 8-GiB-GPU/16-GiB-RAM machine (fits comfortably).
3. Attack the 3-task failure list (da515329, 981571dc, db0c5428) with
   algorithmic fixes (the overfit/budget axis, not architecture).
4. **New phenotype available: `--phenotype cmm`** (2026-12-07) — the
   Continuous Memory Machine (SakanaAI, arXiv 2610.07907) recurrent memory
   core ported from `dgx-trader/scripts/cmm_fast.py`, adapted to ARC:
   SynapseMLP write model + M-slot STM shift register + one Transformer
   memory-updater over [sink | LTM | STM] + NLM/GLU neuron model +
   Synchronizer pair-product readout, then the shared 10-way colour head.
   Every sequence position predicts causally from info through that step.
   Fully encodable by the CPPN through the existing flat-parameter
   machinery (plain nn.Module, ~15.2k params at cmm_dim 32/mem 8/ltm 4,
   attn_dim 48, grid 30 — far smaller than the gated champion's 69k, so the
   same CPPN encodes it with less dilution). Smoke-tested clean
   (`--smoke --phenotype cmm`); pytest 4/4. Untried on ARC — the trading
   line scored it a trained-null on next-day IC, so treat as exploratory:
   a cheap smoke-scale comparison vs the same-budget attention baseline
   before any 30-gen run.
5. Optionally re-test hidden 96 with a damped gate task-signal
   (`gate_meta=task`) — untested in the h96 line.

### In flight at last update (2026-11-27, superseded above)

- **grid-30 pop=32 run** — identical recipe to the pop16 run, only population
  16→32, same seed 0, so it is a controlled A/B on population size. (Gen
  ~6/30 at writing, in-sample best 0.9924 at gen 5 — already at the pop16
  run's final-gen level in one sixth of the generations, but in-sample
  fitness is not the final yardstick; all-120 is.) VRAM-neutral; costs 2×
  wall-time per gen.
- **grid-30 hidden=96 run** — capacity A/B vs the champion: identical recipe
  except `--cppn-hidden 48 → 96` (genome 97 nodes/581 conns vs 54/300) and
  `--cppn-lr 5e-3 → 2.5e-3` (halved to match the ~2× CPPN fan-in of the
  same delta meta-loss). Smoke-tested before launch. Question: is the
  weight-generator capacity-limited, or is the champion's remaining error
  (7 tasks @100, 2 tasks @300) an algorithmic/selection issue? Verdict:
  all-120 vs the champion bar (0.9722 @100 / 0.9985 @300 / 118 solved).

**Completed this session (2026-11-27):**

- **grid-30 pop=16 run** (30 gens) + **all-120 verdict**. Trajectory climbed
  0.96 → **0.9968 (gen 22, the peak) → 0.9915 (gen 30, saved winner)**.
  Both genomes scored on the full 120-task official set
  (`experiments/eval_g30_pop16_all120.py`, two parallel scoring passes, shared JSONL +
  report pass):

  | genome | mean@100 | mean@300 | solved@300 |
  |---|---|---|---|
  | **g30-bestseen** (gen-22 ckpt) | **0.9722** | 0.9985 | 118/120 |
  | g30-final (gen-30 winner) | 0.9705 | 0.9982 | 117/120 |
  | grid-15 transfer (bar) | 0.9631 | **0.9992** | **119/120** |
  | random | 0.7731 | 0.9183 | 42/120 |

  Per-task (n=120, mean g15−g30 diff): @100 **−0.0074 to −0.0092 in g30's
  favor** (g30 leads >0.05 on 14–17 tasks, g15 on 7 — a real sample-
  efficiency gain, ~3.5σ over the 120-task mean), @300 **+0.0007 to
  +0.0011 in g15's favor** (1 task each way — a tie within noise).

  **VERDICT (pre-committed rule fired):** grid-30-native selection beats the
  transfer bar at @100 — the axis where the genome's value is largest
  (sample efficiency). At @300 it is a statistical tie. **New default:
  g30-bestseen** (`cppn_arc_grid30_adam100_pop16_e12_s0.pkl.ckpt`,
  0.9722@100 / 0.9985@300 / 118 solved). This also confirms
  best-seen-checkpointing earns its keep: the gen-22 peak (in-sample 0.9968)
  outperforms the gen-30 winner (0.9915) out-of-sample. Remaining gap to
  120/120: 2 tasks g15-transfer solves but g30 doesn't at @300 (per-task
  lists in `results/eval_g30_pop16_all120_final.jsonl` + report pass); both genomes
  lose by >0.05 on 7 tasks @100 (e.g. 981571dc, 8b7bacbf) — the current
  failure list for the next iteration.

**Efficiency work — result (2026-11-26):** the eval loop IS the bottleneck
(~69k-param phenotype adapted 100–300 steps per task per genome, all
sequential). Tested CPU-thread + per-thread-CUDA-stream parallelization of
the per-task eval (`experiments/bench_parallel_eval2.py`, 12 grid-30 episodes, 100 Adam
steps): on the **contended** GB10 (vLLM engine + 2 training runs co-resident)
it yields only **~1.2x** (sequential 913s → 2 threads 756s), and the
threaded scores differ from the sequential reference by >1e-6 (concurrent
cuBLAS kernel scheduling on a shared GPU adds low-order FP variance). The
bisect (`experiments/bisect_mt_hang.py`) confirmed threads + streams + CPPN encode are
all safe (no deadlocks at small scale; the first bench's stall was the
bench's own per-thread full-list bug, not a torch issue). **Verdict: not
worth a protocol change while the GPU is shared** — the parallel win on this
box comes from running multiple runs concurrently (the pop16 + pop32 runs
are exactly that) rather than from threads inside one run. Re-test the
threaded path when the GPU is less contended; if it then shows a clean 2x+
with identical results, wire it into `evaluate_genome`'s eval loop (design
is in `experiments/bench_parallel_eval2.py`).

**The bar the grid-30 runs must clear:** the *cheap* option — transfer the
grid-15 genome and just run it at grid 30 — already scores 119/120 @300
(0.9992) and 0.9631 @100. A grid-30-native genome must beat that to justify
the retraining. **pop16 CLEARED IT at @100** (0.9722 bestseen > 0.9631,
and it leads >0.05 on more tasks than it trails); @300 is a tie. pop32 and
h96 in-sample results landed (see §7); their all-120 verdicts are the open
question — same bar.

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
- `--es-encode` (+ `--es-max-depth/--es-var-eps/--es-prune-tol`) — score
  fitness on the ES-HyperNEAT SUBDIVIDED phenotype (`es_hyperneat_lib.
  es_encode`): module regions the CPPN cannot vary are pruned to a verified
  constant, live regions keep per-point weights; the meta loop stays dense
  delta. Requires the heads schema. Exploration run in
  `launches/launch_grid30_esfit_trim_pop8_e8_s0.sh` (pop8/e8/50-step eval/
  100 gens, trimmed fitness, queued behind the heads ladder).

Judging a saved genome (no training): `experiments/eval_all120_grid30.py` (all 120
official tasks, read at 100 and 300 steps), `experiments/eval_official_test.py`
(grid-15 subset), and `experiments/eval_set13_adam.py` (the 16-task train holdout).

---

## 9. File map (current line)

| File | What |
|---|---|
| `train_cppn_arc.py` | The whole pipeline (config, phenotypes, substrate, encode/adapt/accuracy, meta-loss, NEAT loop, CLI, per-gen checkpointing). |
| `CPPN_TRAINING.md` | Full running research log (every experiment, result, and decision). |
| `experiments/eval_all120_grid30.py` / `.jsonl` | All-120 official baseline at grid 30 (genome vs random, @100 and @300, per-task). |
| `experiments/eval_official_test.py` | Grid-15 subset of the official test set (9 tasks), SGD vs Adam. |
| `experiments/eval_set13_adam.py` | 16-task unseen train holdout (the set-13 yardstick). |
| `experiments/diag_adam_budget_grid30.py` | Eval-budget probe at grid 30 (10/20/50/100/300). |
| `experiments/diag_selection_noise.py` | Selection-noise floor (episode-draw variance). |
| `experiments/diag_official_budget_grid30.py` | Official big-grid budget probe (load-bearing test). |
| `launches/launch_grid30_adam_pop16_e12_s0.sh` | The grid-30 pop16 run (complete). |
| `launches/launch_grid30_adam_pop32_e12_s0.sh` | The grid-30 pop32 A/B (complete). |
| `launches/launch_grid30_adam_h96_pop16_e12_s0.sh` | The capacity A/B — CPPN hidden 48→96 (complete; winner is the champion). |
| `launches/launch_grid30_adam_h144_pop16_e12_s0.sh` | Capacity A/B step 2 — hidden 96→144 (in flight). |
| `experiments/eval_g30_pop16_all120.py` / `_final.jsonl` | All-120 verdict harness (parallel per-genome passes + report); now scores pop16/h96/pop32 genomes via a `GENOME_SPECS` dict. |
| `experiments/bench_parallel_eval.py` / `experiments/bench_parallel_eval2.py` / `experiments/bisect_mt_hang.py` | Parallel-eval speedup benchmark + thread/safety bisect. |
| `cppn_arc_*.pkl` | Saved winner genomes (one per run). |
| `cppn_arc_grid30_adam100_pop16_e12_s0.pkl.ckpt` | Former champion (grid-30 pop16 h48 bestseen, gen-22; 0.9722@100 / 0.9985@300 / 118 solved) — superseded by h96. |
| `genomes/cppn_arc_grid30_adam100_pop16_h96_s0.pkl` | **Current champion** (h96 capacity run, gen-30 = best-seen; 0.9840@100 / 0.9999@300 / 119 solved). |
| `genomes/cppn_arc_grid30_adam100_pop32_e12_s0.pkl` / `.pkl.ckpt` | pop32 run final (gen-30) / best-seen (gen-28, distinct). |
| `latest.md` | Plain-English write-up of the current setup: data shapes, episode construction, loop nesting, meta-loss + fitness, in-context optimizer, NEAT settings, architectural decisions. |
| `docs/SHAPES.md` | Reference tables: data sources and splits, episode tensor shapes, flattened sequence format, CPPN weight generation shapes, per-stage inputs/outputs, main hyperparameters (with `train_cppn_arc.py` line cites). |
| `experiments/_audit_data.py` | Data audit: train/test overlap, grid-size distribution vs grid 30, eligibility, demo-pair counts. |
| `experiments/_fitness_analysis.py` | Fitness-function study: background-gaming exposure + bootstrap ranking-noise of candidate fitness aggregates on the scored per-task jsonl (no GPU). |
| `experiments/es_hyperneat_lib.py` / `experiments/check_es_encode.py` | ES-HyperNEAT subdivision machinery + `es_encode` (the REAL-fitness encode behind `--es-encode`); verification (dense-equivalence with pruning off, exact bias values, grad flow). |
| `launches/launch_grid30_esfit_trim_pop8_e8_s0.sh` / `launches/queued_launch_esfit.sh` | ES-fitness exploration run (heads + `--es-encode` + trimmed; pop8, e8, 50-step eval, 100 gens) + queued waiter behind the cmm→trimfit→heads→heads-L3 ladder. |
| `launches/launch_grid30_adam_h96_trimfit_pop16_e12_s0.sh` | Trimmed-mean fitness A/B vs the h96 champion recipe (prepared; launch when RAM has headroom). |
| `RETROSPECTIVE.md` | Sit-down with the effort to date: what it cost, the algorithm, the score journey, what worked / didn't, caveats, current state. |
