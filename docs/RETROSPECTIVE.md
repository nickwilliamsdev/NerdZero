# Retrospective — the CPPN ARC meta-learner line

> **NOTE (2026-12-22):** all scores in this retrospective were measured under
> the OLD (leaky) eval protocol — ≤3 demos, held-out *train* query, cell
> accuracy ≥0.99 as "solved". Eval has been corrected to the ARC-challenge
> protocol (ALL demos, real TEST input→output, exact grid match). Current
> honest numbers: h96-final 116/120 cell-solved, mean 0.9969 @300, with a lower
> exact-match count. See `docs/latest.md`.

A sit-down with what we've done so far: the algorithm, the effort
actually spent, the score curve over time, what worked, what didn't, and
where we are right now. Companion docs: `RESEARCH.md` (method),
`latest.md` (plain-English setup), `CPPN_TRAINING.md` (full running log).

---

## 1. The idea in one breath

Instead of training one big ARC-solver, we train a **tiny network (the
genome, a CPPN) whose job is to *write down the starting weights* of a
small ARC-solver (the phenotype)**. We meta-train the genome with
evolution (NEAT) so that its emitted starting weights need very little
fine-tuning: a genome that lands the solver "close to solved" from the
get-go wins, because it means the genome had a good guess about what kind
of task is in front of it. The genome can also *shift its own encoding
per task* (dynamic substrate), so one genome covers the whole ARC
distribution instead of memorizing one puzzle. At solve time we do a
little in-context adaptation (Adam, ~100–300 steps) and read the answer.

## 2. What the effort actually cost

Real numbers, not estimates:

| Item | Amount |
|---|---|
| GPU wall-time, training runs (this grid-30 era) | **~299 h** (pop16: 72.6 h · h96: 78.3 h · pop32: 147.4 h · h144 in flight) |
| All-120 verdict scoring | 840 task×genome rows scored (120 tasks × 7 genome arms), ~18 h of parallel eval wall-time |
| Training runs launched (grid-30 era) | 4 complete + 1 in flight (h144), plus pop8-era and grid-15 Adam runs before them |
| Probes/diagnostics written and run | ~9 (budget, selection-noise, parallel-eval, deadlock bisect, official budget, Adam ceiling, Adam budget, set-13) |
| Repo commits on this line | ~133 (whole repo), with the grid-30 era alone ≈ 30+ |
| Scripts/harnesses/docs created | ~49 .py/.sh/.md files, including 3 launch scripts, 2 verdict harnesses, 3 benchmark scripts, 3 research docs |
| Human turns / days | ~10 calendar days (Nov 23 → Dec 2), most compute running unattended on a shared GB10 |

Two efficiency notes worth remembering: (1) per-generation
checkpointing made every multi-day run safely interruptible — it caught
the old champion's gen-22 peak, which the final gen-30 genome did not
reach; (2) on the shared GB10, the paying parallelism was **running
multiple runs concurrently** (measured 2-thread eval inside one run: only
1.21× with FP variance), not threads within one run.

## 3. The algorithm (short version — full detail in latest.md)

**Data.** One task → one episode: up to 3 demo input/output grid pairs
plus one query input to predict; all grids zero-padded to 30×30, colours
normalised to [0,1]. The phenotype sees this flattened into one token
sequence (per-cell colour + row + col + role embeddings, ~900 tokens for
the query grid) and emits a [10, 30, 30] logit map — argmax over colours
is the predicted grid.

**Phenotype.** Gated 3-branch solver (~69k params): a DeltaNet
(fast-weight memory) + a 2-layer transformer (global reasoning) + a conv
stem (local ops). A 3-way softmax **gate mixes the branches** — and the
gate is part of the vector the genome emits, so the genome can lean a
different architecture per task family.

**Genome.** A PyTorch-NEAT CPPN. You query it at N coordinate points
(one per phenotype parameter, 5 substrate axes each); the outputs are
the phenotype's flat weights. The coordinates are shifted per task by a
closed-form function of the task's statistics → task-specific weights
from the same genome. Currently hidden=96 (~97 nodes / ~581 conns) for
the champion.

**Loops.** Outer NEAT loop (pop 16, 30 generations). Each generation:
sample 1 meta-task + 12 rotating eval tasks (shared by the whole
population — makes within-generation ranking noise-free). Per genome:
(a) 6 meta-iterations of *encode → load → fine-tune on the meta-task →
delta meta-loss* where the loss is `mean((W_after − W_init)²)` — "the
genome is punished for starting far from where fine-tuning settles";
(b) evaluate on the 12 tasks: encode → fine-tune 100 Adam steps → mean
cell accuracy = fitness. NEAT selects/breeds/mutates; best-seen genome
saved every generation.

**Two losses, two questions.** The meta-loss trains the genome and only
looks at *how far the weights moved* (never correctness). Fitness drives
evolution and looks only at *how many cells are correct*. The in-context
optimizer is Adam lr 0.01 (the single biggest lever found — see below).

## 4. The score journey (what actually happened, in order)

| Phase | What we tried | Result | Lesson |
|---|---|---|---|
| 1. First genome (SGD protocol) | pop8, grid-15, SGD clip-10, 300-step eval | ~0.75 in-sample | Baseline; ceiling suspected |
| 2. Architecture variants | deeper branch, 4th lookup branch | 0.85 / 0.84 unseen — both lost | Selector never committed to new branch; architecture was NOT the bottleneck |
| 3. **Adam in-context** | same genome, Adam lr 0.01 | 0.8544 → **0.9837** with zero retraining | **The biggest single move of the whole project.** The 0.85 ceiling was optimizer-limited, not expressivity-limited |
| 4. Adam meta-run (grid-15) | pop16, Adam, 30 gens | 1.0000 on 16-task holdout + 9/9 official-test-fitting-15 | Selection saturated on fixed 12-task eval → rotating full-pool eval introduced |
| 5. **Grid 15 → 30** | same recipe, bigger grids | unlocks all 120 official + all 1000 train tasks (vs 9/120 & 599/1000) | Necessary for any real verdict; genome *transfers* (grid-15 genome scores 0.9631/0.9992/119 at grid-30) — that became the bar |
| 6. pop16 grid-30 (30 gens) | rotating-12, seed 0 | in-sample 0.9968 (gen 22); **all-120: 0.9722@100 / 0.9985@300 / 118** | Beats the transfer bar at @100 (~3.5σ) → grid-30-native earned its compute; best-seen (gen 22) beat the saved final → checkpointing paid |
| 7. **Population 16 → 32** | same recipe, pop32 | in-sample 0.9996 UP, all-120 **0.9567@100 DOWN** | **Population scaling rejected** — bigger pop + 12 rotating tasks = selection noise, not signal. Worst genome of the era |
| 8. **CPPN hidden 48 → 96** | same recipe, 2× genome | in-sample 1.0000; all-120 **0.9840@100 / 0.9999@300 / 119** | **Capacity confirmed binding.** Biggest single-axis gain of the grid-30 era (+0.012 @100); fixed 5 of the old champion's 7-task failure list |

**Where the number came from:** random init on the same protocol scores
0.7731@100 / 0.9183@300 / 42 solved. So the champion's advantage is
**+0.211 at 100 steps** (sample efficiency) and **+0.082 at 300** (real
accuracy), and the genome solves all 33 "hard" tasks (random@300 < 0.90)
that Adam-from-random cannot — the encoded init is load-bearing, not a
nice-to-have.

## 5. Current scoreboard (all 120 official test tasks, grid 30)

| genome | @100 | @300 | solved@300 |
|---|---|---|---|
| **h96-final — CHAMPION** | **0.9840** | **0.9999** | **119/120** |
| h48 pop16 bestseen (former champion) | 0.9722 | 0.9985 | 118/120 |
| grid-15 transfer (the bar) | 0.9631 | 0.9992 | 119/120 |
| pop32 bestseen / final | 0.9567 / 0.9456 | 0.9883 / 0.9888 | 112 / 109 |
| random | 0.7731 | 0.9183 | 42/120 |

Remaining failures vs the transfer bar (h96): **da515329** (0.914 vs 0.980
@100), **981571dc** (0.70 — h48 had 0.92, so h96 *lost* this one),
**db0c5428** (0.85). The `8e5c0c38` overfit from the transfer era is
stable in h96 (1.000/1.000).

## 6. What worked (in order of impact)

1. **Adam lr 0.01 for in-context adaptation** — +0.13 on a fixed genome,
   zero retraining. Every later gain stacked on this.
2. **Grid 30** — made the real test set reachable; without it the whole
   "all 120" verdict didn't exist.
3. **CPPN capacity (48 → 96)** — +0.012 @100. The weight generator was
   genuinely under-sized; doubling it paid.
4. **Rotating 12-task selection** — kept the signal alive across 30 gens
   where a fixed eval saturated at 1.0.
5. **Gated 3-branch phenotype** — the task-family → architecture
   mismatch is real; a learned gate beats any fixed mix.
6. **Delta (first-order) meta-loss** — cheaper than MAML, won at every
   budget tested; the "distance to settled weights" signal is enough.
7. **Per-gen best-seen checkpointing** — recovered a better genome than
   the saved final in the h48 line.
8. **Concurrency across runs** — the only parallelism that paid on the
   shared GB10.

## 7. What didn't (and why it matters)

- **Bigger population (16 → 32):** hurt out-of-sample. Selection noise
  scales with population when the eval set is small. pop16 is the
  ceiling under rotating-12; more signal requires more eval tasks per
  genome (cost) or a better surrogate, not more genomes.
- **Architecture changes (deeper branch, 4th branch):** the gate never
  commits to a new branch — the selector rewards the mix it already
  knows. Phenotype expressivity was a non-issue; optimizer and genome
  capacity were the real constraints.
- **Threads inside one run:** 1.21× on a contended GPU with FP variance.
  Fine to revisit on a quiet GPU; not worth a protocol change now.
- **Fixed 12-task eval:** saturates at 1.0 → selection blindness. Killed
  in favor of rotation, but rotation reintroduced cross-generation
  noise (std 0.026) that the pop32 experiment showed can dominate.
- **MAML meta-loss:** correct in principle, lost to delta everywhere —
  the second-order signal isn't worth 30× the inner backprop.

## 8. Honest caveats

- Seed 0, single run per axis. The +0.012 capacity gain is >3σ over 120
  tasks, but a second seed would sharpen every claim in this document.
- "Solved 119/120" is at **300** in-context steps; the headline @100
  number (0.9840) is the fair one for sample efficiency — at @300 even
  random reaches 0.9183, so @300 measures the genome's hard-task
  knowledge, not its starting guess.
- The genome is judged on the *train-eligible* pool for selection but
  scored on the official test split for verdicts — no test-set leakage
  in selection, but the 1000-task train pool and the 120 test tasks come
  from the same ARC task family, so "generalization" means
  same-distribution, not cross-domain.
- In-sample 1.0000 on 12 tasks is selection optimism, never a result.
  Every number that matters in this doc is the out-of-sample all-120
  one.

## 9. Where we are right now (2026-12-02)

- **Champion:** h96 genome — 0.9840 @100 / 0.9999 @300 / 119 solved.
  Committed.
- **In flight:** hidden **144** (capacity A/B step 2, pop16/seed 0,
  cppn-lr held at 2.5e-3). Gen 5 so far, in-sample peak 0.9700 (gen 2)
  — pacing ahead of where h96 was at gen 2 (0.9392), but in-sample
  leading ≠ OOS leading; the pop32 lesson says we judge on all-120 only.
  Bar to beat: 0.9840 @100 / 0.9999 @300.
- **If h144 ≤ h96:** capacity has saturated near 96 → pivot to the
  3-task algorithmic failure list (da515329, 981571dc, db0c5428) —
  early-stopping/budget work, not architecture.
- **If h144 > h96:** capacity is still paying → consider 192, and a
  second seed to confirm before calling it.

## 10. The one-paragraph bottom line

We set out to learn whether a compact evolvable weight-generator could
beat "just fine-tune from random" on ARC. It did, by a wide margin
(+0.211 @100 steps, +0.082 @300, 119/120 solved vs 42/120 for random),
and the gains came almost entirely from three boring-looking levers —
the in-context optimizer (Adam), task coverage (grid 30), and genome
capacity (hidden 96) — not from fancy architecture. The population-size
lever went the wrong way, which is exactly what selection noise should
do. The open question is how wide the weight generator can go before
capacity stops paying (h144 in flight) — and, either way, the last three
unsolved tasks are now the whole frontier.
