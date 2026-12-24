# Current training setup — in plain English

This is the "what is actually running right now" write-up for the CPPN
meta-learner line in `train_cppn_arc.py`. It explains the data shapes,
how the loops are nested, and where the reward/loss comes from — in
common-place language, not paper language. The current recipe (grid-30,
Adam in-context) is the reference; the in-flight runs are noted where
they differ.

A one-paragraph version:

> We have a tiny network (the **genome**) whose job is to *print out the
> starting weights* of a real ARC-solver network (the **phenotype**).
> We train the genome with evolution (NEAT). For each genome we check:
> if you start the solver at those weights and then fine-tune it a bit on
> one example task, how close do the weights end up? A genome that produces
> weights needing *less* fine-tuning wins — because it means it had a
> good starting guess. Separately, we score each genome by solving a few
> tasks with only a little fine-tuning and counting correct cells; that
> score is its fitness. Evolution keeps the best genomes.

---

## 1. What a "task" and an "episode" are, and the shapes

**A task** is one ARC puzzle: a set of example (input grid → output grid)
pairs plus, at test time, a query input whose output we must predict.

**An episode** is one task turned into tensors for one trial. Built by
`ARCStore.make_episode` (which delegates to `make_challenge_episode`, the
ARC-challenge protocol):

- The **demos are ALL of the task's train example pairs** (input → output).
  There is no `max_demos` cap and no held-out train query — `max_demos` is
  accepted for call compatibility and ignored.
- The **query is the task's real TEST input**, and the **target is the
  task's real TEST output**. This is the scored prediction: the model adapts
  on the train demos, then must produce the test output. (The old protocol
  instead held out one *train* pair as the query with ≤3 demos; that was
  leaky and has been replaced.)
- Every grid is **padded with zeros to a square `S × S`** (here `S = 30`,
  called `grid_size`), top-left anchored. Colours (0–9) are **divided by 9**
  so every cell is in `[0, 1]`.
- The true (unpadded) height/width of each grid is remembered, so the
  sequence encoder can truncate to the real cells later.

Resulting shapes (with `S = 30`, `D = ` number of train demos, `C = 10`
colour classes):

| tensor | shape | meaning |
|---|---|---|
| `demo_in`  | `[D, C, S, S]` | ALL train input example grids |
| `demo_out` | `[D, C, S, S]` | ALL train output example grids |
| `query_in` | `[C, S, S]`  | the real TEST input we must transform |
| `target`   | `[C, S, S]`  | the real TEST output (for scoring) |
| `shape`    | `(h, w)`    | true size of the target grid |

Only the top-left `h × w` of `target` is real; the rest is padding.

**What the phenotype receives** is not those four tensors directly — they
are flattened into **one token sequence** (`episode_to_sequence`):

```
[demo0_in][demo0_out][demo1_in][demo1_out]...[demoK_in][demoK_out][query_in]
```

- Each demo grid is **truncated to its real (unpadded) size** (padding
  cells are dropped, so the model only sees real cells). The query-in grid
  is kept at full `S × S` so the output map is a uniform `S × S`.
- Every cell becomes a **token** with: its colour (0–9), its row, its col,
  a **role** (0 = demo-in, 1 = demo-out, 2 = query-in), and its position
  within its own grid.
- The model embeds `token = color_emb + row_emb + col_emb + role_emb +
  seq_emb` → a vector of dimension `attn_dim = 48`.
- The sequence length `L` is variable: roughly `2 × (sum of demo cell
  counts) + S²`. With `S=30`, the query alone is 900 tokens.

The phenotype's **output** is a logit map `[1, C, S, S]` — for every cell of
the query grid, a score for each of the 10 colours. We predict by taking
`argmax` over colours, and compare only within the true `h × w` region.

---

## 2. The phenotype (the network the genome generates)

The phenotype is the **`gated`** architecture: three different "brains" run
in parallel, each producing a full `[1, C, S, S]` logit map, and the answer
is a **weighted mixture** of them:

1. **DeltaNet** — fast-weight memory (contextual memory).
2. **Self-attention** — a 2-layer transformer (`attn_dim 48`, 4 heads) for
   global reasoning.
3. **Conv** — a small conv stem for local/spatial operations.

The mixing weights are a 3-value **gate** `g`, and
`logits = Σᵢ softmax(g)ᵢ · logitsᵢ`. The crucial point: **the gate is part
of the encoded weight vector**, so the genome can lean one architecture or
another per task. The whole phenotype is ~69k parameters, but the genome
does not store all of them as numbers — it *generates* them.

---

## 3. The genome → weights step (encoding)

The genome is a **CPPN** (a small feed-forward network, ~50–90 nodes for
`cppn_hidden=48`). You query it at a set of **coordinate points**; at each
point it emits a scalar, and those scalars, laid out in order, are the
phenotype's flat parameter vector.

- There are `N` coordinates (one per phenotype parameter) and each has
  `substrate_dim = 5` axes, so the CPPN is queried with a `[N, 5]` matrix
  and outputs a `[N]` vector = all the phenotype weights, including the
  3-value gate.
- **Dynamic substrate:** the coordinates are *shifted per task*. The shift
  is a closed-form function of the query grid's statistics (clamped to a
  small radius). So the **same genome emits different weights for different
  tasks** — that is how one genome covers the whole ARC distribution.
- The CPPN itself is trained on **CPU** (a PyTorch-NEAT quirk); the encoded
  vector is moved to the GPU *differentiably*, so gradients can flow back
  into the CPPN.

---

## 4. The loops, inside-out

The nesting is: **outer NEAT loop → per-genome pipeline → (meta inner loop,
then eval loop)**.

```
for generation in 1..generations (30):
    # 1. sample the work for this generation (SHARED across the population)
    sgd_ep  = one random task-episode        # the meta-training task
    eval_eps = n_eval (12) random task-eps   # the fitness tasks
      (rotating every generation from the full 1000-task train pool —
       NOT a fixed set, because a fixed 12-task set saturated at 1.0)

    for genome in population (16, or 32, or 96-hidden variants):
        # --- META-TRAIN the genome on sgd_ep (the "reward" part) ---
        for it in 1..cppn_iters (6):
            W_init  = cppn(substrate)            # encode, grad → cppn
            load W_init into a fresh phenotype
            fine-tune the phenotype on sgd_ep    # in-context adaptation
            W_after = phenotype weights (detached)
            meta_loss = f(W_after, W_init)       # see §5
            backprop meta_loss into the CPPN; step the CPPN optimizer

        # --- EVALUATE the genome (the "fitness" part) ---
        fitness = 0
        for ep in eval_eps:                       # 12 tasks
            W_init = cppn(substrate_for(ep))
            load into fresh phenotype
            fine-tune a little on ep             # eval_sgd_steps (=100)
            fitness += fraction of correct cells on ep
        genome.fitness = mean over the 12 tasks

    # 2. NEAT does selection: keep the best, breed, mutate → next population
    # 3. (our addition) save the best genome seen so far to a .ckpt
```

Two important asymmetries:

- **Meta-training uses ONE task** (`sgd_ep`) and asks "how much did the
  weights move?" It never looks at the answer's correctness — only at the
  *size of the update*.
- **Evaluation uses 12 tasks** and asks "how many cells are right?" That
  accuracy is the fitness that drives evolution.
- Within one generation every genome sees the *same* `sgd_ep` and the
  *same* 12 eval episodes — a fair comparison, and it makes within-generation
  ranking noise-free.

---

## 5. The reward / loss setup

There are two distinct losses, and they answer different questions.

### (a) The meta-loss (trains the genome) — the "reward"

Default is **first-order "delta"** loss:

```
meta_loss = mean_over_params( (W_after − W_init)² )
```

where `W_after` is detached. In plain English: *"the genome is punished for
initialising the weights far from where fine-tuning settles them."* Small
delta = the starting guess was good = low loss = rewarded.

Three sub-options that matter:

- **Weighting:** `mean` (average over every parameter coordinate) vs
  `per_param` (average the per-tensor squared deltas, so a tiny 3-value gate
  and a big weight matrix count equally). `per_param` exists because with
  plain `mean`, tiny tensors get drowned out by big ones and barely learn.
- **Gate signal:** the gate is tiny, so its delta signal is weak. Optionally
  you blend in the *task-loss gradient* w.r.t. the gate
  (`gate_meta=task`, damped by `gate_task_scale`):
  `(1−s)·delta + s·task`. Full `task` (s=1) over-commits one branch per task
  and overfits, so a damped blend is the sensible middle.
- **MAML alternative:** second-order — minimise the *post-adaptation task
  loss*, backpropagated through the inner steps. The delta loss is cheaper
  and is what the current runs use.

There is a **NaN guard**: if the inner adaptation diverges and the loss is
non-finite, we *skip* the meta-update for that step (a NaN'd CPPN would make
every genome predict "all background" and freeze the whole run).

### (b) The fitness (drives evolution) — mean cell accuracy

On each of the 12 eval tasks, after a little in-context fine-tune, the
phenotype predicts a `[1, C, S, S]` logit map; we `argmax` to colours and
count the **fraction of cells correct** within the true `h × w` region.
Fitness = the mean of that fraction over the 12 tasks. This is a 0–1 score.

---

## 6. The in-context fine-tuning (the "little bit of adaptation")

`sgd_adapt` fine-tunes the phenotype on one episode. Two optimizer modes:

- **SGD** (the original protocol): plain SGD, `lr = 0.1`, gradient norm
  clipped at **10**. (Clip at 1.0 is stale — it throttled the healthy gated
  mix; the gated line trains with grad norms ~10–80, and 1.0 cut accuracy
  roughly in half. Clip 10 tames the diverging plain-attention line without
  touching the healthy line.)
- **Adam** (the current runs): `lr = 0.01`, no clipping — adaptive per-param
  steps keep things stable. This was the single biggest lever: it lifted the
  same genome from 0.8544 → 0.9837 on the unseen set.

The **number of fine-tune steps** is the key budget knob:
- meta inner loop: `sgd_steps = 12`
- evaluation: `eval_sgd_steps = 100` (the "100-step" protocol that the
  current genome is judged on; 300 is the Adam-alone ceiling used only for
  final verdicts)

---

## 7. The outer NEAT (evolution) settings

The genome is evolved by NEAT with these settings (from
`neat_config_text`):

- Population 16 (or 32 in the pop A/B), 30 generations, elitism 2,
  survival threshold 0.25, species fitness = max, max stagnation 20.
- **Mutation rates** (the knobs that let the genome grow/shrink):
  - connections: add 0.40, delete 0.10
  - hidden nodes: add 0.30, delete 0.05
  - weights: mutate 0.80 (power 0.5), replace 0.10, value range [−5, 5]
  - biases: mutate 0.70 (power 0.5), replace 0.10, range [−5, 5]
  - activation: mutate 0.10 over {tanh, sigmoid, identity}
  - enabled (toggle): 0.01
- `cppn_num_hidden` is the **target** number of hidden nodes (96 for the
  current champion, 48 for the former) — NEAT grows toward it.

**Meta-optimizer:** the CPPN is stepped with **SGD at `cppn_lr = 5e-3`**
(the hidden-96 champion uses `2.5e-3` — halved to compensate for the ~2×
CPPN fan-in of the same delta meta-loss).

---

## 8. Architectural decisions (the non-obvious choices, and why)

- **A genome that *generates* weights, rather than being the weights.**
  This is the whole thesis: the genome is a compact, evolvable weight
  generator; the phenotype is the actual solver. The meta-loss rewards
  generators whose output needs little fine-tuning.
- **Dynamic (task-shifted) substrate.** The same genome emits task-dependent
  weights because the CPPN is queried at coordinates shifted by the task's
  own statistics. This is how one genome spans the whole ARC distribution
  instead of memorising one task.
- **Gated 3-branch phenotype with a CPPN-emitted gate.** Each task family
  leans a different architecture; the gate is learned, not fixed.
- **Delta (first-order) meta-loss over MAML.** Cheaper, and the measured
  winner; the genome only feels *where* the weights landed, not the whole
  backprop path.
- **Adam lr 0.01 for in-context adaptation** (not SGD). Empirically the
  single biggest lift in the line; it is what made the genome's advantage
  show up on hard tasks.
- **Rotating 12-task eval from the full 1000-task pool** (not fixed). A
  fixed 12-task set saturated at 1.0 and stopped discriminating; rotating
  keeps selection signal alive across 30 generations.
- **Grid 30, not 15.** Unlocks all 120 official test tasks and all 1000
  train tasks (grid-15 only fit 9/120 and ~599/1000).
- **Per-generation checkpointing.** Saves the best genome *seen so far*
  after every generation, so an interrupted multi-hour run is never lost —
  and it caught the champion's gen-22 peak, which the final gen-30 winner
  did not reach.
- **CPPN on CPU, phenotypes on GPU, differentiable move between them.**
  Works around a PyTorch-NEAT limitation while keeping gradients flowing
  into the genome.
- **Clip 10 for SGD, none for Adam.** Matches the measured gradient-norm
  behaviour of the healthy gated line.

---

## 9. The exact current recipe (what the in-flight runs use)

| knob | value |
|---|---|
| `phenotype` | gated (dn + attn + conv, 3 branches) |
| `grid_size` | 30 |
| `max_demos` | (ignored — challenge protocol uses ALL train demos) |
| `channels` / `out_channels` | 8 / 10 colours |
| `attn_dim` / `attn_heads` / `attn_layers` | 48 / 4 / 2 |
| `pop_size` | 16 (champion) · 32 (pop A/B, rejected) |
| `cppn_hidden` | **96 (champion)** · 48 (former) |
| `n_eval` | 12 (rotating) |
| `generations` | 30 |
| `cppn_iters` / `sgd_steps` | 6 / 12 (meta inner loop) |
| `in_context_optimizer` | adam, `adam_lr 0.01` |
| `eval_sgd_steps` | 100 (selection) · 300 (final verdict) |
| `meta_loss` / `cppn_lr` | delta / 5e-3 (2.5e-3 for h96) |
| `seed` | 0 |

**Reference results** (all 120 official test tasks, grid 30):

Scoring was corrected on 2026-12-22 to the **ARC-challenge protocol**: adapt on
ALL train demos, predict the real TEST output, and score an **exact grid match**
(every cell correct) — the way the ARC team scores.  The old protocol held out a
*train* pair as the query with ≤3 demos and used cell accuracy ≥0.99 as
"solved", which was leaky.

- **OLD protocol (superseded):** h96-final scored 0.9840 @100 / 0.9999 @300 /
  119-of-120 cell-solved.
- **CHALLENGE protocol (current):** h96-final scores **0.9711 @100 / 0.9969
  @300 mean cell accuracy / 116-of-120 cell-solved**, with the exact-match solve
  count lower still (reported per-run in `results/eval_h96_challenge_all120.jsonl`
  under `exact_match_300`).  The drop vs the old number is the removed leakage —
  the 119/120 was real skill, not a scoring artifact, but exact-match is the
  honest bar.

A random init scores 0.7731 / 0.9183 / 42 under the old protocol, so the genome
is load-bearing (it solves the hard tasks that Adam-from-random cannot). The
population A/B (16→32) went the other way: 0.9567 @100 — bigger populations hurt
under the rotating-12 eval (selection noise).
