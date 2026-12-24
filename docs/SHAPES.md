# Input shapes and data flow of the CPPN training script

Reference tables for `train_cppn_arc.py` under the current configuration
(gated phenotype, Adam inner-loop updates, 30x30 grid). Line numbers refer to
`train_cppn_arc.py` as of 2026-12-05. Related documents: `latest.md`
(description of the setup) and `RESEARCH.md` (method and results).

Notation: `S = grid_size = 30` (the padded square every grid is resized into),
`D = max_demos = 3` (number of demo pairs per episode), `C = out_channels = 10`
(the 10 ARC colours). Colour values are scaled by 1/9 so every cell lies in
[0, 1].

---

## 1. Data sources and how they are split

| source | pool | filter | count |
|---|---|---|---|
| arckit training data | all training tasks | every grid fits in 15x15 (grid-15 experiments) | ~599 usable tasks |
| arckit training data | all training tasks | every grid fits in 30x30 (current) | 1000 usable tasks (:1096-1117) |
| arckit test data | official 120 test tasks | 9 fit in 15x15; all 120 fit in 30x30 | used only for evaluation, never for training |
| held-out training tasks | 16 tasks ("set-13") | fixed random sample of the training pool (seed 13) | generalisation check in `experiments/eval_set13_*.py` |
| during training | training pool | 1 training task + 12 evaluation tasks, resampled every generation | new draw each generation (:1171-1180) |

Notes:

- A task is usable only if all of its (input, output) grids fit inside S x S
  and it has at least 2 training pairs (:1104-1113).
- The 1 + `n_eval` tasks used in one generation are sampled without
  replacement (:1174), and every genome in the population is trained and
  scored on the same tasks, so within-generation comparisons are exact.
  `--fixed-eval` samples the evaluation set once and reuses it every
  generation; the default is to resample.

## 2. Tensors built for one task (`ARCStore.make_episode`, :1119-1157)

| tensor | shape | content | notes |
|---|---|---|---|
| `demo_in` | `[3, 10, 30, 30]` | inputs of up to 3 demo pairs | zero-filled to 3 slots when a task has fewer |
| `demo_out` | `[3, 10, 30, 30]` | outputs of the same demo pairs | padded slots marked with shape `(0,0)` |
| `query_in` | `[10, 30, 30]` | input of the selected query pair | always the full 30x30; sets the output map size |
| `target` | `[10, 30, 30]` | output of the selected query pair | only the top-left h x w block is real data |
| `shape`, `demo_*_shape`, `query_in_shape` | `(h,w)` per grid | true (unpadded) size | used for truncation and for masking during scoring |

Construction (CHALLENGE protocol, 2026-12-22): the demos are **ALL** of the
task's train example pairs (no `max_demos` cap — the `max_demos` field is
accepted for call compatibility and ignored). The query is the task's **real
TEST input** and the target is the task's **real TEST output**. This replaced
the old protocol, which held out one *train* pair as the query with ≤3 demos
(leaky — the query was a training example). Because `D` is now the (variable)
train-pair count rather than a fixed 3, the shapes above are per-episode
variable in the demo dimension.

## 3. Flattening an episode into a token sequence (`episode_to_sequence`, :307-352)

| field | shape | content |
|---|---|---|
| `tokens` | `[L]` long | colour ids 0..9 |
| `row` / `col` | `[L]` long | position of each token inside its own grid |
| `role` | `[L]` long | 0 = demo input, 1 = demo output, 2 = query input |
| `seq_idx` | `[L]` long | index of the token within its own grid |
| `target` | `[900]` long | flattened colours of the query output |
| `query_start` | int | index of the first query token |

`L = (sum of h * w over the demo grids, each truncated to its true size)
+ 900`, because the query grid always contributes the full 30 x 30 = 900
tokens.

Token order: `[demo0_in][demo0_out][demo1_in][demo1_out]...[query_in]`.
Each token is embedded to `attn_dim = 48` by summing colour, row, column and
role embeddings (:355-368).

## 4. From genome to network weights (CPPN encoding, :756-770, :963-1010)

| item | shape | current configuration |
|---|---|---|
| network parameters | flat vector `[N]` | ~69k parameters (gated: 3 parallel branches — deltanet, attention, convolution) |
| fixed coordinate grid | `[N, 5]` | one 5-D coordinate per parameter (layer-aware layout) |
| per-task offset | `[1, 5]` | computed from the query grid: vertical/horizontal centre, colour balance, fraction of coloured cells, spatial extent; scaled by radius 0.25 (:963-1003) |
| shifted coordinate grid | `[N, 5]` | `(coords + 0.25 * offset)` clamped to [0, 1] |
| CPPN forward pass | `[N,5] -> [N]` | tanh output multiplied by a per-parameter Xavier scale (:1005) |
| CPPN genome | — | ~97 nodes / 581 connections (hidden 96; previous: 48, current experiment: 144) |

Because the coordinates shift with the input grid's statistics, the same
genome produces different initial weights for different tasks.

## 5. Processing stages and their inputs/outputs

| stage | inputs | compute budget | outputs |
|---|---|---|---|
| meta-training (per genome) | 1 training episode (section 2) | 6 outer iterations x 12 inner update steps | loss = squared change of weights during the inner updates; gradients go to the CPPN (on CPU), the network itself runs on GPU |
| inner (in-context) updates | token sequence from section 3 | Adam, learning rate 0.01 | updated network weights |
| evaluation / fitness (per genome) | 12 evaluation episodes | 100 Adam steps per episode | mean fraction of correctly predicted cells (within the true h x w region); this is the NEAT fitness |
| final evaluation | official 120 test tasks | 300 Adam steps | mean accuracy at 100 and 300 steps, and number of tasks solved (`experiments/eval_g30_pop16_all120.py`) |
| training output | — | 30 generations, population 16 | best genome saved as `.pkl`, plus a best-so-far `.ckpt`, into `genomes/` |

Two features of this design are easy to miss:

1. The meta-training loss never looks at prediction correctness. It only
   measures how far the weights moved during the inner updates on the single
   training episode (`||W_after - W_init||^2`). Correctness is measured only
   in the evaluation stage, on the 12 resampled tasks, and that accuracy is
   what drives selection.
2. Demo grids are truncated to their true (unpadded) cells before being
   tokenised, but the query grid always keeps its full 30 x 30 padded size, so
   the model always returns an output map of shape `[1, 10, 30, 30]`. Scoring
   takes the argmax over colours and counts correct cells only inside the true
   (h, w) region.

## 6. Main hyperparameters (current configuration)

| parameter | value | parameter | value |
|---|---|---|---|
| `grid_size` | 30 | `pop_size` | 16 |
| `max_demos` | 3 | `generations` | 30 |
| `out_channels` | 10 | `n_eval` | 12 (resampled per generation) |
| `channels` (convolution branch) | 8 | `cppn_iters` / `sgd_steps` | 6 / 12 |
| `attn_dim` / heads / layers | 48 / 4 / 2 | `eval_sgd_steps` | 100 (300 for final evaluation) |
| `cppn_num_hidden` | 96 (144 in the current experiment) | `in_context_optimizer` | adam, `adam_lr 0.01` |
| `cppn_lr` | 2.5e-3 (hidden 96 / 144) | `meta_loss` | delta (mean over all parameters) |
| `substrate_dim` / radius | 5 / 0.25 | `seed` | 0 |
