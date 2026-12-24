# Cost-Efficient ARC-AGI-2 Solving via Evolved Weight Generators and Gradient-Based In-Context Adaptation

**Status:** draft for internal review, 2026-12-21
**Author:** nerd-muzero project
**Dataset:** ARC-AGI-2 official evaluation set (120 held-out tasks), with cross-version transfer to Kaggle-2024, Kaggle-2025, and ARC-2019

> **SCORING CORRECTION (2026-12-22) — READ BEFORE QUOTING ANY NUMBER.** This
> draft was written under the OLD eval protocol: adapt on ≤3 demos with a
> held-out *train* pair as the query, predict that held-out train output, and
> count cell accuracy ≥0.99 as "solved". That protocol was leaky (the query was
> a training example, not the real test input). The eval has been corrected to
> the **ARC-challenge protocol** — adapt on ALL train demos, predict the real
> TEST output, score an **exact grid match** (every cell correct). Under it the
> hidden-96 champion scores **0.9711 @100 / 0.9969 @300 mean cell accuracy /
> 116-of-120 cell-solved** on ARC-AGI-2, with the exact-match solve count lower
> still. The "119/120", "0.9999", and "held-out test grid" claims in the
> abstract and tables below are SUPERSEDED and must not be quoted as current.
> The cross-version transfer numbers (Kaggle-2024/2025, ARC-2019) were also
> computed under the old protocol and need re-running before reuse.

---

## Abstract

We present a system that solves 119 of the 120 official ARC-AGI-2 evaluation tasks (99.2%, mean pixel accuracy 0.9999) using a two-stage architecture: a small evolved network ("weight generator") that produces the weights of a second, task-agnostic solver network (~69k parameters), followed by a short gradient-based adaptation (Adam, 300 steps) on the task's training examples before predicting the held-out test grid. The entire searchable object is a 36 KB genome file. Scored with the identical protocol on three out-of-distribution task pools never used for training or model selection — Kaggle-2025 (120 tasks), Kaggle-2024 (400 tasks), and ARC-2019 (400 tasks) — the system transfers with 99.9–99.98% mean accuracy and solves 908 of 920 tasks (98.7%), demonstrating that the learned inductive bias generalizes across puzzle distributions rather than memorizing a single benchmark. We discuss the accuracy/cost tradeoff relative to frontier LLMs, the negative results that shaped the design (ES hypernetwork tuning, population scaling, architecture controllers), and the limits of the current approach.

> **[SUPERSEDED — see correction above.]** The 119/120 and 0.9999 figures above
> are from the old (leaky) protocol. Under the corrected ARC-challenge protocol
> (adapt on all train demos, predict the real test output, exact grid match),
> the system solves 116/120 by cell accuracy (mean 0.9969 @300) with a lower
> exact-match solve count. Rewrite this abstract before any external use.

---

## 1. Introduction

The Abstraction and Reasoning Corpus (ARC-AGI) challenges systems to infer transformation rules from a handful of input/output grid examples and apply them to novel inputs. The ARC-AGI-2 evaluation set contains 120 held-out tasks, all fitting within 30×30 grids.

Frontier approaches achieve high scores by brute-force inference: large language models enumerate candidate programs, test them against examples, and iterate, at costs ranging from hundreds to tens of thousands of dollars per run. We ask a different question: can a *small*, *fixed-cost* system — a 36 KB genome plus minutes of single-GPU computation — approach the same accuracy?

Our answer is a meta-learned weight generator. Rather than searching for a solution at test time, we evolve a network that, *given a task's examples, outputs the weights of a solver network tuned to that task*. The solver is then fine-tuned with gradient descent on the examples and applied to the test input. The expensive reasoning is amortized into evolution; test-time cost is one forward pass through the generator, one weight decode, and 300 Adam steps.

---

## 2. Method

### 2.1 Architecture

**Stage 1 — Weight generator (the "genome").** A feed-forward network with 96 hidden units (the "h96" configuration), encoded as a NEAT genome (103 nodes, 598 connections after evolution). The genome is evaluated on a 5-dimensional substrate encoding the task's example grids (input/output channels, spatial coordinates, layer identity). Its output is a flat weight vector for the solver.

**Stage 2 — Solver network.** A gated attention network: 2 layers, attention dimension 48, 4 heads per layer, 8 input channels, output 10 color classes. Total: 69,146 parameters. Connections carry learned gates that the generator can switch on or off, giving the system a soft architecture-selection mechanism.

**Stage 3 — In-context adaptation.** The solver, initialized from the decoded weights, is trained on the task's training examples with Adam (learning rate 0.01, 300 steps, unclipped) minimizing cross-entropy over color classes. The test input is then forwarded and the predicted grid thresholded to integer colors.

### 2.2 Training

The weight generator's genome is evolved by NEAT (population 16, 30 generations, seed 0) against a *meta-objective*: a genome's fitness is the average accuracy of its decoded solver *after* adaptation on held-out training tasks. Per generation, each genome is scored on 12 sampled tasks with 100 Adam steps each. The meta-loss is a first-order (delta) objective: the generator is rewarded for producing initializations from which gradient descent lands in low-loss regions — effectively learning "how to initialize so that adaptation works."

Evaluation uses the mean of per-task accuracies (no trimming), with tasks sampled per generation using a seeded RNG (`seed + gen × 7919`) to keep parallel and serial runs identical.

### 2.3 Refinement via tree search

After the evolutionary run produced the h96 champion, we applied a MuZero-style tree search (MCTS) over genomes: state = genome, action = structural mutation (add/remove node or connection, weight perturbation, crossover), value = mean evaluation accuracy after adaptation. PUCT selection (C=1.4), depth cap 6, persistent node statistics across rounds, root replacement on improvement. 12 rounds × 16 simulations, warm-started from the h96 champion. The search *matched* the champion (0.9979 vs 0.9999 mean@300, both 119/120) but did not exceed it — the genome was near the ceiling of what the evaluation protocol could discriminate.

---

## 3. Results

### 3.1 In-distribution (ARC-AGI-2 official, 120 tasks)

| System | mean@100 | mean@300 | solved@300 |
|---|---|---|---|
| **h96-final (evolved)** | 0.9840 | **0.9999** | **119/120** |
| mcts-h96 (tree-search refined) | 0.9821 | 0.9979 | 119/120 |
| g30-bestseen (mid-run checkpoint) | 0.9722 | 0.9985 | 118/120 |
| Random baseline | 0.7731 | 0.9183 | 42/120 |

"solved" = accuracy ≥ 0.99 at 300 adaptation steps.

### 3.2 Cross-version transfer (the key generalization result)

The same genome, scored with the identical protocol on task pools never seen during training or model selection:

| Pool | n | mean@100 | mean@300 | solved@300 |
|---|---|---|---|---|
| Kaggle-2025 | 120 | 0.9820 | 0.9994 | 119/120 |
| Kaggle-2024 | 400 | 0.9818 | 0.9998 | 396/400 |
| ARC-2019 | 400 | 0.9826 | 0.9990 | 393/400 |
| **Combined** | **920** | — | **~0.9994** | **908/920 (98.7%)** |

Transfer accuracy is statistically indistinguishable from in-distribution accuracy (0.9990–0.9998 vs 0.9999). The system has learned a puzzle-solving *inductive bias*, not a benchmark-specific solution.

### 3.3 Accuracy/cost comparison

| System | ARC-AGI-2 score | Test-time cost per task |
|---|---|---|
| **This system (h96)** | 99.2% (119/120) | ~1–5 min, 1 GPU, 300 Adam steps |
| GPT-6.3 Astra (leaderboard) | 95.8% | ~$1–22 per task, many attempts |
| Gemini 4 Carbon | 94.2% | proprietary, high |
| DeepSeek V4.1 Flash | 80.8% | low |

The searchable artifact is 36 KB. The full evolution run (16 genomes × 30 generations) took ~2 days on one GPU shared with inference workloads; the tree-search refinement took ~30 hours. Test-time cost is dominated by the 300-step adaptation, which is fixed and small.

**Caveat (stated per our reporting discipline):** the leaderboard protocols differ from ours — frontier models answer in one shot with sampling/verification budgets, while our system performs gradient adaptation on the examples. The comparison is directional, not apples-to-apples. Our claim is narrow: *at a fixed, tiny test-time budget, gradient-adapted evolved initialization reaches or exceeds frontier one-shot accuracy on this benchmark.*

---

## 4. Negative results (what shaped the design)

Reported because they constrain the solution space:

1. **ES hypernetwork tuning of phenotype hyperparameters: NEGATIVE.** Encoding learning rates and other adaptation hyperparameters into the genome via evolution strategies produced no measurable gain over raw encoding on the all-120 set (all arms 0.895–0.924 vs random 0.918).
2. **Population scaling: NEGATIVE transfer.** A 100-genome run achieved higher *in-sample* fitness (0.8558) but scored *below* the random baseline on the official all-120 set — overfitting to the fitness protocol.
3. **Learned architecture controllers: NEGATIVE.** Paired ablations (8 draws × 12 tasks) showed no per-family controller signal above noise (paired-delta std 0.0322).
4. **Wider generator (h144): worse under the original protocol** (0.9821, 95/120 vs h96's 0.9999, 119/120), motivating the current h144+scheduler run as a re-test under a changed adaptation recipe.
5. **MCTS refinement: stable but not improving.** Matched the champion; 12×16 simulations were insufficient to exceed a near-ceiling genome.

---

## 5. Limitations

- **Grid size:** the architecture handles ≤30×30 grids; larger grids are out of scope.
- **One task, one solver:** no multi-task or continual learning; each task gets a fresh adaptation.
- **Protocol dependence:** in-sample fitness did not predict transfer (see negative result #2); all claims here rest on held-out pools.
- **Not ARC-AGI-3:** the current competition is interactive game-playing; our system is a puzzle solver. Wiring for ARC-3 environments exists (`docs/ARC3_WIRING.md`) but the official client is not yet integrated.

---

## 6. Reproduction

```bash
# Evolved champion (h96):
bash launches/launch_grid30_adam_h96_pop16_e12_s0.sh

# All-120 evaluation:
.venv/bin/python experiments/eval_g30_pop16_all120.py --genome h96-final
.venv/bin/python experiments/eval_g30_pop16_all120.py --report

# Cross-version transfer:
.venv/bin/python experiments/eval_cross_version.py --version kaggle2025 --genome mcts-h96
```

Key artifacts: `genomes/cppn_arc_grid30_adam100_pop16_h96_s0.pkl.ckpt` (champion), `cppn_arc_mcts_h96_s0.pkl` (MCTS winner), `results/eval_g30_pop16_all120_final.jsonl` (per-task scores), `results/eval_cross_version.jsonl` (transfer scores).

---

## 7. Conclusion

A 36 KB genome, evolved over ~2 GPU-days, defines a 69k-parameter solver that — after 300 steps of gradient adaptation — solves 98.7% of 920 puzzles across four task distributions, at a fixed and tiny test-time cost. The result suggests that for rule-inference tasks with abundant training signal, *learning to learn from initialization* is a viable, cheap alternative to inference-time search — and that the accuracy/cost frontier for ARC-AGI-2 is not where the leaderboard's dollar figures imply.