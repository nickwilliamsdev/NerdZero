#!/usr/bin/env bash
# ES-fitness scaled run (2026-12-15): the same esfit strategy as
# launch_grid30_esfit_trim_pop8_e8_s0.sh — which the 2026-12-15 paired
# ablation validated (experiments/mc_paired_ablation.py, results/
# mc_paired_ablation.log): the dead-branch prune prior (res_attn/res_ffn/
# residual sub-roles) plus ES-encoded fitness on the heads schema, with
# v_head2 confirmed as the one family that genuinely resolves under ES
# (t=+3.57, 8/8 draws). This run pursues that strategy with a larger
# population and the full generation budget.
#
# DEVIATIONS from the pre-registered pop-8 screen (stated explicitly):
#   pop 8 -> 100  large population for a strong selection signal
#                (noise floor ~0.026-0.032 std; more genomes = better
#                tail estimate of the true best).  Evaluated in batches
#                of --parallel-workers 10 (10 concurrent genomes; the
#                rest run as sequential batches of 10).
#   gens 100 -> 25  shorter outer loop: pop 100 makes each generation
#                ~12x the work of the pop-8 screen, so 25 gens keeps
#                the run in the ~week range instead of multi-week.
#                Per-gen best-seen checkpoints make early stopping safe;
#                extend with --generations if the curve is still climbing.
# Everything else is UNCHANGED vs the validated screen: heads schema
# (d48/h4/L2 + residual mix), --es-encode prune-tol 2e-3, fitness
# trimmed, n_eval 8 x 50 Adam steps @ 1e-2 (budget-saturation verdict
# from diag_adam_budget_grid30.txt), cppn_iters 6 x sgd 8, CPPN h96 @
# 2.5e-3, seed 0.
#
# COST: pop 100 x 25 gens.  Per-genome serial cost ~1.5-2 h; with 10
# concurrent workers the eval wall-time per batch is GPU-shared, so
# per-gen is dominated by how many batches of 10 the GPU can keep in
# flight.  Each of the 10 workers holds its own CUDA context + phenotype
# + eval episodes (~0.5-1 GiB GPU, several GiB RAM each).  Do NOT run
# concurrently with another train_cppn_arc.py or under ~40 GiB available
# RAM (10 workers x ~3-4 GiB + parent).
set -euo pipefail
cd "$(dirname "$0")/.."
exec .venv/bin/python train_cppn_arc.py \
  --phenotype pure_attn --attn-dim 48 --attn-heads 4 --attn-layers 2 \
  --attn-residual-mix \
  --es-encode --es-max-depth 4 --es-var-eps 1e-4 --es-prune-tol 2e-3 \
  --fitness trimmed \
  --grid-size 30 --channels 8 \
  --pop-size 100 --parallel-workers 10 --n-eval 8 --generations 25 \
  --cppn-iters 6 --sgd-steps 8 --eval-sgd-steps 50 --sgd-lr 0.10 \
  --in-context-optimizer adam --adam-lr 0.01 \
  --cppn-hidden 96 \
  --cppn-lr 2.5e-3 \
  --seed 0 \
  --save-name genomes/cppn_arc_grid30_adam50_esfit_trim_pop100w10_g25_s0.pkl