#!/usr/bin/env bash
# Grid-30 Adam meta-selection run, POPULATION 32 (2026-11-26).
#
# Identical recipe to launch_grid30_adam_pop16_e12_s0.sh EXCEPT pop-size 16 ->
# 32. Same seed 0, so the two runs are a controlled same-seed A/B on
# population size: compare the best-seen fitness trajectories gen-by-gen
# (both checkpoint per generation) and, at the end, the winners on the all-120
# official set (eval_all120_grid30.py).
#
# Why: the one clean same-recipe pop A/B in the logs (sweep_lr10_e12_s0 pop=8
# vs sweep_lr10_e12_pop16_s0 pop=16) showed pop 8->16 gained +0.031 in-sample
# (0.7214 -> 0.7522) and the pop16 genome became the champion. Population costs
# wall-time, NOT VRAM (evaluate_genome is a sequential per-genome loop, one
# ~0.3 MB phenotype at a time), so pop 32 is memory-safe on the unified GB10.
#
# Cost: 2x the per-gen eval work of the pop16 run (32 genomes vs 16). On the
# contended GB10, running alongside the pop16 run makes BOTH ~2x slower;
# budget accordingly (~4-8 h/gen here vs ~3.5 h for pop16 alone).
# Per-gen checkpoint -> cppn_arc_grid30_adam100_pop32_e12_s0.pkl.ckpt
set -euo pipefail
cd "$(dirname "$0")/.."
exec .venv/bin/python train_cppn_arc.py \
  --phenotype gated --attn-dim 48 --attn-heads 4 --attn-layers 2 \
  --grid-size 30 --channels 8 \
  --pop-size 32 --n-eval 12 --generations 30 \
  --sgd-steps 12 --eval-sgd-steps 100 --sgd-lr 0.10 \
  --in-context-optimizer adam --adam-lr 0.01 \
  --cppn-hidden 48 \
  --seed 0 \
  --save-name genomes/cppn_arc_grid30_adam100_pop32_e12_s0.pkl
