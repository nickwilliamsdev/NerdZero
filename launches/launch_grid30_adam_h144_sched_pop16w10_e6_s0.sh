#!/usr/bin/env bash
# h144 genotype + higher phenotype LR + fewer fine-tune steps + cosine lr
# decay over the adaptation loop (2026-12-21, "just for fun" per user).
#
# Question: can a wider weight-generator (144 hidden vs 96) with a MORE
# aggressive adaptation recipe (peak Adam lr 0.03 vs 0.01, half the inner
# steps, half the eval steps, cosine decay to 5% of peak) match or beat
# the h96 champion (0.9999@300 / 119/120 all-120)?
#
# Prior evidence to keep in mind: the OLD h144-final run (constant lr
# 0.01, 12/100 steps) scored 0.9821 / 95-of-120 — WORSE than h96. This
# run changes the adaptation recipe too, so it is not a pure width A/B.
#
# Changes vs launch_grid30_adam_h96_pop16_e12_s0.sh (controlled there):
#   --cppn-hidden 96  -> 144        (wider genotype)
#   --adam-lr 0.01    -> 0.03       (higher phenotype lr; cosine decay
#                                    keeps the time-average near 0.015)
#   --sgd-steps 12    -> 6          (fewer inner meta steps)
#   --eval-sgd-steps 100 -> 50      (fewer fine-tune steps at fitness eval)
#   --adapt-sched none -> cosine    (NEW: generic lr schedule, added
#                                    2026-12-21; decays to 5% of peak)
#   + --parallel-workers 10 (pop 16, so ~10-way batch)
# Kept identical: gated d48/h4/L2, grid 30, channels 8, n-eval 12,
# cppn-lr 2.5e-3, sgd-lr 0.10 (unused under adam), pop 16, 30 gens,
# seed 0, mean fitness, delta meta-loss.
#
# NOTE: on encoding lr into the genotype (ES hypernetwork) instead of a
# fixed schedule: the ES line's all-120 verdict was NEGATIVE (2026-12-17)
# and the scheduler is the simpler, principled version of "make it
# dynamic" — chosen per the user's "maybe just a generic scheduler".
set -euo pipefail
cd "$(dirname "$0")/.."
exec .venv/bin/python train_cppn_arc.py \
  --phenotype gated --attn-dim 48 --attn-heads 4 --attn-layers 2 \
  --grid-size 30 --channels 8 \
  --pop-size 16 --n-eval 12 --generations 30 \
  --sgd-steps 6 --eval-sgd-steps 50 --sgd-lr 0.10 \
  --in-context-optimizer adam --adam-lr 0.03 \
  --adapt-sched cosine \
  --cppn-hidden 144 \
  --cppn-lr 2.5e-3 \
  --parallel-workers 10 \
  --seed 0 \
  --save-name genomes/cppn_arc_grid30_adam100_pop16_h144_sched_s0.pkl