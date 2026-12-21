#!/usr/bin/env bash
# Grid-30 Adam meta-selection run, CPPN HIDDEN 48 -> 96 (2026-11-27).
#
# Question: does the weight-generator have enough capacity? The current
# champion (pop16 hidden=48) hits 0.9968 in-sample at gen 22 and
# 0.9722@100 on all-120 — plateau-ish. A 2x CPPN (96 hidden) is the
# controlled capacity A/B: identical recipe EXCEPT --cppn-hidden 96 and a
# halved meta-LR (5e-3 -> 2.5e-3), because the delta meta-loss sums over
# the same phenotype but now routes through ~2x CPPN params, so the
# per-param gradient is smaller / fan-in larger. NEAT's mutation operators
# grow the genome toward the hidden size; no other code change needed
# (genome size is parameterized through the neat config).
#
# Everything else matches launch_grid30_adam_pop16_e12_s0.sh so the
# comparison against the current champion is controlled:
#   pop16 / e12 / 30 gens / grid 30 / Adam in-context lr 0.01 / eval @100
#   seed 0 / per-gen checkpoint
#
# Cost: encode + meta-backprop through ~2x CPPN params. Estimated ~1.5-2x
# the pop16 hidden-48 per-gen time (~7-15 h/gen on the contended GB10,
# sharing with the in-flight pop32 run). VRAM-neutral (sequential per-
# genome loop). Verdict when done: all-120 @100/@300 vs the champion bar
# (0.9722 @100 / 0.9985 @300 / 118 solved).
set -euo pipefail
cd "$(dirname "$0")/.."
exec .venv/bin/python train_cppn_arc.py \
  --phenotype gated --attn-dim 48 --attn-heads 4 --attn-layers 2 \
  --grid-size 30 --channels 8 \
  --pop-size 16 --n-eval 12 --generations 30 \
  --sgd-steps 12 --eval-sgd-steps 100 --sgd-lr 0.10 \
  --in-context-optimizer adam --adam-lr 0.01 \
  --cppn-hidden 96 \
  --cppn-lr 2.5e-3 \
  --seed 0 \
  --save-name genomes/cppn_arc_grid30_adam100_pop16_h96_s0.pkl
