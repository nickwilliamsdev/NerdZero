#!/usr/bin/env bash
# Grid-30 Adam meta-selection run, CPPN HIDDEN 96 -> 144 (2026-12-02).
#
# Capacity A/B, step 2. The hidden-96 run CONFIRMED the weight-generator
# is capacity-limited: it beat the hidden-48 champion by +0.012 @100 and
# +0.0014 @300 (all-120) and became the new champion (0.9840 @100 /
# 0.9999 @300 / 119 solved). The gain for 48->96 suggests the capacity
# curve has not saturated, so we go wider: 96 -> 144 (1.5x, ~3x the
# original hidden-48).
#
# CONTROLLED: identical recipe to launch_grid30_adam_h96_pop16_e12_s0.sh
# EXCEPT --cppn-hidden 144. The meta-LR is held at the h96 champion's
# 2.5e-3 (NOT re-tuned) so the comparison isolates the capacity axis —
# if 2.5e-3 turns out too hot/cold for the bigger genome, that shows up
# in the trajectory and we re-tune, but the headline number stays
# apples-to-apples vs the h96 champion.
#
#   pop16 / e12 / 30 gens / grid 30 / Adam in-context lr 0.01 / eval @100
#   seed 0 / per-gen checkpoint
#
# Genome size: ~97 nodes at h96 -> ~140+ nodes at h144 (NEAT grows toward
# the target). Encode + meta-backprop cost scales with hidden; expect
# ~1.3-1.5x the h96 per-gen time. VRAM-neutral (sequential per-genome
# loop). Verdict when done: all-120 @100/@300 vs the h96 champion bar
# (0.9840 @100 / 0.9999 @300 / 119 solved). If h144 does NOT beat it,
# capacity has saturated near hidden 96 and we pivot to the 3-task
# algorithmic failure list (da515329, 981571dc, db0c5428).
set -euo pipefail
cd "$(dirname "$0")/.."
exec .venv/bin/python train_cppn_arc.py \
  --phenotype gated --attn-dim 48 --attn-heads 4 --attn-layers 2 \
  --grid-size 30 --channels 8 \
  --pop-size 16 --n-eval 12 --generations 30 \
  --sgd-steps 12 --eval-sgd-steps 100 --sgd-lr 0.10 \
  --in-context-optimizer adam --adam-lr 0.01 \
  --cppn-hidden 144 \
  --cppn-lr 2.5e-3 \
  --seed 0 \
  --save-name genomes/cppn_arc_grid30_adam100_pop16_h144_s0.pkl
