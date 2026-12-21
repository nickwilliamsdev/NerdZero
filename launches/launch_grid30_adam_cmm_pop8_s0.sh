#!/usr/bin/env bash
# CMM exploratory run (2026-12-07): the ported Continuous Memory Machine
# phenotype (--phenotype cmm) at SMALL population.
#
# Question: can the recurrent CMM core (dgx-trader cmm_fast.py port, see
# ArcCMMPhenotype) learn the ARC few-shot task at all under the established
# CPPN weight-delta pipeline? The trading line scored CMM a trained-null on
# next-day IC, so this is exploratory: cheap pop-8 signal before any
# champion-scale 30-gen commitment.
#
# Recipe = the h96 champion launch, with three deliberate changes:
#   --phenotype cmm          (the new line; cmm_dim/mem/ltm/heads at defaults
#                             32/8/4/4 -> ~15.2k phenotype params vs 69k gated)
#   --pop-size 8             (small population, the ask)
#   --generations 12         (exploratory budget, not the full 30)
# Everything else matches launch_grid30_adam_h96_pop16_e12_s0.sh:
#   grid 30 / Adam in-context lr 0.01 / eval @100 / e12 / n-eval 12 / seed 0
#   / CPPN hidden 96 / cppn_lr 2.5e-3 / per-gen checkpoint.
#
# Cost note: CMM is recurrent -- forward/backward unroll over the full
# sequence (query alone is 900 cells). Per-step ops are tiny but BPTT depth
# is large; pop8 keeps total wall-time bounded. Smoke-verified clean
# (--smoke --phenotype cmm) on 2026-12-07.
set -euo pipefail
cd "$(dirname "$0")/.."
exec .venv/bin/python train_cppn_arc.py \
  --phenotype cmm \
  --grid-size 30 --channels 8 \
  --attn-dim 48 \
  --pop-size 8 --n-eval 12 --generations 12 \
  --sgd-steps 12 --eval-sgd-steps 100 --sgd-lr 0.10 \
  --in-context-optimizer adam --adam-lr 0.01 \
  --cppn-hidden 96 \
  --cppn-lr 2.5e-3 \
  --seed 0 \
  --save-name genomes/cppn_arc_grid30_adam100_cmm_pop8_s0.pkl
