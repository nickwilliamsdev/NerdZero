#!/usr/bin/env bash
# Deep heads-schema attention A/B (2026-12-08): L3 stack + per-(proj,head) CPPN
# channels + encoded per-sublayer residual mixing.
#
# WHY. pure_attn's kqv 4-output CPPN (2026-11-14) was mechanically sound but
# lost to gated (-0.177 OOS at the corrected 300-step budget); the diagnosis
# was an expressiveness ceiling: heads shared one response surface per
# projection (axis 0 coded projection only) and residuals were fixed at 1.0.
# The heads schema (coord_schema='heads', auto for pure_attn now) gives each
# head its own CPPN response region (3*C+1 channels) and encodes res_attn/
# res_ffn per sublayer (range*sigmoid, mid-range init).  See
# experiments/check_heads_schema.py (16 checks PASS) and
# experiments/probe_heads_inner_sgd.py (inner loops finite, no divergence).
#
# PROTOCOL: identical to the h96 champion (launch_grid30_adam_h96_pop16_e12_s0.sh):
# seed 0, pop16, e12, 30 gens, sgd 12 steps @ lr 0.10 clipped, in-context adam
# @ 0.01, cppn-hidden 96, cppn-lr 2.5e-3, mean fitness.  Attention stack
# d48/h4/L3 mirrors the gated champion's attention branch so the ONLY
# structural difference vs the gated run is the phenotype (attention-only
# vs 3-branch mix) + the new encoding.
#
# Bar: h96 champion 0.9840 @100 / 119 solved (all-120 eval).
# Secondary: does the head-axis + res_mix encoding close the expressiveness
# gap that capped the 2026-11-14 pure_attn run at ~0.42 in-sample?
#
# COST/MEMORY: one 30-gen run at h96 scale (~3-4 days at ~3h/gen shared GB10;
# CPPN on CPU, ~16 GiB RAM needed). Do NOT run concurrently with another
# train_cppn_arc.py or under < 15 GiB available RAM.
set -euo pipefail
cd "$(dirname "$0")/.."
exec .venv/bin/python train_cppn_arc.py \
  --phenotype pure_attn --attn-dim 48 --attn-heads 4 --attn-layers 3 \
  --attn-residual-mix \
  --grid-size 30 --channels 8 \
  --pop-size 16 --n-eval 12 --generations 30 \
  --sgd-steps 12 --eval-sgd-steps 100 --sgd-lr 0.10 \
  --in-context-optimizer adam --adam-lr 0.01 \
  --cppn-hidden 96 \
  --cppn-lr 2.5e-3 \
  --seed 0 \
  --save-name genomes/cppn_arc_grid30_adam100_pop16_heads_mix_L3_s0.pkl
