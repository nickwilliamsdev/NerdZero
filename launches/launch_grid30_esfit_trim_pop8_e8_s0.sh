#!/usr/bin/env bash
# ES-fitness exploration run (2026-12-09): heads-schema pure_attn scored
# under ES-HyperNEAT subdivision — the REAL fitness function for the ES
# strategy (train_cppn_arc --es-encode).
#
# WHY. The ES-HyperNEAT line (experiments/es_hyperneat_lib.py, commit
# 85fbe1d) shipped with a fitness-FREE inner loop: the prototype's outer
# pass C used a toy compressibility objective. This run closes that hook:
# NEAT now selects genomes on the accuracy of the SUBDIVIDED phenotype —
# module regions the CPPN cannot vary are pruned to a verified constant
# (dead branch), live regions keep per-point CPPN weights. Verified in
# experiments/check_es_encode.py: (1) no-prune path == dense encode
# (err 0.0), (2) flat CPPN prunes 100% of leaves with values matching
# dense within prune_tol*scale, (3) meta-gradient flows into the CPPN
# through detail leaves (norm 2.7e2).
#
# STRATEGY CHOICE (most promising of the batch just implemented):
# heads schema (per-(proj,head) channels + encoded residual mixing) is the
# only encoding where ES module-regions are meaningful (channel x tensor =
# a module), and it is the direct fix for the pure_attn expressiveness
# ceiling that capped the 2026-11-14 kqv run. ES pruning sits on top:
# architecture discovery (which modules survive) is now scored by real ARC
# fitness instead of compressibility.
#
# TIGHT INNER LOOP + SMALL POP (this is an exploration screen, NOT the
# all-120 verdict protocol — the champion recipe stays untouched):
#   pop 8   (champion 16; 8 keeps 100 gens affordable, ~1.5-2 h/gen shared)
#   n_eval 8, eval budget 50 steps. Justification (results/
#           diag_adam_budget_grid30.txt): the genome-vs-random selection
#           gap saturates at 50 (+0.1243 vs +0.1251 @100) — ranking
#           signal is preserved at half the eval cost; absolute accuracy
#           is lower (0.878 vs 0.980), which widens the trimmed-mean
#           dynamic range rather than hurting discrimination.
#   cppn_iters 6 x sgd 8 (champion 12; shorter in-context bursts)
#   fitness trimmed (the 4.5%-inversion aggregate from _fitness_analysis;
#           rotates on top of ES selection — small pop NEEDS noise control)
#   100 generations with per-gen best-seen checkpointing.
# CPPN h96 @ 2.5e-3 per the capacity verdict. d48/h4/L2 = L2 heads A/B
# geometry (same as the queued heads run, so the ES axis is isolated).
#
# BAR (in-sample, exploratory): does best-fitness trajectory beat the L2
# heads run's in-sample curve at matched gens?  A saved winner goes to
# eval_g30_pop16_all120.py for the real verdict if it looks alive.
#
# COST/MEMORY: ~100 x ~1.5-2 h ≈ 1-1.5 weeks shared GB10 wall-time
# (CPPN on CPU, ~10-16 GiB RAM). Do NOT run concurrently with another
# train_cppn_arc.py or under < 15 GiB available RAM.
set -euo pipefail
cd "$(dirname "$0")/.."
exec .venv/bin/python train_cppn_arc.py \
  --phenotype pure_attn --attn-dim 48 --attn-heads 4 --attn-layers 2 \
  --attn-residual-mix \
  --es-encode --es-max-depth 4 --es-var-eps 1e-4 --es-prune-tol 2e-3 \
  --fitness trimmed \
  --grid-size 30 --channels 8 \
  --pop-size 8 --n-eval 8 --generations 100 \
  --cppn-iters 6 --sgd-steps 8 --eval-sgd-steps 50 --sgd-lr 0.10 \
  --in-context-optimizer adam --adam-lr 0.01 \
  --cppn-hidden 96 \
  --cppn-lr 2.5e-3 \
  --seed 0 \
  --save-name genomes/cppn_arc_grid30_adam50_esfit_trim_pop8_e8_s0.pkl
