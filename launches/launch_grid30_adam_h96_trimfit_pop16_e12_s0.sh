#!/usr/bin/env bash
# Fitness-function A/B (2026-12-06): trimmed-mean fitness vs the established
# mean-cell-accuracy fitness.
#
# WHY. experiments/_fitness_analysis.py (offline, on the existing scored
# per-task jsonl, no GPU) shows the selection signal is noisier than the
# fitness numbers suggest: resampling 12 eval tasks from the 120 scored
# tasks, the two best genomes (h96-final vs g30-bestseen) swap their NEAT
# ranking in 12.3% of draws under plain mean. A trimmed mean (drop the
# single best and single worst of the 12 per genome) cuts that to 4.5% —
# the biggest noise reduction of any candidate tested (background-corrected
# accuracy: 12.8%; mean+solved blend: 15.6%; solved-only: 13.1%). The
# pop32-in-sample-up/out-of-sample-down pattern in RESEARCH §7 is the
# real-world signature of this selection noise.
#
# CONTROLLED: identical recipe to the h96 champion run
# (launch_grid30_adam_h96_pop16_e12_s0.sh) EXCEPT --fitness trimmed.
# Same seed 0, pop16, e12, 30 gens, hidden 96, cppn-lr 2.5e-3. Any
# all-120 difference is attributable to the fitness aggregate alone.
#
# Bar: h96 champion 0.9840 @100 / 0.9999 @300 / 119 solved (all-120).
# Secondary read: in-sample best fitness (trimmed and raw-mean logged
# side by side would be nice, but NEAT only stores one fitness — compare
# trajectories to run_grid30_adam100_pop16_h96_s0.log with the same caveat).
#
# COST/MEMORY NOTE: one more 30-gen run at h96 scale (~3-4 days at ~3h/gen
# on the shared GB10). Do NOT launch while the h144 all-120 eval or another
# training run is resident AND RAM is < ~15 GiB free (host was at 4 GiB
# free + active swap on 2026-12-06). If this box is loaded, run on the
# 8-GiB-GPU machine: the phenotype is ~69k params and the CPPN runs on CPU
# (needs ~16 GiB RAM); the per-task sequential loop keeps VRAM well under
# 2 GiB.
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
  --fitness trimmed \
  --seed 0 \
  --save-name genomes/cppn_arc_grid30_adam100_pop16_h96_trimfit_s0.pkl
