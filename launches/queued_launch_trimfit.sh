#!/usr/bin/env bash
# Queued launch (2026-12-08): trimmed-fitness A/B, gated behind TWO conditions
# that the launch script itself documents:
#   1. no other train_cppn_arc.py training run resident (cmm pop8 run is
#      currently on the GPU, ~7.4 h/gen);
#   2. >= 15 GiB available RAM (host is at 6 GiB free + 7 GiB swap now; the
#      h96 CPPN needs ~16 GiB and launching under swap would thrash the
#      in-flight run).
# Polls every 10 min for a run, every 5 min for RAM, then execs the launcher
# (exec chain keeps the top pid = python, safe to kill later).
set -euo pipefail
cd "$(dirname "$0")/.."

while pgrep -f "train_cppn_arc\.py" > /dev/null; do sleep 600; done

while :; do
  avail_kb=$(awk '/^Mem:/{print $7}' /proc/meminfo)
  [ "$avail_kb" -ge $((15 * 1024 * 1024)) ] && break
  sleep 300
done

export PYTHONUNBUFFERED=1
exec ./launches/launch_grid30_adam_h96_trimfit_pop16_e12_s0.sh \
  > results/run_grid30_adam100_pop16_h96_trimfit_s0.log 2>&1
