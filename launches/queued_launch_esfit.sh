#!/usr/bin/env bash
# Queued launch (2026-12-09): ES-fitness exploration run (pop8/e8/100 gens),
# chained behind the existing ladder: cmm (resident) -> trimfit -> heads L2
# -> heads L3.  Fires when:
#   1. no train_cppn_arc.py resident, AND
#   2. no other queued waiter is alive (trimfit / heads / heads_L3), AND
#   3. >= 15 GiB available RAM.
# Same discipline as queued_launch_heads_L3.sh.  To pull this run FORWARD,
# kill the predecessor waiter(s) (they are plain bash polls, safe to kill)
# or the resident training run.
set -euo pipefail
cd "$(dirname "$0")/.."

while :; do
  while pgrep -f "train_cppn_arc\.py" > /dev/null; do sleep 600; done
  # give predecessor waiters a chance to claim the idle box first
  sleep 600
  pgrep -f "queued_launch_trimfit\.sh" > /dev/null && continue
  pgrep -f "queued_launch_heads\.sh" > /dev/null && continue
  pgrep -f "queued_launch_heads_L3\.sh" > /dev/null && continue
  break
done

while :; do
  avail_kb=$(awk '/^Mem:/{print $7}' /proc/meminfo)
  [ "$avail_kb" -ge $((15 * 1024 * 1024)) ] && break
  sleep 300
done

export PYTHONUNBUFFERED=1
exec ./launches/launch_grid30_esfit_trim_pop8_e8_s0.sh \
  > results/run_grid30_adam50_esfit_trim_pop8_e8_s0.log 2>&1
