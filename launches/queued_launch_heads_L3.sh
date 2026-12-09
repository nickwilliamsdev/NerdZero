#!/usr/bin/env bash
# Queued launch (2026-12-08): DEEP heads-schema A/B (L3), chained behind the
# L2 heads run (launches/queued_launch_heads.sh).  Fires when:
#   1. no train_cppn_arc.py resident, AND
#   2. the L2 heads log shows completion ("Saved winner"), or the L2 heads
#      winner pkl exists (log-then-pkl both mean finished), AND
#   3. >= 15 GiB available RAM.
# Rationale for depth as a follow-on: L2 isolates the encoding change
# (heads channels + res_mix) vs the gated champion; L3 tests the depth axis
# of the subdivided hypercube (layer codes on axis 1 + ES-style position
# subdivision) with everything else held fixed.
set -euo pipefail
cd "$(dirname "$0")/.."

HEADS_LOG=results/run_grid30_adam100_pop16_heads_mix_s0.log
HEADS_PKL=genomes/cppn_arc_grid30_adam100_pop16_heads_mix_s0.pkl

while :; do
  while pgrep -f "train_cppn_arc\.py" > /dev/null; do sleep 600; done
  if [ -f "$HEADS_PKL" ] || { [ -f "$HEADS_LOG" ] && grep -q "Saved winner" "$HEADS_LOG"; }; then
    break
  fi
  # L2 heads never started/finished: if its waiter is still alive, give it a
  # cycle; if nothing is queued behind us at all, proceed on idle box anyway.
  sleep 600
  pgrep -f "queued_launch_heads\.sh" > /dev/null && continue
  pgrep -f "queued_launch_trimfit" > /dev/null && continue
  break
done

while :; do
  avail_kb=$(awk '/^Mem:/{print $7}' /proc/meminfo)
  [ "$avail_kb" -ge $((15 * 1024 * 1024)) ] && break
  sleep 300
done

export PYTHONUNBUFFERED=1
exec ./launches/launch_grid30_adam_heads_mix_L3_pop16_e12_s0.sh \
  > results/run_grid30_adam100_pop16_heads_mix_L3_s0.log 2>&1
