#!/usr/bin/env bash
# Queued launch (2026-12-08): heads-schema attention A/B, chained BEHIND the
# trimmed-fitness A/B (launches/queued_launch_trimfit.sh) and the resident
# cmm run.  Gated on:
#   1. the trimfit run having started AND finished — detected by:
#      a. no train_cppn_arc.py process resident, AND
#      b. results/run_grid30_adam100_pop16_h96_trimfit_s0.log exists and
#         contains its final line ("Saved" or "Best genome"), OR trimfit is
#         currently resident (then we just wait on condition a);
#   2. >= 15 GiB available RAM (h96-scale CPPN needs ~16 GiB).
# If trimfit never launches (canceled), this still fires once the GPU host
# is idle + RAM clears — heads on top of a cmm/gated A/B ladder is still
# the priority sequence.
set -euo pipefail
cd "$(dirname "$0")/.."

TRIMFIT_LOG=results/run_grid30_adam100_pop16_h96_trimfit_s0.log

while :; do
  # wait for ANY train_cppn_arc.py run to finish (cmm, trimfit, or other)
  while pgrep -f "train_cppn_arc\.py" > /dev/null; do sleep 600; done
  # trimfit must have run to completion before heads (unless it was skipped:
  # if its log never appears within this pass and the box is idle, proceed
  # after one extra confirmation cycle)
  if [ -f "$TRIMFIT_LOG" ] && grep -q "Saved winner\|Best genome" "$TRIMFIT_LOG"; then
    break
  fi
  if [ -f "$TRIMFIT_LOG" ]; then
    # log exists but no completion marker => trimfit crashed; don't chain onto
    # a dead predecessor blindly — wait for manual review
    sleep 600
    continue
  fi
  # no trimfit log yet: give the trimfit waiter one more poll cycle (10 min)
  # in case it's between checks, then proceed (idle box + no queue = fire)
  sleep 600
  pgrep -f "queued_launch_trimfit" > /dev/null && continue
  break
done

while :; do
  avail_kb=$(awk '/^Mem:/{print $7}' /proc/meminfo)
  [ "$avail_kb" -ge $((15 * 1024 * 1024)) ] && break
  sleep 300
done

export PYTHONUNBUFFERED=1
exec ./launches/launch_grid30_adam_heads_mix_pop16_e12_s0.sh \
  > results/run_grid30_adam100_pop16_heads_mix_s0.log 2>&1
