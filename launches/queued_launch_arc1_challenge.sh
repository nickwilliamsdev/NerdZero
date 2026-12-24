#!/usr/bin/env bash
# Queue the ARC-AGI-1 challenge-protocol re-evaluation behind the in-flight
# ARC-AGI-2 run (pid-driven: waits until no eval_h96_challenge process holds
# the GPU, then runs the two ARC arms sequentially).  Two arms:
#   1. --version arc          : full 400-task ARC-1 test pool.  NOTE 376/400
#                               ids also appear in the genome's meta-train
#                               pool -> this is an IN-DISTRIBUTION read.
#   2. --version arc --unseen : the 24 ARC-1 tasks whose ids are NOT in the
#                               meta-train pool -> genuinely UNSEEN read.
set -euo pipefail
cd "$(dirname "$0")/.."

# Wait until the ARC-AGI-2 challenge run is gone AND its results file is
# complete (120 rows).  Guarding on the row count (not just "no process")
# avoids launching the ARC arms onto a crashed/truncated predecessor.
echo "[waiter] waiting for the in-flight eval_h96_challenge run to finish..."
while pgrep -f "eval_h96_challenge_all120.py" >/dev/null 2>&1; do
  sleep 60
done
ROWS=$(grep -c . results/eval_h96_challenge_all120.jsonl 2>/dev/null || echo 0)
echo "[waiter] scorer process gone; results rows=$ROWS (expect 120)"
if [ "$ROWS" -lt 120 ]; then
  echo "[waiter] WARNING: ARC-AGI-2 results incomplete ($ROWS<120); the run"
  echo "[waiter] may have crashed.  Proceeding with ARC arms anyway (they are"
  echo "[waiter] independent), but check results/eval_h96_challenge_all120.log."
fi
echo "[waiter] starting ARC-1 arms at $(date -u)"

# Arm 1: full ARC-1 pool (in-distribution for the genome; labelled as such).
.venv/bin/python -u experiments/eval_h96_challenge_all120.py \
  --version arc > results/eval_h96_challenge_arc.log 2>&1
echo "[waiter] ARC-1 full-pool arm done at $(date -u)"

# Arm 2: genuinely-unseen ARC-1 subset (excludes meta-train pool ids).
.venv/bin/python -u experiments/eval_h96_challenge_all120.py \
  --version arc --unseen > results/eval_h96_challenge_arc_unseen.log 2>&1
echo "[waiter] ARC-1 unseen arm done at $(date -u)"
echo "[waiter] ALL ARC-1 arms complete"