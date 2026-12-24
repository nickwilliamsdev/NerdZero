#!/usr/bin/env bash
# Re-evaluate the other ARC-AGI-2 winners (old-protocol scores near h96-final's
# 0.9999@300) under the CHALLENGE protocol: SGD adaptation on ALL train demos,
# query = real test input, score vs real test output.  Sequential (GPU is shared
# with the vLLM server; concurrency would only split the same saturated device).
# Order: closest old-score ties first.  Each arm is resume-safe (distinct JSONL).
set -euo pipefail
cd "$(dirname "$0")/.."

PY=.venv/bin/python
SCRIPT=experiments/eval_h96_challenge_all120.py

# If a grid15-winner smoke/other run is still writing the grid15 JSONL, wait
# for it to exit first so we never have two processes appending to one file.
while pgrep -f "eval_h96_challenge_all120.py --genome grid15-winner" >/dev/null 2>&1; do
  echo "[winner-queue] waiting for an in-flight grid15-winner run to finish..."
  sleep 30
done

# label : old-protocol ARC-AGI-2 score (mean@300 / solved) for reference
#   grid15-winner  0.9992 / 119/120
#   g30-bestseen   0.9985 / 118/120
#   g30-final      0.9982 / 117/120
#   mcts-h96       0.9979 / 119/120
for gk in grid15-winner g30-bestseen g30-final mcts-h96; do
  echo "[winner-queue] === scoring $gk under challenge protocol at $(date -u) ==="
  $PY -u "$SCRIPT" --genome "$gk" > "results/_winner_${gk}.log" 2>&1
  echo "[winner-queue] === $gk done at $(date -u) ==="
  $PY -u "$SCRIPT" --genome "$gk" --report 2>/dev/null | grep -vE "UserWarning|self.encoder" || true
done
echo "[winner-queue] ALL winners complete"