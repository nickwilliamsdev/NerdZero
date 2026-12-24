#!/usr/bin/env bash
# Score the REMAINING ARC-AGI-2 winners with the PARALLEL shard runner.
#
# Remaining after grid15-winner: g30-bestseen, g30-final, mcts-h96.
# (grid15-winner is already running single-process; h96-final is the headline
#  run already in flight -- neither is touched here.)
#
# Each winner gets its OWN JSONL at the SAME path the single-process scorer
# would use (results/eval_<filetag>_challenge_all120.jsonl), so:
#   - the two runners are interchangeable / resume-safe against each other,
#   - no two processes ever append to the same file (sequential per winner).
#
# GPU NOTE: the parallel runner only helps when the GPU has headroom.  With
# vLLM + other evals saturated, extra workers just split the same device.
# Check `nvidia-smi` util first; if it is >~60%, prefer --workers 2 or wait.
#
# Usage:
#   bash launches/run_winners_parallel.sh            # 4 workers per winner
#   WORKERS=2 bash launches/run_winners_parallel.sh  # lighter contention
#   SAVE_PREDS=1 bash launches/run_winners_parallel.sh   # also save grids
set -euo pipefail
cd "$(dirname "$0")/.."

PY=.venv/bin/python
RUNNER=experiments/eval_parallel_shards.py

WORKERS="${WORKERS:-4}"
VERSION="${VERSION:-arcagi2}"
SAVE_PREDS="${SAVE_PREDS:-0}"

# Winners still to score (grid15-winner excluded: already running elsewhere).
WINNERS=(g30-bestseen g30-final mcts-h96)

EXTRA=()
if [[ "$SAVE_PREDS" == "1" ]]; then
  EXTRA=(--save-predictions "results/${VERSION}_preds")
fi

# Refuse to start if another challenge-protocol scorer is mid-write on the
# same JSONL we are about to use (guards against two appenders on one file).
for gk in "${WINNERS[@]}"; do
  filetag="${gk//-/}"
  out="results/eval_${filetag}_challenge_all120.jsonl"
  if pgrep -f "eval_h96_challenge_all120.py --genome ${gk}" >/dev/null 2>&1; then
    echo "[winners-parallel] WARNING: a single-process run for ${gk} is in flight;"
    echo "                   waiting for it to finish before parallel scoring..."
    while pgrep -f "eval_h96_challenge_all120.py --genome ${gk}" >/dev/null 2>&1; do
      sleep 30
    done
  fi
  echo "[winners-parallel] === ${gk}: ${WORKERS} workers -> ${out} at $(date -u) ==="
  "$PY" -u "$RUNNER" \
      --genome "$gk" \
      --workers "$WORKERS" \
      --version "$VERSION" \
      --out "$out" \
      "${EXTRA[@]}" \
      > "results/_winners_parallel_${gk}.log" 2>&1
  echo "[winners-parallel] === ${gk} done at $(date -u) ==="
  # Print the merged report for this winner.
  "$PY" -u experiments/eval_h96_challenge_all120.py \
        --genome "$gk" --version "$VERSION" --report 2>/dev/null \
    | grep -vE "UserWarning|self.encoder" || true
done

echo "[winners-parallel] ALL remaining winners complete"