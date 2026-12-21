"""Offline analysis: is mean cell accuracy a good fitness function?

Uses ONLY the existing per-task score jsonl files (no GPU, no re-eval).
Questions:
  1. How gameable is mean cell accuracy by predicting background (colour 0)?
     -> per-task background fraction from the raw data.
  2. Near the fitness ceiling (0.99+), do candidate fitness functions rank
     the known genomes more discriminatively than plain mean accuracy?
     Candidates:
       mean        : current (mean over tasks of cell accuracy)
       norm        : per-task (acc - bg) / (1 - bg), background-corrected
       solved      : fraction of tasks with acc > 0.99
       mean_solved : 0.5*mean + 0.5*solved
       trimmed     : mean of middle 10 of 12 tasks (outlier-robust)
  3. Cross-generation noise: std of genome ranking under each function when
     resampling 12 tasks from the 120 scored tasks (bootstrap).
"""
import collections
import json
import random

import numpy as np
import sys
sys.path.insert(0, ".")
import arckit


def bg_fraction_all():
    """Per-task background fraction: max over (input,output) pairs of the
    fraction of cells equal to 0 in the OUTPUT grid (worst-case target)."""
    train, test = arckit.load_data()
    out = {}
    for pool in (train, test):
        for t in pool.tasks:
            tid = str(getattr(t, "id", "?"))
            fr = []
            for pair in list(getattr(t, "train", [])) + list(getattr(t, "test", [])):
                y = np.asarray(pair[1])
                fr.append((y == 0).mean())
            out[tid] = float(max(fr)) if fr else 0.0
    return out


BG = bg_fraction_all()


def load_scores(path):
    """jsonl -> {label: {task_id: {'100': acc, '300': acc}}}, keyed by label/genome."""
    per = collections.defaultdict(dict)
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        label = r.get("label", r.get("genome", "?"))
        tid = str(r.get("task", r.get("id")))
        reads = r.get("acc", {})
        per[label][tid] = {str(k): float(v) for k, v in reads.items()
                           if str(k).isdigit()}
    return per


def fitness(scores_1d, kind):
    """scores_1d: list of (accuracy, task_id) pairs."""
    accs = np.asarray([x for x, _ in scores_1d], dtype=np.float64)
    if kind == "mean":
        return accs.mean()
    if kind == "norm":
        return np.mean([(x - BG.get(t, 0.0)) / max(1e-9, 1.0 - BG.get(t, 0.0))
                        for x, t in scores_1d])
    if kind == "solved":
        return (accs > 0.99).mean()
    if kind == "mean_solved":
        return 0.5 * accs.mean() + 0.5 * (accs > 0.99).mean()
    if kind == "trimmed":
        s = np.sort(accs)
        return s[1:-1].mean()
    raise ValueError(kind)


def main():
    # --- background-gaming exposure -------------------------------------
    tr = [v for k, v in BG.items()]
    hi = sum(1 for v in tr if v > 0.9)
    print(f"tasks with >90% background target cells: {hi}/{len(tr)} "
          f"({100*hi/len(tr):.0f}%) -> all-background scores >0.90 there")
    print(f"mean worst-case background fraction: {np.mean(tr):.3f}")

    # --- candidate ranking on the real per-task data --------------------
    data120 = load_scores("results/eval_g30_pop16_all120_final.jsonl")
    base = load_scores("results/eval_all120_grid30.jsonl")
    labels = {**{k: v for k, v in data120.items()},
              **{k: v for k, v in base.items()}}
    # keep only labels with 120 tasks scored at 100
    use = {k: v for k, v in labels.items()
           if len(v) >= 100 and all("100" in d for d in v.values())}
    print("genomes with full per-task @100 scores:", sorted(use))

    kinds = ["mean", "norm", "solved", "mean_solved", "trimmed"]
    print("\nfitness of each genome on all 120 tasks @100 (all 120):")
    print(f"{'genome':22s}" + "".join(f"{k:>13s}" for k in kinds))
    table = {}
    for lab, v in sorted(use.items()):
        pairs = [(acc["100"], t) for t, acc in sorted(v.items())]
        table[lab] = {k: fitness(pairs, k) for k in kinds}
        print(f"{lab:22s}" + "".join(f"{table[lab][k]:13.4f}" for k in kinds))

    # --- discriminative power + bootstrap ranking noise -----------------
    # simulate a 12-task generation draw; how stable is the ORDER of the
    # two closest @100 genomes under each candidate?
    labs = sorted(use)
    if len(labs) >= 2:
        m100 = {lab: np.mean([a["100"] for a in use[lab].values()]) for lab in labs}
        srt = sorted(labs, key=lambda l: -m100[l])
        close = (srt[0], srt[1])
        ids = sorted(set(use[srt[0]]) & set(use[srt[1]]))
        rng = random.Random(0)
        swaps = {k: 0 for k in kinds}
        N = 2000
        for _ in range(N):
            draw = rng.sample(ids, 12)
            for k in kinds:
                f0 = fitness([(use[close[0]][t]["100"], t) for t in draw], k)
                f1 = fitness([(use[close[1]][t]["100"], t) for t in draw], k)
                if (f1 > f0) != (m100[close[1]] > m100[close[0]]):
                    swaps[k] += 1
        print(f"\nranking inversions on 12-task draws between {close[0]} vs "
              f"{close[1]} (of {N}):")
        for k in kinds:
            print(f"  {k:12s} {swaps[k]:5d}  ({100*swaps[k]/N:.1f}%)")


if __name__ == "__main__":
    main()
