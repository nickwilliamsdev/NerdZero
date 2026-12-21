import json

# --- path bootstrap: this script lives in experiments/ but imports the
# --- repo-root pipeline and references root-relative data folders.
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)


d = {}
for line in open("results/eval_g30_pop16_all120_final.jsonl"):
    r = json.loads(line)
    d[(r["genome"], r["task"])] = r["acc"]

g15 = {}
for line in open("results/eval_all120_grid30.jsonl"):
    r = json.loads(line)
    if r["genome"] == "grid15-winner":
        g15[r["task"]] = r["acc"]

print("=== old champion (g30-bestseen) @100 failure list, now scored by h96 ===")
old_fail = ["446ef5d2", "136b0064", "6e453dd6", "b10624e5",
            "b99e7126", "da515329", "e8686506", "edb79dae"]
for tid in old_fail:
    old = d[("g30-bestseen", tid)]["100"]
    new = d[("h96-final", tid)]["100"]
    g = g15[tid]["100"]
    flag = "FIXED" if new > old + 0.05 else ("same" if abs(new-old) <= 0.05 else "WORSE")
    print(f"  {tid} g15={float(g):.3f} h48best={float(old):.3f} h96={float(new):.3f}  {flag}")

print("\n=== known overfit task 8e5c0c38 (h48: 0.994@100 -> 0.911@300) ===")
for g in ("g30-bestseen", "h96-final"):
    a = d[(g, "8e5c0c38")]
    print(f"  {g}: @100={float(a['100']):.3f} @300={float(a['300']):.3f}  "
          f"{'OK (stable)' if float(a['300']) >= float(a['100']) - 0.03 else 'STILL OVERFITS'}")

print("\n=== h96 vs h48 champion: tasks where h96 wins/loses by >0.05 @100 ===")
import itertools
ids = set(t for (g, t) in d if g == "h96-final")
wins, losses = [], []
for tid in sorted(ids):
    o = float(d[("g30-bestseen", tid)]["100"])
    n = float(d[("h96-final", tid)]["100"])
    if n - o > 0.05:
        wins.append((tid, o, n))
    elif o - n > 0.05:
        losses.append((tid, o, n))
print(f"  wins ({len(wins)}):", " ".join(f"{t}({o:.2f}->{n:.2f})" for t, o, n in wins[:12]))
print(f"  losses ({len(losses)}):", " ".join(f"{t}({o:.2f}->{n:.2f})" for t, o, n in losses[:12]))
