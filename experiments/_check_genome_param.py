"""Verify the --genome parameterization of eval_h96_challenge_all120.py:
  - default (h96-final) still resolves to the EXACT historical path/label
    (so the in-flight/queued ARC run, which uses --version arc, is unaffected);
  - each other winner resolves to a distinct output file + label;
  - every WINNER_GENOMES path exists on disk.
CPU-only, no GPU, no task loading."""
import importlib.util
import os
import sys

sys.path.insert(0, os.path.abspath("experiments"))
sys.path.insert(0, os.getcwd())

spec = importlib.util.spec_from_file_location(
    "ev", "experiments/eval_h96_challenge_all120.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

print("=== winner genome specs (path exists?) ===")
for k, (path, hidden) in sorted(ev.WINNER_GENOMES.items()):
    print(f"  {k:<16} h={hidden:<4} exists={os.path.exists(path)}  {path}")

print("\n=== output path/label resolution ===")
cases = [
    ("arcagi2", False, "h96-final"),   # the headline run (must be unchanged)
    ("arc", False, "h96-final"),       # the queued ARC run (must be unchanged)
    ("arcagi2", False, "grid15-winner"),
    ("arcagi2", False, "g30-bestseen"),
    ("arcagi2", False, "g30-final"),
    ("arcagi2", False, "mcts-h96"),
]
files_seen = set()
for version, unseen, gk in cases:
    path, label = ev._paths(version, unseen, gk)
    dup = "  <-- DUP FILE!" if path in files_seen and (version, unseen, gk) != ("arcagi2", False, "h96-final") else ""
    if gk != "h96-final":
        files_seen.add(path)
    print(f"  version={version:<8} unseen={str(unseen):<5} genome={gk:<16} "
          f"-> {path}  label={label}{dup}")

# The critical regression guard: h96-final/arcagi2 must be the historical file.
p, l = ev._paths("arcagi2", False, "h96-final")
assert p == "results/eval_h96_challenge_all120.jsonl", p
assert l == "h96-final-challenge", l
p2, l2 = ev._paths("arc", False, "h96-final")
assert p2 == "results/eval_h96_challenge_arc.jsonl", p2
assert l2 == "h96-final-challenge-arc", l2
print("\nREGRESSION GUARD OK: h96-final default + arc paths/labels unchanged.")
print("All winner output files distinct:", len(files_seen) == 4)