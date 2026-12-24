"""Verify the --version / --unseen code paths in eval_h96_challenge_all120.py
resolve the right task pools and output files.  CPU-only, no GPU needed."""
import importlib.util
import os
import sys

sys.path.insert(0, os.path.abspath("experiments"))
sys.path.insert(0, os.getcwd())

spec = importlib.util.spec_from_file_location(
    "ev", "experiments/eval_h96_challenge_all120.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

import arckit

a2 = ev.load_pool("arcagi2")
arc_all = ev.load_pool("arc")
arc_unseen = ev.load_pool("arc", exclude_train_pool=True)

print("arcagi2 pool:", len(a2), "| file:", ev._paths("arcagi2"))
print("arc full pool:", len(arc_all), "| file:", ev._paths("arc"))
print("arc UNSEEN pool (excl. meta-train ids):", len(arc_unseen),
      "| file:", ev._paths("arc", True))

tr, _ = arckit.load_data()
banned = {str(t.id) for t in tr.tasks}
ids_unseen = {str(t.id) for t in arc_unseen}
print("overlap unseen-pool x meta-train ban list (must be 0):",
      len(ids_unseen & banned))
ids_all = {str(t.id) for t in arc_all}
print("arc-full pool x meta-train ids (the in-distribution share):",
      len(ids_all & banned), "of", len(ids_all))