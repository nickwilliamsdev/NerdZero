"""Correct genotype size: connections live on the GENOME, not per-node."""
import os, sys, pickle
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT); os.chdir(_ROOT)

GENOMES = {
    "g30-bestseen": "genomes/cppn_arc_grid30_adam100_pop16_e12_s0.pkl.ckpt",
    "g30-final":    "genomes/cppn_arc_grid30_adam100_pop16_e12_s0.pkl",
    "h96-final":    "genomes/cppn_arc_grid30_adam100_pop16_h96_s0.pkl",
    "mcts-h96":     "cppn_arc_mcts_h96_s0.pkl",
}
for label, path in GENOMES.items():
    g = pickle.load(open(path, "rb"))
    conns = g.connections
    enabled = [c for c in conns.values() if getattr(c, "enabled", True)]
    print(f"{label:14s} nodes={len(g.nodes):3d}  connections={len(conns):3d}  "
          f"enabled={len(enabled):3d}  genome.size={g.size}")
