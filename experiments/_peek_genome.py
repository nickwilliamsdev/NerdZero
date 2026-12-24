import os, sys, pickle
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT); os.chdir(_ROOT)
g = pickle.load(open("genomes/cppn_arc_grid30_adam100_pop16_e12_s0.pkl", "rb"))
print("genome attrs:", [a for a in dir(g) if not a.startswith("_")][:30])
n0 = list(g.nodes.values())[0]
print("node attrs:", [a for a in dir(n0) if not a.startswith("_")])
print("node repr:", repr(n0)[:300])
print("genome repr:", repr(g)[:300])
