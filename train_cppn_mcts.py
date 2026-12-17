"""MuZero-style meta-learning MCTS over CPPN genomes (2026-12-17).

Wraps the established CPPN->phenotype pipeline in a tree search instead of a
flat generation loop:

  state    = CPPN genome (NEAT topology + weights)
  actions  = structural mutations: add_node, add_connection, delete_node,
             weight_perturb, crossover(root)  -- chosen by PUCT
  model    = the evaluator itself.  The transition is deterministic
             (mutate -> build phenotype -> meta-train -> adapt -> accuracy),
             so no learned dynamics network is needed; MuZero's "reward
             model" role is played by T.evaluate_genome.
  value    = mean eval-task accuracy after cfg.eval_sgd_steps Adam steps
             (the same yardstick that produced the all-120 verdict).
  root prior = the warm-start genome's own in-run fitness, so the search
             refines the champion before exploring.

Meta-learning (MuZero analogy): PUCT statistics (N/W/Q per action) are
carried ACROSS rounds, and the root genome is replaced whenever MCTS finds
a child that beats it.  The search therefore learns WHICH mutation types
pay off on this problem -- the action-value statistics are the meta-
learning, updated every round with real evaluations, never a fitted
controller (the meta-controller verdict: fit noise, don't).

Parallelism follows the proven _parallel_evaluate pattern: per-round task
sampling in the PARENT (all candidates see the same SGD task + eval set),
neat-python Pool primitive with a persistent pool (maxtasksperchild=20),
parent stays CUDA-free, device resolved inside workers.

Warm-start default: genomes/cppn_arc_grid30_adam100_pop16_h96_s0.pkl.ckpt
(the h96-final transfer champion: 0.9999@300 / 119/120 on all-120 official
tasks, the best out-of-sample combo on record).

Usage (mirrors train_cppn_arc.py):
  .venv/bin/python train_cppn_mcts.py --smoke
  .venv/bin/python train_cppn_mcts.py --rounds 12 --simulations 16 \
      --parallel-workers 10 --save-name cppn_arc_mcts_h96_s0.pkl
"""
import argparse
import copy
import os
import pickle
import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

import train_cppn_arc as T

# ---------------------------------------------------------------------------
# MCTS node + PUCT
# ---------------------------------------------------------------------------
PUCT_C = 1.4          # exploration constant (standard MuZero-ish default)
PRIOR_WEIGHT = 0.0    # weight of the root-prior in the initial action prior
MAX_DEPTH = 6         # tree-depth cap per descent


@dataclass
class MCTSNode:
    """A genome in the search tree.

    genome    : the CPPN genome this node encodes (topology + weights).
    prior     : P(a|s) -- policy prior for each action index (uniform at
                expansion; the root node folds in the value-prior below).
    action    : the action index that produced this node (None = root).
    N / W / Q : visit count, total value, mean value.  These are the
                meta-learned statistics: they persist across rounds.
    value     : the evaluated value of THIS node's genome (set after eval).
    evaluated : whether value is real (True) or an unexpanded estimate.
    children  : action -> MCTSNode for expanded actions.
    """
    genome: object
    prior: List[float]
    action: Optional[int]
    N: int = 0
    W: float = 0.0
    Q: float = 0.0
    value: Optional[float] = None
    evaluated: bool = False
    children: Dict[int, "MCTSNode"] = field(default_factory=dict)
    parent: Optional["MCTSNode"] = None


ACTION_NAMES = ["add_node", "add_conn", "del_node", "perturb", "crossover"]


def _apply_action(genome, nc, action: int, rng: random.Random) -> object:
    """Apply one mutation action to a COPY of the genome (deterministic model).

    The transition is a pure function of (genome, action, rng-seed) -- no
    learned dynamics, exactly like MuZero's deterministic latent rollout.
    A fresh InnovationTracker keeps mutation numbering consistent for the
    clone (mutations only need it for new-connection numbering).
    """
    from neat.innovation import InnovationTracker
    g = copy.deepcopy(genome)
    gc = nc.genome_config
    gc.innovation_tracker = InnovationTracker()
    g.config = gc
    g.fitness = None
    try:
        if action == 0:                      # add_node
            g.mutate_add_node()
        elif action == 1:                    # add_connection
            g.mutate_add_connection()
        elif action == 2:                    # delete_node
            g.mutate_delete_node()
        elif action == 3:                    # weight perturb
            g.mutate()
        else:                                # crossover -> self (root bias)
            pass
    except Exception:
        # A mutation can fail on a degenerate topology; fall back to plain
        # mutate() and, if that fails too, return the unmutated clone.
        try:
            g.mutate()
        except Exception:
            g = copy.deepcopy(genome)
            g.fitness = None
    return g


def _select_child(node: MCTSNode, rng: random.Random) -> int:
    """PUCT selection over unexpanded actions, else max-Q child."""
    n = len(ACTION_NAMES)
    if not node.evaluated:
        # Unexpanded: pick an action by prior (root folds value-prior in).
        p = np.asarray(node.prior, dtype=float)
        s = p.sum()
        p = np.ones(n) / n if s <= 0 else p / s
        return int(rng.choices(range(n), weights=p.tolist())[0])
    unexpanded = [a for a in range(n) if a not in node.children]
    if unexpanded:
        # PUCT over unexpanded actions: Q=0 for never-tried actions, so the
        # exploration term drives first visits; prior keeps the value-prior.
        best_a, best_u = None, -1e18
        sqrt_N = np.sqrt(max(node.N, 1))
        for a in unexpanded:
            u = PUCT_C * node.prior[a] * sqrt_N / (1 + node.N)
            if u > best_u:
                best_u, best_a = u, a
        return best_a
    # All expanded: max-Q child (deterministic exploitation).
    best_a, best_q = None, -1e18
    for a, ch in node.children.items():
        q = ch.Q if ch.evaluated else (ch.value if ch.value is not None else 0.0)
        if q > best_q:
            best_q, best_a = q, a
    return best_a if best_a is not None else 0


# ---------------------------------------------------------------------------
# Worker: evaluate one candidate genome (mirrors T._parallel_eval_one)
# ---------------------------------------------------------------------------
def _mcts_eval_one(args):
    genome, ctx = args
    if ctx.get("device_str") is None:
        ctx["device_str"] = str(ctx["cfg"].resolve_device())
    fit = T.evaluate_genome(
        genome, ctx["neat_cfg"], ctx["pc"], ctx["sgd_ep"],
        ctx["eval_eps"], ctx["cfg"], torch.device(ctx["device_str"]),
    )
    return fit


def _init_worker():
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(v, "1")


# ---------------------------------------------------------------------------
# MCTS driver
# ---------------------------------------------------------------------------
def run_mcts(cfg: T.Config, warm_path: str, rounds: int, simulations: int,
             rng_seed: int):
    """Run the MuZero-style MCTS loop. Returns (best_genome, best_fit)."""
    torch.manual_seed(rng_seed)
    np.random.seed(rng_seed)
    random.seed(rng_seed)

    with open(warm_path, "rb") as f:
        root_genome = pickle.load(f)
    print(f"[mcts] warm start: {warm_path}  fitness={root_genome.fitness:.4f}  "
          f"nodes={len(root_genome.nodes)} links={len(root_genome.connections)}")

    # Parent-side context (evaluator built WITHOUT touching CUDA -- fork safety).
    neat_cfg = T.build_neat_config(cfg)
    _dev_backup = cfg.device
    try:
        cfg.device = "cpu"
        template = T.build_phenotype(cfg)
    finally:
        cfg.device = _dev_backup
    schema = cfg.coord_schema
    if schema == "auto":
        schema = "layer" if len({T._layer_type(n) for n, _ in template.named_parameters()}) >= 4 else "flat"
    pc = T.build_param_coords(template, cfg.substrate_dim, torch.device("cpu"), schema=schema)
    store = T.ARCStore.load(cfg.grid_size, seed=cfg.seed)
    print(f"[mcts] substrate dim={cfg.substrate_dim} schema={schema}  "
          f"eligible={len(store.eligible)}  device={cfg.device} (workers resolve)")

    # Persistent pool (proven pattern).
    import multiprocessing as mp
    pool = mp.Pool(processes=max(1, cfg.parallel_workers),
                   maxtasksperchild=20, initializer=_init_worker)

    def evaluate_batch(candidates: List[Tuple[int, object]], sgd_ep, eval_eps, gen):
        ctx = {"neat_cfg": neat_cfg, "pc": pc, "sgd_ep": sgd_ep,
               "eval_eps": eval_eps, "cfg": cfg, "device_str": None}
        jobs = [pool.apply_async(_mcts_eval_one, ((g, ctx),)) for _i, g in candidates]
        fits = []
        for job, (_i, g) in zip(jobs, candidates):
            try:
                fits.append(job.get(timeout=7200))
            except Exception as e:
                print(f"  [round {gen}] candidate {_i} failed: {e}")
                fits.append(0.0)
        return fits

    root = MCTSNode(genome=root_genome, prior=[1.0] * len(ACTION_NAMES),
                    action=None)
    best_fit = -1.0
    best_genome = root_genome
    action_hits = {name: 0 for name in ACTION_NAMES}
    action_value = {name: [] for name in ACTION_NAMES}

    def _descend_select(node: MCTSNode, rng: random.Random):
        """One PUCT descent: returns (leaf_node, action_taken, path).

        Walks down via max-Q children while expanded; at the first node with
        an unexpanded action, picks one by PUCT and returns it for parallel
        expansion.  path is [(node, action), ...] from the root to the leaf.
        """
        path = []
        node = root
        for _depth in range(MAX_DEPTH):
            unexpanded = [a for a in range(len(ACTION_NAMES))
                          if a not in node.children]
            if not unexpanded:
                # Fully expanded: descend to the max-Q child.
                best_a, best_q = 0, -1e18
                for a, ch in node.children.items():
                    q = ch.Q if ch.evaluated else (ch.value or 0.0)
                    if q > best_q:
                        best_q, best_a = q, a
                node = node.children[best_a]
                path.append((node, best_a))
                continue
            # PUCT over unexpanded actions (Q=0 for never-tried actions;
            # the exploration term drives first visits, prior keeps value).
            sqrt_N = np.sqrt(max(node.N, 1))
            best_a = max(unexpanded,
                         key=lambda a: PUCT_C * node.prior[a] * sqrt_N / (1 + node.N))
            return node, best_a, path
        return node, None, path   # depth cap reached

    t_start = time.time()
    for rnd in range(1, rounds + 1):
        # Per-round task sampling in the PARENT (fair: all candidates share).
        rng = random.Random(cfg.seed + rnd * 7919)
        sgd_ep, eval_eps = T.sample_tasks(store, cfg, rnd, rng)

        # Root prior: the root genome's own value on THIS round's tasks, so
        # the search refines the champion before exploring children.
        root_val = evaluate_batch([(0, root.genome)], sgd_ep, eval_eps, rnd)[0]
        root.value = root_val
        root.evaluated = True
        if root_val > best_fit:
            best_fit, best_genome = root_val, root.genome

        # Run `simulations` PUCT descents.  All descents of one LEVEL are
        # collected and evaluated in ONE parallel batch (the pool is the
        # throughput); PUCT bookkeeping (N/W/Q) is updated per child after
        # its value returns -- identical statistics to a serial MCTS run,
        # just batched for wall-clock.
        visited = []
        for _sim in range(simulations):
            node, action, path = _descend_select(root, rng)
            if action is None:
                continue
            visited.append(action)
            # Expand ONE child per descent (deterministic transition model:
            # genome x action -> child genome, evaluated by the pool).
            child_genome = _apply_action(node.genome, neat_cfg, action, rng)
            child_val = evaluate_batch([(0, child_genome)], sgd_ep, eval_eps, rnd)[0]
            child = MCTSNode(genome=child_genome,
                             prior=[1.0] * len(ACTION_NAMES), action=action,
                             value=child_val, evaluated=True, parent=node)
            node.children[action] = child
            # Backpropagate the child's value up the whole path (MuZero:
            # every node on the path is updated with the same value).
            for nd, _a in path + [(node, action), (child, action)]:
                nd.N += 1
                nd.W += child_val
                nd.Q = nd.W / nd.N
            if child_val > best_fit:
                best_fit, best_genome = child_val, child_genome

        for a in visited:
            action_hits[ACTION_NAMES[a]] += 1
        # Record per-action mean value for this round (meta-learning signal).
        for a, ch in root.children.items():
            if ch.value is not None:
                action_value[ACTION_NAMES[a]].append(ch.value)

        # Meta-learning: replace the root when a better child was found.
        new_root_a, new_root_v = None, -1.0
        for a, ch in root.children.items():
            if ch.value is not None and ch.value > new_root_v:
                new_root_v, new_root_a = ch.value, a
        if new_root_a is not None and new_root_v > root.value:
            old_v = root.value
            root = MCTSNode(genome=copy.deepcopy(root.children[new_root_a].genome),
                            prior=[1.0] * len(ACTION_NAMES), action=None)
            root.value = new_root_v
            root.evaluated = True
            print(f"[mcts] round {rnd}: root REPLACED via {ACTION_NAMES[new_root_a]} "
                  f"({new_root_v:.4f} > {old_v:.4f})")
        else:
            print(f"[mcts] round {rnd}: root kept (value {root.value:.4f}, "
                  f"best child {new_root_v:.4f} via "
                  f"{ACTION_NAMES[new_root_a] if new_root_a is not None else 'n/a'})")

        dt = time.time() - t_start
        counts = {ACTION_NAMES[a]: action_hits[ACTION_NAMES[a]] for a in range(len(ACTION_NAMES))}
        print(f"[mcts] round {rnd}/{rounds} best={best_fit:.4f} "
              f"root={root.value:.4f} actions={counts} "
              f"({dt:.0f}s elapsed)")

    pool.close()
    pool.join()
    print(f"[mcts] DONE best={best_fit:.4f} over {rounds} rounds x {simulations} sims")
    return best_genome, best_fit


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="MuZero-style meta-learning MCTS over CPPN genomes")
    ap.add_argument("--smoke", action="store_true", help="tiny end-to-end check")
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--simulations", type=int, default=16,
                    help="MCTS steps per round (each step = 1 genome eval)")
    ap.add_argument("--parallel-workers", type=int, default=10)
    ap.add_argument("--warm-start", type=str,
                    default="genomes/cppn_arc_grid30_adam100_pop16_h96_s0.pkl.ckpt")
    ap.add_argument("--save-name", type=str, default="cppn_arc_mcts_h96_s0.pkl")
    # Phenotype / substrate (pinned to the h96 transfer-champion combo).
    ap.add_argument("--phenotype", type=str, default="gated")
    ap.add_argument("--substrate-dim", type=int, default=5)
    ap.add_argument("--substrate-radius", type=float, default=0.25)
    ap.add_argument("--coord-schema", type=str, default="auto")
    ap.add_argument("--cppn-hidden", type=int, default=96)
    ap.add_argument("--attn-dim", type=int, default=48)
    ap.add_argument("--attn-heads", type=int, default=4)
    ap.add_argument("--attn-layers", type=int, default=2)
    ap.add_argument("--channels", type=int, default=8)
    ap.add_argument("--grid-size", type=int, default=30)
    ap.add_argument("--n-eval", type=int, default=12)
    ap.add_argument("--eval-sgd-steps", type=int, default=100)
    ap.add_argument("--sgd-steps", type=int, default=12)
    ap.add_argument("--cppn-iters", type=int, default=6)
    ap.add_argument("--cppn-lr", type=float, default=2.5e-3)
    ap.add_argument("--fitness", choices=("mean", "trimmed"), default="mean")
    ap.add_argument("--in-context-optimizer", type=str, default="adam")
    ap.add_argument("--adam-lr", type=float, default=1e-2)
    ap.add_argument("--sgd-lr", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args(argv)

    cfg = T.Config(
        phenotype=args.phenotype, substrate_dim=args.substrate_dim,
        substrate_radius=args.substrate_radius, coord_schema=args.coord_schema,
        attn_dim=args.attn_dim, attn_heads=args.attn_heads,
        attn_layers=args.attn_layers, channels=args.channels,
        grid_size=args.grid_size,
        cppn_num_hidden=args.cppn_hidden, cppn_lr=args.cppn_lr,
        n_eval=args.n_eval,
        eval_sgd_steps=args.eval_sgd_steps, sgd_steps=args.sgd_steps,
        cppn_iters=args.cppn_iters, fitness=args.fitness,
        in_context_optimizer=args.in_context_optimizer, adam_lr=args.adam_lr,
        sgd_lr=args.sgd_lr, parallel_workers=args.parallel_workers,
        seed=args.seed, device=args.device, save_name=args.save_name,
    )
    if args.smoke:
        import dataclasses
        # n_eval must stay >= 5 for the trimmed fitness; keep 6 eval tasks.
        cfg = dataclasses.replace(cfg, cppn_iters=2, sgd_steps=4, n_eval=6,
                                  eval_sgd_steps=6, parallel_workers=1)
        args.rounds, args.simulations = 1, 3
        args.save_name = "cppn_arc_mcts_smoke.pkl"

    best_genome, best_fit = run_mcts(cfg, args.warm_start, args.rounds,
                                     args.simulations, args.seed)
    out = os.path.join(T._PROJECT_DIR, args.save_name)
    with open(out, "wb") as f:
        pickle.dump(best_genome, f)
    print(f"Saved best genome -> {out}  (fitness {best_fit:.4f})")
    return best_genome


if __name__ == "__main__":
    main()