"""CHALLENGE-PROTOCOL re-evaluation of the 119/120 genome (h96-final).

This is the scoring the ARC challenge actually uses, and it differs from the
OLD eval in exactly two ways:

  OLD eval (eval_g30_pop16_all120.py, pre-2026-12-22):
    - demos = up to max_demos (3) train pairs, ONE held-out train pair was the
      query, target = that held-out train output.  So the model was scored on
      predicting a TRAIN output, adapting on <=3 demos.

  CHALLENGE protocol (this script, via ARCStore.make_challenge_episode):
    - demos = ALL of the task's train pairs (no cap, no held-out query).
    - query = the task's real TEST input; target = the task's real TEST output.
    - in-context SGD/Adam adaptation runs against the train demo pairs, then
      the phenotype predicts the test output, scored cell-wise against
      task.test[0][1] over the test output's true (unpadded) region.

Protocol per task (identical to the recorded h96-final protocol otherwise):
  gated d48/h4/L2, grid 30, channels 8, cppn hidden 96, layer substrate,
  single 300-step Adam pass (lr 0.01), accuracy read at 100 and 300 steps,
  "solved" = cell accuracy >= 0.99 at 300 steps.

Writes results/eval_h96_challenge_all120.jsonl (resume-safe; distinct file
from the old-protocol JSONL so the two are never mixed).

Usage:
    .venv/bin/python experiments/eval_h96_challenge_all120.py            # all 120
    .venv/bin/python experiments/eval_h96_challenge_all120.py --limit 5  # smoke
    .venv/bin/python experiments/eval_h96_challenge_all120.py --report
"""
import argparse
import json
import os
import pickle
import random
import sys
import time

import numpy as np
import torch

# --- path bootstrap: this script lives in experiments/ but imports the
# --- repo-root pipeline and references root-relative data folders.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
os.chdir(_ROOT)

import train_cppn_arc as T
from diag_adam_budget_grid30 import adapt_curve, exact_grid_match
from eval_all120_grid30 import load_all_official

GRID = 30
READS = [200, 300]
SOLVE_THR = 0.99
# The ARC challenge scores a task SOLVED only on an EXACT grid match (every
# cell of the predicted output equals the target).  Cell-wise accuracy >= 0.99
# is the soft companion; exact match is the number that matters.
EXACT_READ = 300
# Default output (ARC-AGI-2 official test split); --version swaps pool+file.
OUT_JSONL = "results/eval_h96_challenge_all120.jsonl"
GENOME_PATH = "genomes/cppn_arc_grid30_adam100_pop16_h96_s0.pkl"
HIDDEN = 96

# The other ARC-AGI-2 winners whose OLD-protocol scores were near h96-final's
# (0.9999@300).  label -> (genome path, cppn_num_hidden).  Paths/sizes copied
# verbatim from eval_g30_pop16_all120.py GENOME_SPECS and eval_all120_grid30.py
# so each winner is re-scored under the IDENTICAL challenge protocol + Config.
WINNER_GENOMES = {
    "h96-final":      ("genomes/cppn_arc_grid30_adam100_pop16_h96_s0.pkl", 96),
    "grid15-winner":  ("genomes/cppn_arc_adam100_pop16_e12_s0.pkl", 48),
    "g30-bestseen":   ("genomes/cppn_arc_grid30_adam100_pop16_e12_s0.pkl.ckpt", 48),
    "g30-final":      ("genomes/cppn_arc_grid30_adam100_pop16_e12_s0.pkl", 48),
    "mcts-h96":       ("cppn_arc_mcts_h96_s0.pkl", 96),
}


def load_pool(version, exclude_train_pool=False):
    """Test-task pool for a dataset version, with the grid-30 eligibility
    filter (every train+test pair <= 30x30 on BOTH dims) and the requirement
    of a real test pair to score against.  Default version == arckit default
    (arcagi2) == load_all_official().

    exclude_train_pool=True drops tasks whose id appears in the arcagi2 train
    pool -- the split h96-final was meta-trained/selected on.  Use it to get a
    genuinely UNSEEN read out of another version's test split (without it, a
    version that shares ids with the meta-train pool is in-distribution and
    its score is not out-of-sample evidence)."""
    import arckit
    if exclude_train_pool:
        tr_pool, _ = arckit.load_data()          # arcagi2 train (meta-train source)
        banned = {str(t.id) for t in tr_pool.tasks}
    else:
        banned = set()
    if version in ("arcagi2", "default"):
        tasks = load_all_official()
    else:
        _, test_ds = arckit.load_data(version=version)
        tasks = list(test_ds.tasks)
    ok = []
    for t in tasks:
        if not list(getattr(t, "test", [])):
            continue
        if banned and str(getattr(t, "id", "")) in banned:
            continue
        fit = True
        for grp in ("train", "test"):
            for x, y in getattr(t, grp, []):
                x, y = np.asarray(x), np.asarray(y)
                if max(x.shape) > GRID or max(y.shape) > GRID:
                    fit = False
                    break
            if not fit:
                break
        if fit:
            ok.append(t)
    return ok


def _paths(version, unseen=False, genome_key="h96-final"):
    # h96-final keeps its exact historical naming so the headline run's file
    # and label are byte-identical to before this parameterization.
    if genome_key == "h96-final":
        if version in ("arcagi2", "default"):
            if unseen:
                return ("results/eval_h96_challenge_all120_unseen.jsonl",
                        "h96-final-challenge-unseen")
            return OUT_JSONL, "h96-final-challenge"
        tag = version.replace("_", "")
        if unseen:
            tag += "_unseen"
        return f"results/eval_h96_challenge_{tag}.jsonl", f"h96-final-challenge-{tag}"
    # Other winners: a distinct file + label per genome, so their challenge
    # rows can never mix with h96-final's (or each other's).
    if version in ("arcagi2", "default"):
        vtag = "all120"
    else:
        vtag = version.replace("_", "")
    if unseen:
        vtag += "_unseen"
    file_tag = genome_key.replace("-", "")
    return (f"results/eval_{file_tag}_challenge_{vtag}.jsonl",
            f"{genome_key}-challenge")


def make_cfg(hidden=HIDDEN):
    # Identical Config to the recorded h96-final all-120 protocol.
    return T.Config(phenotype="gated", channels=8, attn_dim=48, attn_heads=4,
                    attn_layers=2, grid_size=GRID, pop_size=16, n_eval=12,
                    seed=0, cppn_num_hidden=hidden, gated_branches=3,
                    eval_sgd_steps=300, sgd_lr=0.1,
                    in_context_optimizer="adam", adam_lr=0.01)


def score_all(limit=0, device_str="auto", version="arcagi2", unseen=False,
              genome_key="h96-final", save_predictions=None, out_override=None):
    if genome_key not in WINNER_GENOMES:
        raise SystemExit(f"unknown --genome {genome_key!r}; "
                         f"choose from {sorted(WINNER_GENOMES)}")
    genome_path, hidden = WINNER_GENOMES[genome_key]
    cfg = make_cfg(hidden=hidden)
    if device_str != "auto":
        cfg.resolve_device = lambda: torch.device(device_str)
    device = cfg.resolve_device()
    out_jsonl, label = _paths(version, unseen, genome_key)
    if out_override:
        # Diagnostic runs (e.g. save-predictions subsets) write to their own
        # file so they never resume-skip against, or mix into, the headline run.
        out_jsonl = out_override

    tasks = load_pool(version, exclude_train_pool=unseen)
    if limit:
        tasks = tasks[:limit]
    tag = f"{genome_key}:{version}{'-unseen' if unseen else ''}"
    print(f"[challenge:{tag}] {len(tasks)} official tasks at grid {GRID} | "
          f"genome={genome_path} h={hidden} | device={device}", flush=True)

    template = T.build_phenotype(cfg)
    pc = T.build_param_coords(template, cfg.substrate_dim,
                              torch.device("cpu"), schema="layer")
    neat_cfg = T.build_neat_config(cfg)
    g = pickle.load(open(genome_path, "rb"))
    cppn = T.create_torch_cppn(genome=g, config=neat_cfg,
                               leaf_names=[f"c{i}" for i in range(pc.dim)],
                               node_names=["w"])

    # Challenge-protocol episode builder (ALL train demos -> predict test out).
    store = T.ARCStore(grid_size=GRID, tasks=[], eligible=[])

    # Resume: skip task ids already present for this genome in the JSONL.
    done = set()
    if os.path.exists(out_jsonl):
        with open(out_jsonl) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if r.get("genome") == label:
                    done.add(r["task"])

    per = {r: [] for r in READS}
    exact_flags = []
    rng = random.Random(0)
    out = open(out_jsonl, "a")
    pred_dir = None
    if save_predictions:
        pred_dir = os.path.join(save_predictions, f"{genome_key}_{version}")
        os.makedirs(pred_dir, exist_ok=True)
    t0 = time.time()
    n = 0
    for ti, t in enumerate(tasks):
        tid = str(getattr(t, "id", ""))
        if tid in done:
            continue
        ep = store.make_challenge_episode(t, rng)
        phen = T.build_phenotype(cfg).to(device)
        substrate = T._substrate_for(ep, pc, cfg)
        with torch.no_grad():
            W = T.encode(cppn, pc, substrate).to(device)
        T.load_param_vector(phen, pc, W)
        curve = adapt_curve(phen, ep, device, 300, reads=READS)
        # ARC-team-style EXACT grid match at the final read: the predicted grid
        # must equal the target grid on every cell of the true region.
        exact = exact_grid_match(phen, ep, device)
        exact_flags.append(exact)
        rec = {"genome": label,
               "version": version,
               "task": tid,
               "n_demos": ep.n_demos,
               "acc": {r: round(curve[r], 4) for r in READS},
               "exact_match_300": int(exact)}
        out.write(json.dumps(rec) + "\n")
        out.flush()
        if pred_dir is not None:
            # Save the predicted + target grids for side-by-side viewing.
            h, w = ep.shape
            pred = curve[f"_pred_{EXACT_READ}"].numpy()[:h, :w].astype(int)
            epd = T._ep_on_device(ep, device)
            with torch.no_grad():
                tgt = (epd.target.squeeze(0) * 9.0).round().long().to("cpu").numpy()[:h, :w].astype(int)
            np.savez(os.path.join(pred_dir, f"{tid}.npz"),
                     pred=pred, target=tgt, shape=np.array([h, w]))
            with open(os.path.join(pred_dir, f"{tid}.txt"), "w") as gf:
                gf.write(f"task {tid}  exact_match={int(exact)}  "
                         f"acc300={curve[300]:.4f}  n_demos={ep.n_demos}\n")
                gf.write("PREDICTED:\n")
                for row in pred:
                    gf.write(" ".join(str(v) for v in row) + "\n")
                gf.write("TARGET:\n")
                for row in tgt:
                    gf.write(" ".join(str(v) for v in row) + "\n")
        for r in READS:
            per[r].append(curve[r])
        n += 1
        if n % 10 == 0:
            el = time.time() - t0
            print(f"  [challenge:{version}] {n}/{len(tasks)-len(done)} done, "
                  f"{el:.0f}s elapsed ({el/n:.1f}s/task) "
                  f"(mean@300 {np.mean(per[300]):.4f}, "
                  f"exact {int(np.sum(exact_flags))}/{len(exact_flags)})",
                  flush=True)
    out.close()

    a200, a300 = np.array(per[READS[0]]), np.array(per[READS[1]])
    n_exact = int(np.sum(exact_flags))
    print(f"\n[challenge:{tag}] {genome_key} | n={len(a300)} "
          f"mean@{READS[0]}={a200.mean():.4f}  mean@{READS[1]}={a300.mean():.4f}  "
          f"cell-solved@{READS[1]}(>= {SOLVE_THR})={int((a300 >= SOLVE_THR).sum())}/{len(tasks)}  "
          f"EXACT-solved@{READS[1]}={n_exact}/{len(tasks)}")
    if genome_key == "h96-final":
        print("[challenge] OLD-protocol h96-final bar (ARC-AGI-2): 0.9840@100 / "
              "0.9999@300 / 119/120 cell-solved")


def report(version="arcagi2", unseen=False, genome_key="h96-final"):
    from collections import defaultdict
    out_jsonl, label = _paths(version, unseen, genome_key)
    agg = defaultdict(list)
    with open(out_jsonl) as f:
        for line in f:
            r = json.loads(line)
            if r.get("genome") == label:
                agg["task:" + r["task"]].append(r)
    rows = [v[0] for v in agg.values()]
    r0, r1 = str(READS[0]), str(READS[1])
    # Tolerate legacy rows that only have the old @100/@300 keys.
    def _acc(r, key):
        a = r.get("acc", {})
        if key in a:
            return a[key]
        if key == r0 and "100" in a:
            return a["100"]
        return a.get(r1)
    a0 = np.array([_acc(r, r0) for r in rows], dtype=float)
    a300 = np.array([_acc(r, r1) for r in rows], dtype=float)
    print(f"{genome_key} CHALLENGE protocol | version={version} "
          f"{'(unseen: excl. meta-train pool)' if unseen else ''} | n={len(a300)}")
    print(f"  mean@{READS[0]} = {np.nanmean(a0):.4f}")
    print(f"  mean@{READS[1]} = {np.nanmean(a300):.4f}")
    print(f"  cell-solved@{READS[1]} (acc>=0.99) = {int((a300 >= SOLVE_THR).sum())}/{len(a300)}")
    if any("exact_match_300" in r for r in rows):
        ex = [r.get("exact_match_300") for r in rows]
        n_have = sum(1 for e in ex if e is not None)
        print(f"  EXACT-solved@300 (ARC-team scoring) = {int(sum(e for e in ex if e is not None))}"
              f"/{n_have}" + (f"  ({len(a300)-n_have} rows pre-date exact-match)" if n_have < len(a300) else ""))
    r1 = str(READS[1])
    hard = sorted(rows, key=lambda r: _acc(r, r1))[:8]
    print(f"  hardest tasks @{READS[1]}:")
    for r in hard:
        print(f"    {r['task'][:8]}  acc{READS[1]}={_acc(r, r1):.4f}  "
              f"n_demos={r.get('n_demos')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--version", type=str, default="arcagi2",
                    help="dataset version: arcagi2 (default official split), "
                         "arc (ARC-AGI-1, 400 test tasks), kaggle2025, ...")
    ap.add_argument("--unseen", action="store_true",
                    help="drop tasks whose id appears in the arcagi2 train "
                         "pool (the genome's meta-train source) -> genuinely "
                         "unseen read; use for cross-version transfer claims")
    ap.add_argument("--genome", type=str, default="h96-final",
                    choices=sorted(WINNER_GENOMES),
                    help="which winning genome to re-score under the challenge "
                         "protocol (default h96-final, the headline run)")
    ap.add_argument("--save-predictions", type=str, default=None, metavar="DIR",
                    help="also save each task's predicted + target grids "
                         "(.npz and a side-by-side .txt) under DIR for viewing")
    ap.add_argument("--out", type=str, default=None, metavar="JSONL",
                    help="override the output JSONL (for diagnostic subsets so "
                         "they never resume-skip against the headline file)")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if args.report:
        report(version=args.version, unseen=args.unseen, genome_key=args.genome)
    else:
        # Guard: legacy rows with acc keys {100, 300} would KeyError on the
        # new READS = [200, 300].  Refuse to mix protocols in one file.
        _out_jsonl, _label = _paths(args.version, args.unseen, args.genome)
        if args.out:
            _out_jsonl = args.out
        if _out_jsonl and os.path.exists(_out_jsonl):
            with open(_out_jsonl) as _f:
                for _line in _f:
                    try:
                        _r = json.loads(_line)
                    except Exception:
                        continue
                    _keys = set(_r.get("acc", {}).keys())
                    if "100" in _keys:
                        print(f"ERROR: {_out_jsonl} contains legacy rows with "
                              f"acc@100 (READS were [100,300]); this run reads "
                              f"@{READS[0]}/@{READS[1]}. Use a fresh --out file "
                              f"or delete the legacy file.", file=sys.stderr)
                        sys.exit(1)
        score_all(limit=args.limit, device_str=args.device,
                  version=args.version, unseen=args.unseen,
                  genome_key=args.genome, save_predictions=args.save_predictions,
                  out_override=args.out)