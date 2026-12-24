#!/usr/bin/env python
"""Parallel sharded runner for challenge-protocol eval (N workers, unbatched).

Each worker gets a contiguous shard of tasks, loads its own copy of the
genome, builds its own phenotype per task, and runs the EXACT unbatched
adapt_curve / exact_grid_match code path -- so results are bit-identical to
the single-process scorer (episodes are deterministic; no RNG is consumed).

Outputs: one JSONL shard file per worker + merged stdout logs.  The merge
step concatenates shard rows into the final JSONL.

Usage:
    python experiments/eval_parallel_shards.py --genome h96-final \
        --workers 4 --out results/eval_x.jsonl [--limit N] [--version arcagi2]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import train_cppn_arc as T  # noqa: E402


def worker_fn(args_dict, shard_tasks, out_path):
    """Run one shard. Imported lazily so torch is only set up in workers."""
    import pickle
    import random
    import time

    import numpy as np
    import torch

    import eval_h96_challenge_all120 as E

    cfg = E.make_cfg(hidden=E.WINNER_GENOMES[args_dict["genome"]][1])
    device = torch.device(args_dict.get("device") or
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    genome_path, _hidden = E.WINNER_GENOMES[args_dict["genome"]]

    template = T.build_phenotype(cfg)
    pc = T.build_param_coords(template, cfg.substrate_dim,
                              torch.device("cpu"), schema="layer")
    neat_cfg = T.build_neat_config(cfg)
    g = pickle.load(open(genome_path, "rb"))
    cppn = T.create_torch_cppn(genome=g, config=neat_cfg,
                               leaf_names=[f"c{i}" for i in range(pc.dim)],
                               node_names=["w"])
    store = T.ARCStore(grid_size=E.GRID, tasks=[], eligible=[])
    rng = random.Random(0)

    label = f"{args_dict['genome']}-challenge"
    pred_dir = args_dict.get("save_predictions")
    if pred_dir:
        pred_dir = os.path.join(pred_dir, f"{args_dict['genome']}_{args_dict['version']}")
        os.makedirs(pred_dir, exist_ok=True)

    out = open(out_path, "a")
    t0 = time.time()
    n = 0
    for t in shard_tasks:
        tid = str(getattr(t, "id", ""))
        ep = store.make_challenge_episode(t, rng)
        phen = T.build_phenotype(cfg).to(device)
        substrate = T._substrate_for(ep, pc, cfg)
        with torch.no_grad():
            W = T.encode(cppn, pc, substrate).to(device)
        T.load_param_vector(phen, pc, W)
        curve = E.adapt_curve(phen, ep, device, 300, reads=E.READS)
        exact = E.exact_grid_match(phen, ep, device)
        rec = {"genome": label,
               "version": args_dict["version"],
               "task": tid,
               "n_demos": ep.n_demos,
               "acc": {r: round(curve[r], 4) for r in E.READS},
               "exact_match_300": int(exact)}
        out.write(json.dumps(rec) + "\n")
        out.flush()
        if pred_dir is not None:
            h, w = ep.shape
            pred = curve[f"_pred_{E.EXACT_READ}"].numpy()[:h, :w].astype(int)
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
        n += 1
        if n % 5 == 0:
            el = time.time() - t0
            print(f"  [shard] {n}/{len(shard_tasks)} done, {el:.0f}s "
                  f"({el / n:.1f}s/task)", flush=True)
    out.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--genome", default="h96-final",
                    choices=sorted(__import__("eval_h96_challenge_all120").WINNER_GENOMES))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True, help="merged output JSONL")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--version", default="arcagi2")
    ap.add_argument("--device", default=None)
    ap.add_argument("--save-predictions", default=None)
    ap.add_argument("--shard-dir", default=None,
                    help="dir for per-worker shard JSONLs (default: <out>.shardN)")
    args = ap.parse_args()

    import eval_h96_challenge_all120 as E

    tasks = E.load_pool(args.version)
    if args.limit:
        tasks = tasks[:args.limit]

    # Resume: drop tasks already present in the merged output.
    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if r.get("genome") == f"{args.genome}-challenge":
                    done.add(r["task"])
    todo = [t for t in tasks if str(getattr(t, "id", "")) not in done]
    if not todo:
        print("nothing to do (all tasks already scored)")
        return

    W = min(args.workers, len(todo))
    shard_dir = args.shard_dir or (args.out + ".shards")
    os.makedirs(shard_dir, exist_ok=True)
    shards = [todo[i::W] for i in range(W)]  # round-robin: balances task cost

    print(f"[parallel] {args.genome} | {len(todo)} tasks | {W} workers | "
          f"version={args.version}", flush=True)

    import multiprocessing as mp
    ctx = mp.get_context("spawn")  # spawn: clean CUDA state per worker
    argbase = {"genome": args.genome, "version": args.version,
               "device": args.device, "save_predictions": args.save_predictions}
    procs = []
    for i, sh in enumerate(shards):
        sp = os.path.join(shard_dir, f"shard{i}.jsonl")
        p = ctx.Process(target=worker_fn, args=(argbase, sh, sp),
                        name=f"shard{i}")
        p.start()
        procs.append((p, sp))

    fail = False
    for p, _ in procs:
        p.join()
        if p.exitcode != 0:
            fail = True
            print(f"[parallel] worker {p.name} FAILED (exit {p.exitcode})",
                  flush=True)

    # Merge shards into the final JSONL.
    with open(args.out, "a") as out:
        for _, sp in procs:
            if os.path.exists(sp):
                with open(sp) as f:
                    out.write(f.read())
    total = sum(1 for _ in open(args.out))
    print(f"[parallel] done. merged {total} rows into {args.out}"
          + (" (WITH FAILURES)" if fail else ""), flush=True)
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()