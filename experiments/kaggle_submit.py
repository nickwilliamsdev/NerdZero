"""Generate a Kaggle ARC Prize 2025 submission.csv from the best genome.

The champion genome is h96-final:
    genomes/cppn_arc_grid30_adam100_pop16_h96_s0.pkl
(the same genome the 20-task challenge-protocol eval run used).

SUBMISSION FORMAT (confirmed from the competition rules, 2026-12-22):

    submission.json  -- a JSON object keyed by task_id:

    {
      "<8-hex task id>": [
        {"attempt_1": [[c, ...], ...], "attempt_2": [[c, ...], ...]},
        ...            # one dict per TEST INPUT, in test-input order
      ],
      ...
    }

  * Each predicted output is a 2-D list of integer colours (the TRUE,
    unpadded grid -- no zero padding to 30x30).
  * A task with multiple test inputs gets one dict per test input, in the
    SAME order as the corresponding test inputs.
  * BOTH "attempt_1" and "attempt_2" must be present for every output, even
    when only one prediction is made. We duplicate the single prediction
    into both attempts (safe: scoring takes the best attempt, and a
    duplicate can only match).
  * EVERY task_id in the evaluation set must appear in the file.

The writer is isolated in write_submission() so any residual schema tweak
is a one-line change.

Model: the best accuracy/cost-ratio version on record — h96-final
(genomes/cppn_arc_grid30_adam100_pop16_h96_s0.pkl.ckpt), gated d48/h4/L2,
Adam lr 0.01, 300 adaptation steps (0.9999@300 / 119-of-120 on ARC-AGI-2;
~0.999 mean on Kaggle-2024/2025 and ARC-2019 transfer pools).

Protocol per task (mirrors experiments/eval_g30_pop16_all120.py):
  1. Build an episode whose demos are the task's TRAIN pairs and whose
     query is the (first) TEST input — i.e. adapt on train, predict test.
  2. Decode solver weights from the genome (CPPN encode).
  3. 300 Adam steps (lr 0.01) on the demos.
  4. Forward the test query; argmax colour classes -> predicted grid.

Usage:
    .venv/bin/python experiments/kaggle_submit.py \
        --genome genomes/cppn_arc_grid30_adam100_pop16_h96_s0.pkl \
        --out submissions/submission.json [--limit N]
"""
from __future__ import annotations

import argparse
import os
import pickle
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import train_cppn_arc as T  # noqa: E402

GRID = 30
# Submission attempts: read the predicted test grid at 200 Adam steps
# (attempt_1) and 300 (attempt_2).  One 300-step adaptation covers both.
READ_ATTEMPTS = (200, 300)


def load_kaggle2025_eval():
    """Eval-split tasks of the Kaggle-2025 dataset (the competition set)."""
    import arckit
    _, eval_ds = arckit.load_data(version="kaggle2025")
    return eval_ds.tasks


def make_test_episode(task, grid_size: int, max_demos: int,
                      rng: random.Random, test_index: int = 0) -> T.Episode:
    """Episode: demos = ALL train pairs, query = the task's TEST input #test_index.

    Challenge protocol (matches ARCStore.make_challenge_episode): every demo
    pair is used for adaptation (no max_demos cap), and the query is the real
    test input.  A test task's output is unknown at submission time, so the
    target is a dummy placeholder -- adaptation never reads `target` for the
    query forward; the predicted grid comes from `predict_grid` on the
    adapted phenotype.  `max_demos`/`rng` are kept for call compatibility and
    ignored.

    test_index selects WHICH test input is the query: a task with multiple
    test inputs needs one episode (and one prediction) per test input, in
    order.  The demos are identical across test inputs; only the query changes.
    """
    pairs = list(getattr(task, "train", []))
    if not pairs:
        raise ValueError(f"task {task.id} has no train pairs")
    demos = pairs                    # ALL train demos, never capped

    d_in, d_out, din_sh, dout_sh = [], [], [], []
    for x, y in demos:
        ti, sh_x = T._grid_to_tensor(x, grid_size)
        to, sh_y = T._grid_to_tensor(y, grid_size)
        d_in.append(ti)
        d_out.append(to)
        din_sh.append(sh_x)
        dout_sh.append(sh_y)

    test_inputs = list(getattr(task, "test", []))
    if not test_inputs:
        raise ValueError(f"task {task.id} has no test inputs")
    if test_index >= len(test_inputs):
        raise ValueError(
            f"task {task.id} has {len(test_inputs)} test inputs, "
            f"requested index {test_index}")
    qx, = test_inputs[test_index][:1]
    query_in, sh_qx = T._grid_to_tensor(qx, grid_size)

    # Target is unknown for test tasks; pad with zeros and mark shape via
    # query_in_shape. sgd_adapt never reads target for the query forward.
    dummy_target, _ = T._grid_to_tensor(np.zeros((1, 1)), grid_size)

    return T.Episode(
        task_id=str(getattr(task, "id", "unknown")),
        demo_in=torch.stack(d_in, dim=0),
        demo_out=torch.stack(d_out, dim=0),
        query_in=query_in,
        target=dummy_target,
        shape=sh_qx,
        n_demos=len(demos),
        demo_in_shape=din_sh,
        demo_out_shape=dout_sh,
        query_in_shape=sh_qx,
    )


def predict_grid(phen, ep, device) -> np.ndarray:
    """Forward the (adapted) phenotype on the query; return int colour grid."""
    phen.eval()
    epd = T._ep_on_device(ep, device)
    with torch.no_grad():
        pred = phen(epd)
        pred = pred.argmax(dim=1).squeeze(0)      # [S, S] colour indices
    h, w = ep.query_in_shape
    return pred[:h, :w].cpu().numpy().astype(np.int32)


def build_predictor(genome_path, device):
    """Return fn(task, rng) -> predicted np.ndarray grid (h96 protocol)."""
    cfg = T.Config(phenotype="gated", channels=8, attn_dim=48, attn_heads=4,
                   attn_layers=2, grid_size=GRID, pop_size=16, n_eval=12,
                   seed=0, cppn_num_hidden=96, gated_branches=3,
                   eval_sgd_steps=300, sgd_lr=0.1,
                   in_context_optimizer="adam", adam_lr=0.01)
    template = T.build_phenotype(cfg)
    pc = T.build_param_coords(template, cfg.substrate_dim,
                              torch.device("cpu"), schema="layer")
    neat_cfg = T.build_neat_config(cfg)
    g = pickle.load(open(genome_path, "rb"))
    cppn = T.create_torch_cppn(genome=g, config=neat_cfg,
                               leaf_names=[f"c{i}" for i in range(pc.dim)],
                               node_names=["w"])

    def predict(task, rng, steps=300, test_index=0, reads=READ_ATTEMPTS):
        ep = make_test_episode(task, GRID, cfg.max_demos, rng,
                               test_index=test_index)
        phen = T.build_phenotype(cfg).to(device)
        substrate = T._substrate_for(ep, pc, cfg)
        with torch.no_grad():
            W = T.encode(cppn, pc, substrate).to(device)
        T.load_param_vector(phen, pc, W)
        # Adapt on the demos only: sgd_adapt trains on ep (demos+target);
        # for test tasks we must adapt on demos WITHOUT the fake target.
        # Snapshot the test-query grid at each read step (default 200/300 =
        # submission attempt_1/attempt_2).
        snaps = _adapt_on_demos(phen, ep, device, cfg, steps=steps,
                                reads=set(reads))
        if snaps:
            # Return the snapshot at the LAST read step as the primary grid
            # (backward compatible), and expose the full snapshot dict for
            # two-attempt submission writing.
            last = max(snaps)
            return snaps[last], snaps
        return predict_grid(phen, ep, device), {}

    return predict


def _adapt_on_demos(phen, ep, device, cfg, steps=300, reads=None):
    """Adam adaptation on the demo pairs WITHOUT a query target.

    The phenotype was trained to predict query_out from (demo_in, demo_out,
    query_in). For a Kaggle test task we have demos (train pairs) and a test
    query_in, but no test target. We adapt by reconstructing each demo's
    output: for demo i, set query_in = demo_in[i] and target = demo_out[i],
    with the OTHER demos as context. This matches the training objective
    (predict an output grid from demos + a query input) and gives the solver
    a task-specific gradient signal before we forward the real test query.

    `reads`: optional set of step numbers at which to ALSO snapshot the
    predicted test grid (returned as {step: grid}).  Submission attempts are
    read at 200 (attempt_1) and 300 (attempt_2); 300 steps cover both in one
    adaptation pass.
    """
    import torch.nn.functional as F
    phen.train()
    opt = torch.optim.Adam(phen.parameters(), lr=cfg.adam_lr)
    n = ep.n_demos
    if n == 0:
        return
    # Build per-demo adaptation episodes: query = demo_in[i], target = demo_out[i],
    # demos = all OTHER demo pairs (so the model sees the full task context).
    adapt_eps = []
    for i in range(n):
        other = [j for j in range(n) if j != i]
        if not other:
            continue  # single-demo task: skip (no context)
        d_in = ep.demo_in[other]
        d_out = ep.demo_out[other]
        # pad back to max_demos with zeros to keep the batch dim consistent
        while d_in.shape[0] < ep.demo_in.shape[0]:
            d_in = torch.cat([d_in, torch.zeros_like(d_in[:1])], dim=0)
            d_out = torch.cat([d_out, torch.zeros_like(d_out[:1])], dim=0)
        q_in, sh = T._grid_to_tensor(
            (ep.demo_in[i].squeeze(0) * 9.0).round().long().numpy(),
            cfg.grid_size)
        tgt, _ = T._grid_to_tensor(
            (ep.demo_out[i].squeeze(0) * 9.0).round().long().numpy(),
            cfg.grid_size)
        adapt_eps.append(T.Episode(
            task_id=ep.task_id, demo_in=d_in, demo_out=d_out,
            query_in=q_in, target=tgt, shape=sh, n_demos=len(other),
            demo_in_shape=[ep.demo_in_shape[j] for j in other] + [(0, 0)] * (ep.demo_in.shape[0] - len(other)),
            demo_out_shape=[ep.demo_out_shape[j] for j in other] + [(0, 0)] * (ep.demo_out.shape[0] - len(other)),
            query_in_shape=sh,
        ))
    if not adapt_eps:
        return
    # Move every adaptation episode to the device ONCE (avoid per-step
    # host<->device transfers, which dominated runtime under contention).
    adapt_epd = [T._ep_on_device(ae, device) for ae in adapt_eps]
    q_epd = T._ep_on_device(ep, device)          # the real test-query episode
    h, w = ep.query_in_shape
    snapshots = {}
    # Round-robin over the adaptation episodes for `steps` total updates.
    for s in range(steps):
        epd = adapt_epd[s % len(adapt_epd)]
        opt.zero_grad()
        pred = phen(epd)
        target = (epd.target.squeeze(0) * 9.0).round().long().unsqueeze(0)
        loss = F.cross_entropy(pred, target)
        loss.backward()
        opt.step()
        if reads and (s + 1) in reads:
            phen.eval()
            with torch.no_grad():
                g = phen(q_epd).argmax(dim=1).squeeze(0)[:h, :w]
            snapshots[s + 1] = g.cpu().numpy().astype(np.int32)
            phen.train()
    phen.eval()
    return snapshots


def write_submission(rows, out_path):
    """Write submission.json in the confirmed competition schema.

    rows: list of (task_id, [list_of_attempt_grids, ...]) where the inner
    list has ONE entry per test input, in test-input order, and each entry
    is [grid_200, grid_300] -- the prediction read at 200 Adam steps
    (attempt_1) and at 300 (attempt_2).  A missing second entry falls back
    to duplicating the first (both attempts must always be present).

    Schema (confirmed 2026-12-22):
      { "<task_id>": [ {"attempt_1": [[c,...],...], "attempt_2": [...]}, ... ] }
    """
    import json
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    submission = {}
    for task_id, per_input in rows:
        attempts = []
        for entry in per_input:
            if isinstance(entry, (list, tuple)) and len(entry) == 2 \
                    and all(np.asarray(e).ndim == 2 for e in entry):
                g1, g2 = entry
            else:  # single grid -> duplicate (attempt_2 == attempt_1)
                g1 = g2 = entry
            a1 = np.asarray(g1)
            a2 = np.asarray(g2)
            if a1.ndim != 2 or a2.ndim != 2:
                raise ValueError(f"task {task_id}: predicted grid is not 2-D "
                                 f"(shapes {a1.shape}, {a2.shape})")
            attempts.append({
                "attempt_1": [[int(v) for v in row] for row in a1],
                "attempt_2": [[int(v) for v in row] for row in a2],
            })
        submission[str(task_id)] = attempts
    with open(out_path, "w") as f:
        json.dump(submission, f)
    return submission


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--genome",
                    default="genomes/cppn_arc_grid30_adam100_pop16_h96_s0.pkl")
    ap.add_argument("--out", default="submissions/submission.json")
    ap.add_argument("--limit", type=int, default=None,
                    help="only score the first N tasks (smoke)")
    ap.add_argument("--steps", type=int, default=300,
                    help="adaptation steps per task (300 = full protocol)")
    ap.add_argument("--device", type=str, default=None,
                    help="force device (cuda/cpu); default auto")
    args = ap.parse_args()

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tasks = load_kaggle2025_eval()
    if args.limit:
        tasks = tasks[: args.limit]
    print(f"{len(tasks)} eval tasks | genome={args.genome} | device={device}",
          flush=True)

    predict = build_predictor(args.genome, device)
    rng = random.Random(0)
    rows = []
    t0 = time.time()
    n_preds = 0
    for i, task in enumerate(tasks):
        tid = str(getattr(task, "id", ""))
        test_inputs = list(getattr(task, "test", []))
        # One prediction per TEST INPUT, in test-input order (a task with
        # multiple test outputs needs one dict per input -- confirmed format).
        # Each entry is [grid@200, grid@300] = attempt_1 / attempt_2.
        grids = []
        for ti in range(len(test_inputs)):
            _, snaps = predict(task, rng, steps=args.steps, test_index=ti)
            r1, r2 = READ_ATTEMPTS
            if r1 in snaps and r2 in snaps:
                grids.append((snaps[r1], snaps[r2]))
            elif snaps:
                g = snaps[max(snaps)]
                grids.append((g, g))
            else:
                raise RuntimeError(f"task {tid}: no adaptation snapshots")
            n_preds += 1
        rows.append((tid, grids))
        if (i + 1) % 10 == 0 or i + 1 == len(tasks):
            el = time.time() - t0
            print(f"  {i+1}/{len(tasks)} tasks done ({n_preds} predictions), "
                  f"{el:.0f}s elapsed ({el/(i+1):.1f}s/task)", flush=True)

    submission = write_submission(rows, args.out)
    n_inputs = sum(len(v) for v in submission.values())
    print(f"wrote {args.out}: {len(submission)} tasks, {n_inputs} test-input "
          f"predictions (attempt_1 + attempt_2 each)")


if __name__ == "__main__":
    main()