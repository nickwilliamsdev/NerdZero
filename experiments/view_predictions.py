#!/usr/bin/env python
"""View predicted vs target grids from a challenge-protocol evaluation run.

Reads the .npz files written by eval_h96_challenge_all120.py
(--save-predictions DIR) and prints each task's predicted and target grids
side by side, with mismatched cells marked, plus an exact-match / cell-accuracy
header per task.

Usage:
    # newest run, list tasks
    .venv/bin/python experiments/view_predictions.py

    # list all tasks in a dir (no grids)
    .venv/bin/python experiments/view_predictions.py --dir results/h96_preds20/h96-final_arcagi2 --list

    # show one task's grids
    .venv/bin/python experiments/view_predictions.py --task 0934a4d8

    # show only tasks that are NOT an exact match (the interesting failures)
    .venv/bin/python experiments/view_predictions.py --only-mismatches

    # show the N worst (lowest cell accuracy) tasks
    .venv/bin/python experiments/view_predictions.py --worst 5

    # colorize the grids in a terminal that supports ANSI (default on if tty)
    .venv/bin/python experiments/view_predictions.py --task 0934a4d8 --color
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np

# ANSI 256-color background per ARC colour id (0-9).  Chosen for contrast.
ANSI_BG = {
    0: 0,    # black
    1: 21,   # blue
    2: 28,   # green
    3: 20,   # red
    4: 226,  # yellow
    5: 93,   # magenta
    6: 51,   # cyan
    7: 255,  # grey
    8: 208,  # orange
    9: 200,  # pink
}


def discover_dirs(root: str) -> list[str]:
    """Find all */*.npz prediction dirs under root (or root itself if it has npz)."""
    if glob.glob(os.path.join(root, "*.npz")):
        return [root]
    dirs = []
    for d in sorted(glob.glob(os.path.join(root, "*"))):
        if os.path.isdir(d) and glob.glob(os.path.join(d, "*.npz")):
            dirs.append(d)
    return dirs


def newest_dir(root: str) -> str | None:
    dirs = discover_dirs(root)
    if not dirs:
        return None
    return max(dirs, key=lambda d: os.path.getmtime(d))


def load_task(path: str) -> dict:
    d = np.load(path)
    return {
        "task": os.path.basename(path).replace(".npz", ""),
        "pred": d["pred"].astype(int),
        "target": d["target"].astype(int),
    }


def cell_acc(pred: np.ndarray, target: np.ndarray) -> float:
    h = min(pred.shape[0], target.shape[0])
    w = min(pred.shape[1], target.shape[1])
    return float((pred[:h, :w] == target[:h, :w]).mean())


def exact_match(pred: np.ndarray, target: np.ndarray) -> bool:
    h = min(pred.shape[0], target.shape[0])
    w = min(pred.shape[1], target.shape[1])
    return bool((pred[:h, :w] == target[:h, :w]).all())


def render_grid(grid: np.ndarray, mask: np.ndarray | None = None,
                color: bool = False) -> str:
    """Render a grid as rows of space-separated colour digits.
    mask: optional bool array same shape; True where pred != target (mismatch).
    With color, mismatched cells get a red background; exact cells keep colour."""
    lines = []
    h, w = grid.shape
    for r in range(h):
        cells = []
        for c in range(w):
            v = int(grid[r, c])
            is_mm = mask is not None and r < mask.shape[0] and c < mask.shape[1] and mask[r, c]
            if color:
                bg = ANSI_BG.get(v, 7)
                if is_mm:
                    cells.append(f"\033[48;5;196;30m {v} \033[0m")  # red bg
                else:
                    fg = 0 if bg in (0, 21, 20, 93, 226, 51, 208, 200) else 15
                    cells.append(f"\033[48;5;{bg};38;5;{fg}m {v} \033[0m")
            else:
                cells.append(f"{v}" + ("*" if is_mm else " "))
        lines.append("".join(cells))
    return "\n".join(lines)


def print_task(t: dict, color: bool = False, show_mask: bool = True) -> None:
    pred, target = t["pred"], t["target"]
    h = min(pred.shape[0], target.shape[0])
    w = min(pred.shape[1], target.shape[1])
    acc = cell_acc(pred, target)
    em = exact_match(pred, target)
    mask = (pred[:h, :w] != target[:h, :w]) if show_mask else None

    status = "EXACT MATCH" if em else f"MISMATCH (cell acc {acc:.4f})"
    print(f"\n=== task {t['task']}  [{status}]  shape {h}x{w} ===")
    print("PREDICTED" + ("   (* / red = cell differs from target)" if show_mask else ""))
    print(render_grid(pred[:h, :w], mask, color))
    print("TARGET")
    print(render_grid(target[:h, :w]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=str, default=None,
                    help="prediction dir (one with *.npz).  Default: newest under --root")
    ap.add_argument("--root", type=str, default="results",
                    help="root to search for prediction dirs when --dir is unset")
    ap.add_argument("--task", type=str, default=None,
                    help="show only this task id (prefix match ok)")
    ap.add_argument("--list", action="store_true", help="list tasks, do not print grids")
    ap.add_argument("--only-mismatches", action="store_true",
                    help="show only tasks that are NOT an exact match")
    ap.add_argument("--only-exact", action="store_true",
                    help="show only tasks that ARE an exact match")
    ap.add_argument("--worst", type=int, default=0,
                    help="show only the N tasks with lowest cell accuracy")
    ap.add_argument("--color", action="store_true", help="ANSI colorize grids")
    ap.add_argument("--no-mask", action="store_true",
                    help="do not mark mismatched cells")
    args = ap.parse_args()

    if not args.color and sys.stdout.isatty():
        args.color = True  # default color on in a real terminal

    # Resolve the prediction dir.
    d = args.dir
    if d is None:
        d = newest_dir(args.root)
        if d is None:
            print(f"no prediction dirs found under {args.root}/", file=sys.stderr)
            return 1
        print(f"(auto-selected newest dir: {d})")
    if not os.path.isdir(d):
        print(f"not a directory: {d}", file=sys.stderr)
        return 1

    npzs = sorted(glob.glob(os.path.join(d, "*.npz")))
    if not npzs:
        print(f"no .npz files in {d}", file=sys.stderr)
        return 1

    tasks = [load_task(p) for p in npzs]

    # Filtering.
    if args.task:
        tasks = [t for t in tasks if t["task"].startswith(args.task)]
        if not tasks:
            print(f"no task matching {args.task!r} in {d}", file=sys.stderr)
            return 1
    if args.only_mismatches:
        tasks = [t for t in tasks if not exact_match(t["pred"], t["target"])]
    if args.only_exact:
        tasks = [t for t in tasks if exact_match(t["pred"], t["target"])]
    if args.worst:
        tasks = sorted(tasks, key=lambda t: cell_acc(t["pred"], t["target"]))[:args.worst]

    if not tasks:
        print("no tasks match the filters.", file=sys.stderr)
        return 1

    if args.list:
        n_exact = sum(exact_match(t["pred"], t["target"]) for t in tasks)
        print(f"{len(tasks)} tasks in {d}  ({n_exact} exact match, "
              f"{len(tasks)-n_exact} mismatched)")
        for t in tasks:
            em = exact_match(t["pred"], t["target"])
            acc = cell_acc(t["pred"], t["target"])
            print(f"  {t['task']}  {'EXACT' if em else f'acc={acc:.4f}'}")
        return 0

    for t in tasks:
        print_task(t, color=args.color, show_mask=not args.no_mask)

    # Summary.
    n_exact = sum(exact_match(t["pred"], t["target"]) for t in tasks)
    print(f"\n--- {n_exact}/{len(tasks)} exact match "
          f"({100.0*n_exact/len(tasks):.1f}%) ---")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())