# ARC-AGI-3 experiment wiring (2026-12-21)

## Why this is different from everything before it

Every result in this repo (all-120, cross-version, MCTS) is **puzzle
solving**: given example input/output grids, predict one output grid in a
single shot after a short gradient adaptation. The ARC Prize 2026
competition is **ARC-AGI-3**, where a model must *play interactive games*:
it receives an action space and a game state, submits actions, gets reward
feedback, and must infer game rules from interaction over an episode.

Key facts established while wiring this (2026-12-21):

- `arckit` (v1.0.1, the version in `.venv`) ships **no ARC-3 data**. Its
  `get_data_json` supports only: `arcagi2`/`latest`, `arcagi`/`arcagi1`,
  `kaggle2025`, `kaggle2024`, `arc` (2019). Confirmed in
  `.venv/.../arckit/data.py:238-256`.
- No `arc-agi-gym` / `arcagi3` package exists on PyPI (checked with
  `pip index versions` and the PyPI JSON API). The official environment is
  distributed from the ARC Prize GitHub org (`arcagi3-public` repo) and is
  installed from source.
- GitHub API calls from this host were blocked/timing out during wiring, so
  the exact upstream API surface could not be pinned down. The wrapper below
  follows the documented ARC-AGI-3 interaction pattern (gym.Env with
  `reset()`/`step()`, actions including a special `ACTION_SUBMIT`, reward
  on level completion) and marks every upstream-dependent call as
  UNVERIFIED against the real package.

## What was wired

1. `nerd_muzero/envs/arc3_env.py` — a Gymnasium-compatible
   `ARC3GameEnv` that:
   - prefers the official `arcagi3` package when installed (client mode:
     talks to the ARC Prize game servers);
   - falls back to a **local mock backend** (`MockARC3Backend`) implementing
     the same interface so the full training loop, MCTS driver, and eval
     harnesses can be exercised offline today;
   - exposes the puzzle-solving phenotype pipeline (the thing this repo has
     actually built) as an *inner-loop solver* the agent can call, which is
     the research hypothesis: our grid-reasoning engine as a game-playing
     policy's perception/reasoning module.

2. `experiments/arc3_wiring_check.py` — smoke test: env creation, reset,
   step, reward path, and one phenotype solve per observation. Passes with
   the mock backend; skips the client-mode tests when `arcagi3` is absent.

3. This doc + a `TODO` list below for the parts that need the real package.

## How the existing pipeline maps onto ARC-3

| Existing component | ARC-3 role |
|---|---|
| `train_cppn_arc.py` phenotype (CPPN -> weight net -> Adam adapt -> predict grid) | per-observation grid-reasoning module: state -> inferred action semantics |
| `train_cppn_mcts.py` (genome = state, mutation = action, evaluator = model) | direct analogue of game policy search: the MCTS *is* the policy learner over game action sequences |
| all-120 / cross-version harnesses | replace with per-game episode scoring (reward per level, games never seen in training) |
| `nerd_muzero/mcts/search.py` (MuZero model-based search) | the intended ARC-3 planner once a learned dynamics model of the game exists |

## TODO (blocked on the real arc-agi3 package)

1. Install the official package from the ARC Prize GitHub repo once GitHub
   access works from this host; pin the commit.
2. Verify `ARC3GameEnv` against the real client: action encoding
   (discrete vs. multi-discrete), `ACTION_RESET`/`ACTION_SUBMIT` constants,
   reward semantics, level progression.
3. Decide the training protocol: RL over games (reward-driven) vs. the
   current meta-learned adaptation (needs a reward-to-loss bridge).
4. Baselines: random policy, LLM-in-context (vLLM already resident), and
   the CPPN phenotype as a pure grid-reasoner.