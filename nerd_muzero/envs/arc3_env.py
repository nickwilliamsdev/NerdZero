"""ARC-AGI-3 environment wiring: Gymnasium-compatible wrapper for the
interactive ARC-AGI-3 games.

ARC-3 is fundamentally different from the puzzle tasks this repo has been
training on: the agent plays a game, receives actions and reward feedback,
and must infer rules through interaction. The official environment is the
`arcagi3` package from the ARC Prize GitHub org (not on PyPI as of
2026-12-21 — see docs/ARC3_WIRING.md).

This module provides:
  * ARC3GameEnv — gym.Env wrapping the official client when installed.
  * MockARC3Backend — an offline stand-in with the same interface so the
    training/MCTS/eval plumbing can be exercised without network or the
    real package.
  * make_arc3_env(...) — factory that picks client vs mock automatically.

The upstream API surface below marked UNVERIFIED follows the documented
ARC-AGI-3 interaction pattern (gym-style reset/step, discrete actions with
a special submit action, reward on level completion). Re-verify against the
real package before trusting reward semantics.
"""
from __future__ import annotations

import numpy as np
from typing import Any, Dict, Optional, Tuple

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:  # pragma: no cover - gymnasium is in requirements
    gym = None
    spaces = None

try:
    import arcagi3 as _arcagi3  # type: ignore[import-not-found]  # official package, installed from source
    HAS_ARC3 = True
except ImportError:
    _arcagi3 = None
    HAS_ARC3 = False

if not HAS_ARC3:
    _arcagi3 = None  # type: ignore[assignment]  # optional dep absent; client branch is guarded by HAS_ARC3


# Action protocol (UNVERIFIED against the real package — see module docstring).
ACTION_RESET = -1   # ask the environment to start/restart a level
ACTION_SUBMIT = -2  # submit the current grid/state as the answer


class MockARC3Backend:
    """Offline stand-in for the ARC-AGI-3 client.

    Implements a tiny grid game so the full episode loop works without the
    real servers: the agent sees an input grid and must predict the output
    grid implied by a fixed rule (colour inversion on a mask). Reward is 1
    on exact match, 0 otherwise; the episode ends on submit or timeout.
    """

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.grid = np.zeros((1, 1), dtype=np.int32)
        self.target = np.zeros((1, 1), dtype=np.int32)
        self.step_count = 0
        self.max_steps = 50

    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        # A 6x6 grid, target = input with the masked cells recoloured 9.
        self.grid = self.rng.integers(0, 5, size=(6, 6)).astype(np.int32)
        mask = self.rng.random((6, 6)) < 0.3
        self.target = self.grid.copy()
        self.target[mask] = 9
        self.step_count = 0
        obs = self.grid.astype(np.int32)
        return obs, {"rule": "invert-mask", "mask_frac": float(mask.mean())}

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self.step_count += 1
        terminated = False
        truncated = self.step_count >= self.max_steps
        reward = 0.0
        if action == ACTION_SUBMIT:
            exact = np.array_equal(self.grid, self.target)
            reward = 1.0 if exact else 0.0
            terminated = True
        obs = self.grid.astype(np.int32)
        return obs, reward, terminated, truncated, {"submitted": action == ACTION_SUBMIT}


class ARC3GameEnv:
    """Gymnasium-compatible ARC-AGI-3 game environment.

    Uses the official `arcagi3` client when importable; otherwise falls
    back to MockARC3Backend (with a loud warning) so downstream code paths
    remain testable offline.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, game_id: Optional[str] = None,
                 backend: Optional[Any] = None,
                 seed: Optional[int] = None,
                 allow_mock: bool = True):
        if backend is not None:
            self.backend = backend
            self.mode = "injected"
        elif HAS_ARC3 and game_id is not None:
            # UNVERIFIED: exact client constructor kwargs; adjust when the
            # real package is installed (see docs/ARC3_WIRING.md TODO #2).
            self.backend = _arcagi3.Client(game_id=game_id, seed=seed)  # type: ignore[union-attr]
            self.mode = "client"
        elif allow_mock:
            if not HAS_ARC3:
                print("WARNING: arcagi3 package not installed — using "
                      "MockARC3Backend (offline stand-in).")
            self.backend = MockARC3Backend(seed=seed or 0)
            self.mode = "mock"
        else:
            raise RuntimeError(
                "arcagi3 package not available and allow_mock=False")

        # Observation: 30x30 padded grid of colours 0-9 (matches the
        # puzzle pipeline's substrate limits).
        if spaces is not None:
            self.observation_space = spaces.Box(
                low=0, high=9, shape=(30, 30), dtype=np.int32)
            # UNVERIFIED: real action space may be MultiDiscrete or larger.
            self.action_space = spaces.Discrete(256)
        else:
            self.observation_space = None
            self.action_space = None

    def reset(self, seed: Optional[int] = None,
              options: Optional[Dict[str, Any]] = None
              ) -> Tuple[np.ndarray, Dict[str, Any]]:
        obs, info = self.backend.reset(seed=seed)
        return self._pad(obs), info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.backend.step(action)
        return self._pad(obs), float(reward), terminated, truncated, info

    @staticmethod
    def _pad(obs: np.ndarray) -> np.ndarray:
        out = np.zeros((30, 30), dtype=np.int32)
        h, w = obs.shape[-2:]
        out[:h, :w] = obs.reshape(h, w)
        return out

    def render(self):
        if hasattr(self.backend, "grid"):
            print(self.backend.grid)


def make_arc3_env(game_id: Optional[str] = None, seed: Optional[int] = None,
                  allow_mock: bool = True) -> ARC3GameEnv:
    """Factory: official client when available, mock otherwise."""
    return ARC3GameEnv(game_id=game_id, seed=seed, allow_mock=allow_mock)