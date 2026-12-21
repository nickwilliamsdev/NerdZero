"""Smoke test for the ARC-AGI-3 wiring (docs/ARC3_WIRING.md).

Exercises the env loop with the offline mock backend; client-mode checks
are skipped unless the official `arcagi3` package is installed.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nerd_muzero.envs.arc3_env import (  # noqa: E402
    ARC3GameEnv, HAS_ARC3, MockARC3Backend, make_arc3_env, ACTION_SUBMIT,
)


def test_mock_backend_episode():
    env = ARC3GameEnv(backend=MockARC3Backend(seed=42))
    obs, info = env.reset(seed=1)
    assert obs.shape == (30, 30), obs.shape
    assert obs[:6, :6].max() <= 9
    # A few no-op steps, then submit.
    total_r = 0.0
    for _ in range(3):
        obs, r, term, trunc, info = env.step(0)
        total_r += r
        assert not term and not trunc
    obs, r, term, trunc, info = env.step(ACTION_SUBMIT)
    assert term, "submit should terminate the episode"
    assert r in (0.0, 1.0)
    assert info["submitted"] is True
    print("mock episode OK: submit reward =", r)


def test_factory_uses_mock_when_no_package():
    env = make_arc3_env(seed=0)
    assert env.mode in ("mock", "client")
    if not HAS_ARC3:
        assert env.mode == "mock"
    print("factory mode =", env.mode)


def test_gymnasium_spaces():
    env = ARC3GameEnv(backend=MockARC3Backend(seed=0))
    assert env.observation_space is not None
    assert env.observation_space.shape == (30, 30)
    print("spaces OK")


def test_client_mode_skipped_without_package():
    if HAS_ARC3:
        print("arcagi3 installed — client-mode verification is TODO #2 in docs/ARC3_WIRING.md")
        return
    try:
        make_arc3_env(game_id="any", allow_mock=False)
    except RuntimeError as e:
        assert "arcagi3" in str(e)
        print("allow_mock=False correctly refuses without the package")
    else:
        raise AssertionError("expected RuntimeError when package absent")


if __name__ == "__main__":
    test_mock_backend_episode()
    test_factory_uses_mock_when_no_package()
    test_gymnasium_spaces()
    test_client_mode_skipped_without_package()
    print("ALL ARC3 WIRING CHECKS PASSED")