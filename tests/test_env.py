"""Single-env simulator integration tests."""

from __future__ import annotations

import numpy as np

from air_hockey.config import AirHockeyConfig
from air_hockey.env import AirHockeyEnv


def test_step_no_nans_under_random_actions():
    env = AirHockeyEnv(AirHockeyConfig(seed=0))
    rng = np.random.default_rng(0)
    for _ in range(100):
        action = rng.uniform(-env.cfg.max_striker_speed, env.cfg.max_striker_speed, size=(2, 2))
        res = env.step(action)
        for k, v in res.obs.items():
            assert np.isfinite(v).all(), f"NaN/inf in {k}"


def test_action_shape_rejected():
    env = AirHockeyEnv(AirHockeyConfig())
    try:
        env.step(np.zeros(2))
    except ValueError:
        return
    raise AssertionError("Expected ValueError for wrong action shape")


def test_puck_spawn_inside_center_disk():
    cfg = AirHockeyConfig(puck_init_mode="center", puck_init_radius=0.15)
    env = AirHockeyEnv(cfg)
    for seed in range(50):
        env._rng = np.random.default_rng(seed)
        obs = env.reset()
        r = float(np.linalg.norm(obs["puck_pos"]))
        assert r <= cfg.puck_init_radius + 1e-6


def test_own_half_spawn_stays_left():
    cfg = AirHockeyConfig(puck_init_mode="own_half")
    env = AirHockeyEnv(cfg)
    for seed in range(20):
        env._rng = np.random.default_rng(seed)
        obs = env.reset()
        assert obs["puck_pos"][0] < 0.0


def test_truncation_at_step_cap():
    cfg = AirHockeyConfig(max_episode_steps=3)
    env = AirHockeyEnv(cfg)
    # Just sit still — should hit truncation at step 3.
    for _ in range(2):
        res = env.step(np.zeros((2, 2)))
        assert not res.truncated
    res = env.step(np.zeros((2, 2)))
    assert res.truncated


def test_obs_arrays_are_copies_not_views():
    """Callers shouldn't be able to mutate the env's internal state via obs."""
    env = AirHockeyEnv(AirHockeyConfig())
    obs = env.get_obs()
    obs["puck_pos"][0] = 999.0
    fresh = env.get_obs()
    assert fresh["puck_pos"][0] != 999.0
