"""Ring-buffer history tests."""

from __future__ import annotations

import numpy as np

from air_hockey.config import AirHockeyConfig
from air_hockey.env import AirHockeyEnv
from air_hockey.history import History


def test_history_chronology_with_moving_puck():
    cfg = AirHockeyConfig(history_len=32, friction_coef=0.0, max_episode_steps=10_000)
    env = AirHockeyEnv(cfg)
    env.puck_vel[:] = [0.1, 0.0]

    for _ in range(20):
        env.step(np.zeros((2, 2)))

    hist = env.history.get_last_k(10)
    assert hist["puck_pos"].shape == (10, 2)
    # Strictly non-decreasing x (no wall hits yet).
    diffs = np.diff(hist["puck_pos"][:, 0])
    assert (diffs >= -1e-9).all()


def test_history_resets_per_episode():
    cfg = AirHockeyConfig(
        history_len=16,
        friction_coef=0.0,
        puck_init_mode="center",
        puck_init_radius=0.0,  # force spawn at origin
    )
    env = AirHockeyEnv(cfg)
    # Trigger an instant right-goal.
    env.puck_pos[:] = [cfg.table_length / 2 - cfg.puck_radius * 0.5, 0.0]
    env.puck_vel[:] = [1.0, 0.0]

    res = env.step(np.zeros((2, 2)))
    assert res.terminated

    # After reset, history index is back to 1 (just the spawn frame) and
    # the most recent entry is at the origin.
    hist = env.history.get_last_k(1)
    assert np.allclose(hist["puck_pos"][0], np.zeros(2), atol=1e-6)


def test_history_raw_buffer_round_trip():
    h = History(history_len=4)
    for i in range(6):
        h.write(np.array([float(i), 0.0]), np.zeros((2, 2)))
    last3 = h.get_last_k(3)["puck_pos"][:, 0]
    # Most recent 3 writes had x = 3, 4, 5 in chronological order.
    assert np.allclose(last3, [3.0, 4.0, 5.0])
