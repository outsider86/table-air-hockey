"""Goal detection tests."""

from __future__ import annotations

import numpy as np

from air_hockey.config import AirHockeyConfig
from air_hockey.env import AirHockeyEnv


def _env() -> AirHockeyEnv:
    return AirHockeyEnv(AirHockeyConfig(friction_coef=0.0))


def test_right_goal_terminates_with_positive_reward():
    env = _env()
    cfg = env.cfg
    env.puck_pos[:] = [cfg.table_length / 2 - cfg.puck_radius * 0.5, 0.0]
    env.puck_vel[:] = [1.0, 0.0]
    res = env.step(np.zeros((2, 2)))
    assert res.terminated
    assert res.reward == 1.0
    assert res.info["right_goal"]


def test_left_goal_terminates_with_negative_reward():
    env = _env()
    cfg = env.cfg
    env.puck_pos[:] = [-cfg.table_length / 2 + cfg.puck_radius * 0.5, 0.0]
    env.puck_vel[:] = [-1.0, 0.0]
    res = env.step(np.zeros((2, 2)))
    assert res.terminated
    assert res.reward == -1.0
    assert res.info["left_goal"]


def test_grazing_side_outside_goal_is_not_a_goal():
    env = _env()
    cfg = env.cfg
    # Just past the side wall but well outside the goal opening.
    env.puck_pos[:] = [cfg.table_length / 2 - cfg.puck_radius * 0.5, cfg.goal_width]
    env.puck_vel[:] = [1.0, 0.0]
    res = env.step(np.zeros((2, 2)))
    assert not res.terminated
    assert not res.info["right_goal"]
