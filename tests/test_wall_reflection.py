"""Wall reflection tests."""

from __future__ import annotations

import numpy as np

from air_hockey.config import AirHockeyConfig
from air_hockey.env import AirHockeyEnv


def _env(**overrides) -> AirHockeyEnv:
    base = dict(friction_coef=0.0)
    base.update(overrides)
    return AirHockeyEnv(AirHockeyConfig(**base))


def test_top_wall_reflects_y_velocity():
    env = _env()
    cfg = env.cfg
    env.puck_pos[:] = [0.0, cfg.table_width / 2 - cfg.puck_radius * 0.5]
    env.puck_vel[:] = [0.0, 1.0]
    res = env.step(np.zeros((2, 2)))
    assert res.obs["puck_vel"][1] < 0.0
    assert res.obs["puck_pos"][1] <= cfg.table_width / 2 - cfg.puck_radius + 1e-6


def test_bottom_wall_reflects_y_velocity():
    env = _env()
    cfg = env.cfg
    env.puck_pos[:] = [0.0, -cfg.table_width / 2 + cfg.puck_radius * 0.5]
    env.puck_vel[:] = [0.0, -1.0]
    res = env.step(np.zeros((2, 2)))
    assert res.obs["puck_vel"][1] > 0.0


def test_right_side_wall_reflects_outside_goal_slot():
    env = _env()
    cfg = env.cfg
    env.puck_pos[:] = [cfg.table_length / 2 - cfg.puck_radius * 0.5, cfg.goal_width]
    env.puck_vel[:] = [1.0, 0.0]
    res = env.step(np.zeros((2, 2)))
    assert not res.terminated
    assert res.obs["puck_vel"][0] < 0.0


def test_left_side_wall_reflects_outside_goal_slot():
    env = _env()
    cfg = env.cfg
    env.puck_pos[:] = [-cfg.table_length / 2 + cfg.puck_radius * 0.5, cfg.goal_width]
    env.puck_vel[:] = [-1.0, 0.0]
    res = env.step(np.zeros((2, 2)))
    assert not res.terminated
    assert res.obs["puck_vel"][0] > 0.0
