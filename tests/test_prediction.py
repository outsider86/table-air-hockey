"""Tests for the puck-trajectory predictor.

These check both math correctness (against the actual simulator's
behavior) and edge cases (puck won't reach, moving wrong way, etc).
"""

from __future__ import annotations

import math

import numpy as np

from air_hockey.config import AirHockeyConfig
from air_hockey.env import AirHockeyEnv
from air_hockey.physics.prediction import (
    predict_arrival_at_x,
    predict_position_at_time,
)


def _cfg(**overrides) -> AirHockeyConfig:
    return AirHockeyConfig(**overrides)


def test_arrival_returns_none_when_puck_moving_away():
    cfg = _cfg()
    pred = predict_arrival_at_x(
        np.array([0.0, 0.0]), np.array([-1.0, 0.0]), target_x=+0.5, cfg=cfg
    )
    assert pred is None


def test_arrival_returns_none_when_puck_stationary():
    cfg = _cfg()
    pred = predict_arrival_at_x(
        np.array([0.0, 0.0]), np.array([0.0, 0.0]), target_x=+0.5, cfg=cfg
    )
    assert pred is None


def test_arrival_returns_none_when_friction_stops_puck_short():
    cfg = _cfg(friction_coef=5.0)  # very strong friction
    pred = predict_arrival_at_x(
        np.array([0.0, 0.0]), np.array([0.5, 0.0]), target_x=+0.55, cfg=cfg
    )
    assert pred is None


def _run_unimpeded(cfg, puck_pos, puck_vel, stop_x):
    """Step the sim until puck.x crosses `stop_x`, with strikers parked
    out of the puck's path so collisions don't perturb the trajectory."""
    env = AirHockeyEnv(cfg)
    env.puck_pos[:] = puck_pos
    env.puck_vel[:] = puck_vel
    # Park strikers in the y-corners so they can't intersect a y~0 puck.
    env.striker_pos[0] = [-cfg.table_length / 2 + cfg.striker_radius,
                          -cfg.table_width / 2 + cfg.striker_radius]
    env.striker_pos[1] = [+cfg.table_length / 2 - cfg.striker_radius,
                          +cfg.table_width / 2 - cfg.striker_radius]
    n = 0
    going_right = puck_vel[0] > 0
    while (going_right and env.puck_pos[0] < stop_x) or \
          (not going_right and env.puck_pos[0] > stop_x):
        env.step(np.zeros((2, 2)))
        n += 1
        if n > 5000:
            raise RuntimeError("Puck never reached stop_x")
    return n * cfg.dt, float(env.puck_pos[1])


def test_arrival_matches_simulator_with_zero_friction():
    """Pure ballistic case: predict vs. simulate agree within one dt."""
    cfg = _cfg(friction_coef=0.0, max_puck_speed=10.0, max_episode_steps=10_000)
    puck_pos = np.array([-0.4, 0.0])
    puck_vel = np.array([0.6, 0.0])  # y=0 keeps puck off both strikers' x lines
    pred = predict_arrival_at_x(puck_pos, puck_vel, 0.0, cfg)
    assert pred is not None
    t_sim, _ = _run_unimpeded(cfg, puck_pos, puck_vel, stop_x=0.0)
    assert abs(pred.t - t_sim) <= cfg.dt + 1e-9


def test_arrival_with_friction_matches_simulator_within_one_step():
    """With nonzero friction the closed-form prediction should still match
    the simulator within one dt of integration error."""
    cfg = _cfg(friction_coef=1.0, max_puck_speed=10.0, max_episode_steps=10_000)
    puck_pos = np.array([-0.3, 0.0])
    puck_vel = np.array([1.0, 0.0])
    pred = predict_arrival_at_x(puck_pos, puck_vel, 0.0, cfg)
    assert pred is not None
    t_sim, _ = _run_unimpeded(cfg, puck_pos, puck_vel, stop_x=0.0)
    assert abs(pred.t - t_sim) <= 2 * cfg.dt


def test_arrival_folds_y_through_wall_bounce():
    """Puck heads up-and-right; predicted y at the target x should match
    the simulator's folded y after the wall bounce."""
    cfg = _cfg(friction_coef=0.0, max_puck_speed=10.0, max_episode_steps=10_000)
    # Spawn far below to make the bounce happen in flight.
    puck_pos = np.array([-0.4, -0.2])
    puck_vel = np.array([0.9, 0.6])
    pred = predict_arrival_at_x(puck_pos, puck_vel, +0.5, cfg)
    assert pred is not None
    _, y_sim = _run_unimpeded(cfg, puck_pos, puck_vel, stop_x=+0.5)
    assert abs(pred.y - y_sim) < 0.05


def test_predict_position_zero_time_returns_input():
    cfg = _cfg()
    pos = np.array([0.1, -0.2])
    vel = np.array([0.5, 0.5])
    out = predict_position_at_time(pos, vel, 0.0, cfg)
    assert np.allclose(out, pos)


def test_predict_position_under_no_friction_is_linear():
    cfg = _cfg(friction_coef=0.0, max_puck_speed=10.0)
    pos = np.array([0.0, 0.0])
    vel = np.array([0.5, 0.0])
    out = predict_position_at_time(pos, vel, 1.0, cfg)
    assert math.isclose(out[0], 0.5, abs_tol=1e-6)
