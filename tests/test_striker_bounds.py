"""Striker forward-limit (`striker_forward_limit_x`) tests.

Each striker is clamped to its own half AND must stay back from the
centerline by at least `striker_forward_limit_x`. This carves out a
neutral strip 2 * striker_forward_limit_x wide in the middle that neither
mallet can enter.
"""

from __future__ import annotations

import numpy as np

from air_hockey.config import AirHockeyConfig
from air_hockey.env import AirHockeyEnv


def test_striker_cannot_cross_forward_limit_with_full_thrust():
    """Player 0 commands +x at full speed for many steps: it should stop
    at exactly x = -striker_forward_limit_x and never overshoot it."""
    cfg = AirHockeyConfig(striker_forward_limit_x=0.10, max_striker_speed=2.0)
    env = AirHockeyEnv(cfg)
    action = np.zeros((2, 2))
    action[0, 0] = +cfg.max_striker_speed  # player_0 pushes right at max speed
    action[1, 0] = -cfg.max_striker_speed  # player_1 pushes left at max speed
    for _ in range(300):
        res = env.step(action)
        # If the puck reaches a goal the env auto-resets; ignore those frames.
        if res.terminated or res.truncated:
            break
    assert env.striker_pos[0, 0] <= -cfg.striker_forward_limit_x + 1e-9
    assert env.striker_pos[1, 0] >= +cfg.striker_forward_limit_x - 1e-9


def test_default_forward_limit_carves_no_mallet_strip():
    """With default config there's a forward-limit strip; the two
    strikers can't get within 2 * limit of each other on the x axis."""
    cfg = AirHockeyConfig()
    assert cfg.striker_forward_limit_x > cfg.striker_radius
    env = AirHockeyEnv(cfg)
    # Drive both strikers toward the centerline.
    action = np.zeros((2, 2))
    action[0, 0] = +cfg.max_striker_speed
    action[1, 0] = -cfg.max_striker_speed
    for _ in range(200):
        res = env.step(action)
        if res.terminated or res.truncated:
            break
    gap = env.striker_pos[1, 0] - env.striker_pos[0, 0]
    assert gap >= 2 * cfg.striker_forward_limit_x - 1e-9


def test_random_spawn_respects_forward_limit():
    """Randomized striker spawn must lie inside each side's half AND
    behind the forward-limit line."""
    cfg = AirHockeyConfig(
        striker_forward_limit_x=0.15,
        randomize_striker_position=True,
    )
    env = AirHockeyEnv(cfg)
    for seed in range(40):
        env._rng = np.random.default_rng(seed)
        env.reset()
        assert env.striker_pos[0, 0] <= -cfg.striker_forward_limit_x + 1e-9
        assert env.striker_pos[1, 0] >= +cfg.striker_forward_limit_x - 1e-9


def test_legacy_behavior_when_limit_equals_striker_radius():
    """Setting striker_forward_limit_x = striker_radius recovers the old
    'striker just touches the centerline' rule."""
    cfg = AirHockeyConfig(striker_forward_limit_x=AirHockeyConfig.striker_radius)
    env = AirHockeyEnv(cfg)
    action = np.zeros((2, 2))
    action[0, 0] = +cfg.max_striker_speed
    for _ in range(100):
        env.step(action)
    # Player 0 should reach -striker_radius (just touching the centerline).
    assert env.striker_pos[0, 0] <= -cfg.striker_radius + 1e-9
    assert env.striker_pos[0, 0] >= -cfg.striker_radius - 1e-9


def test_heuristic_x_max_matches_integrator_clamp():
    """The heuristic's x_max must mirror the integrator's forward clamp so
    the controller never aims for an unreachable target."""
    from air_hockey.policies import HeuristicPolicy
    cfg = AirHockeyConfig(striker_forward_limit_x=0.18)
    pol_left = HeuristicPolicy(player_id=0, cfg=cfg)
    pol_right = HeuristicPolicy(player_id=1, cfg=cfg)
    assert pol_left.x_max == -0.18
    assert pol_right.x_min == +0.18
