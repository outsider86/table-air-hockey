"""Striker-puck collision tests (numpy single-env)."""

from __future__ import annotations

import math

import numpy as np

from air_hockey.config import AirHockeyConfig
from air_hockey.env import AirHockeyEnv
from air_hockey.physics.collision import resolve_striker_puck_collision


def _cfg(**overrides) -> AirHockeyConfig:
    base = dict(friction_coef=0.0, collision_mode="direct_transfer", max_striker_speed=2.0)
    base.update(overrides)
    return AirHockeyConfig(**base)


def test_elastic_doubles_stationary_pucks_speed_via_moving_striker():
    """e=1, stationary puck, striker moves at +1 m/s along contact normal:
    puck takes 2 * 1.0 = +2.0 m/s. Slap-shot amplification."""
    cfg = _cfg()
    env = AirHockeyEnv(cfg)

    contact_dist = cfg.puck_radius + cfg.striker_radius
    eps = 1e-3
    env.striker_pos[0] = [-0.1, 0.0]
    env.striker_pos[1] = [0.4, 0.0]
    env.puck_pos[:] = [-0.1 + contact_dist - eps, 0.0]
    env.puck_vel[:] = 0.0

    action = np.zeros((2, 2))
    action[0, 0] = 1.0
    res = env.step(action)

    assert math.isclose(res.obs["puck_vel"][0], 2.0, rel_tol=1e-4)
    assert abs(res.obs["puck_vel"][1]) < 1e-6


def test_elastic_stationary_striker_reflects_incoming_puck():
    """e=1, stationary striker, puck arrives at -1 m/s normal: bounces to +1."""
    cfg = _cfg()
    contact_dist = cfg.puck_radius + cfg.striker_radius
    sep = contact_dist - 1e-3

    puck_pos = np.array([sep, 0.0])
    puck_vel = np.array([-1.0, 0.0])
    striker_pos = np.zeros((2, 2))
    striker_pos[1, 0] = 5.0
    striker_vel = np.zeros((2, 2))

    resolve_striker_puck_collision(puck_pos, puck_vel, striker_pos, striker_vel, cfg)
    assert math.isclose(puck_vel[0], 1.0, rel_tol=1e-4)


def test_elastic_glancing_45deg_collision_preserves_tangential():
    """45 degree contact: striker at origin moving +x, puck centered at
    (sep/sqrt2, sep/sqrt2). Normal is (1, 1)/sqrt2; striker normal velocity
    is cos(45)=sqrt(1/2); puck gains 2 * cos(45) in normal direction.
    Tangential = 0 stays 0; speed = sqrt(2)."""
    cfg = _cfg()
    contact_dist = cfg.puck_radius + cfg.striker_radius
    sep = contact_dist - 1e-3
    inv_root2 = 1.0 / math.sqrt(2.0)

    puck_pos = np.array([sep * inv_root2, sep * inv_root2])
    puck_vel = np.array([0.0, 0.0])
    striker_pos = np.zeros((2, 2))
    striker_pos[1, 0] = 5.0
    striker_vel = np.array([[1.0, 0.0], [0.0, 0.0]])

    resolve_striker_puck_collision(puck_pos, puck_vel, striker_pos, striker_vel, cfg)
    assert puck_vel[0] > 0.0 and puck_vel[1] > 0.0
    assert math.isclose(math.hypot(*puck_vel), math.sqrt(2.0), rel_tol=1e-4)


def test_elastic_head_on_preserves_tangential_velocity():
    """Head-on +x hit: normal velocity reflects, +y velocity untouched."""
    cfg = _cfg()
    contact_dist = cfg.puck_radius + cfg.striker_radius
    sep = contact_dist - 1e-3

    puck_pos = np.array([-0.1 + sep, 0.0])
    puck_vel = np.array([0.0, 0.5])  # purely tangential
    striker_pos = np.array([[-0.1, 0.0], [5.0, 0.0]])
    striker_vel = np.array([[1.0, 0.0], [0.0, 0.0]])

    resolve_striker_puck_collision(puck_pos, puck_vel, striker_pos, striker_vel, cfg)
    assert math.isclose(puck_vel[0], 2.0, rel_tol=1e-4)
    assert math.isclose(puck_vel[1], 0.5, rel_tol=1e-4)


def test_approaching_only_guard_skips_separating_bodies():
    """Bodies overlap but already separating: do nothing.

    Without the guard, the formula would re-flip the velocity and cause
    "phantom" energy injection.
    """
    cfg = _cfg()
    contact_dist = cfg.puck_radius + cfg.striker_radius
    sep = contact_dist - 1e-3

    puck_pos = np.array([sep, 0.0])
    puck_vel = np.array([1.0, 0.0])  # already moving AWAY
    striker_pos = np.array([[0.0, 0.0], [5.0, 0.0]])
    striker_vel = np.zeros((2, 2))

    pos_before = puck_pos.copy()
    vel_before = puck_vel.copy()
    resolve_striker_puck_collision(puck_pos, puck_vel, striker_pos, striker_vel, cfg)

    # Position is corrected out of overlap, but velocity stays.
    assert puck_pos[0] >= contact_dist - 1e-9
    assert np.allclose(puck_vel, vel_before)


def test_no_overlap_means_no_change():
    """Bodies clearly apart: collision is a no-op."""
    cfg = _cfg()
    puck_pos = np.array([0.5, 0.0])
    puck_vel = np.array([0.7, 0.1])
    striker_pos = np.array([[0.0, 0.0], [5.0, 0.0]])
    striker_vel = np.zeros((2, 2))

    pos_before = puck_pos.copy()
    vel_before = puck_vel.copy()
    resolve_striker_puck_collision(puck_pos, puck_vel, striker_pos, striker_vel, cfg)
    assert np.allclose(puck_pos, pos_before)
    assert np.allclose(puck_vel, vel_before)


def test_normal_impulse_collision_pushes_puck_forward():
    cfg = AirHockeyConfig(
        friction_coef=0.0, collision_mode="normal_impulse", max_striker_speed=2.0
    )
    env = AirHockeyEnv(cfg)
    contact_dist = cfg.puck_radius + cfg.striker_radius
    eps = 1e-3

    env.striker_pos[0] = [-0.1, 0.0]
    env.striker_pos[1] = [0.4, 0.0]
    env.puck_pos[:] = [-0.1 + contact_dist - eps, 0.0]
    env.puck_vel[:] = 0.0

    action = np.zeros((2, 2))
    action[0, 0] = 1.0
    res = env.step(action)
    assert res.obs["puck_vel"][0] > 0.0
