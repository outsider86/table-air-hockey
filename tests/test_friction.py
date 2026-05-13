"""Viscous friction model tests."""

from __future__ import annotations

import math

import numpy as np

from air_hockey.config import AirHockeyConfig
from air_hockey.physics.integrator import apply_friction


def test_friction_strictly_decays_speed():
    cfg = AirHockeyConfig(friction_coef=0.5)
    vel = np.array([1.0, 0.0])
    speeds = []
    for _ in range(50):
        vel = apply_friction(vel, cfg)
        speeds.append(float(np.linalg.norm(vel)))
    diffs = np.diff(speeds)
    assert (diffs <= 0).all()
    assert (diffs < 0).any()


def test_friction_matches_closed_form():
    coef = 0.5
    cfg = AirHockeyConfig(friction_coef=coef)
    vel = np.array([2.0, 0.0])
    n = 50
    for _ in range(n):
        vel = apply_friction(vel, cfg)
    expected = 2.0 * (1.0 - coef * cfg.dt) ** n
    assert math.isclose(vel[0], expected, rel_tol=1e-5)


def test_zero_friction_preserves_speed():
    cfg = AirHockeyConfig(friction_coef=0.0)
    vel = np.array([1.0, 0.5])
    for _ in range(20):
        vel = apply_friction(vel, cfg)
    assert math.isclose(vel[0], 1.0, rel_tol=1e-9)
    assert math.isclose(vel[1], 0.5, rel_tol=1e-9)
