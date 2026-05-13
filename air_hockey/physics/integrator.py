"""Euler integration, friction, and L2 speed clamps."""

from __future__ import annotations

import numpy as np

from air_hockey.config import AirHockeyConfig


def _clip_by_norm(vec: np.ndarray, max_norm: float, eps: float = 1e-12) -> np.ndarray:
    """Scale `vec` along its last axis so |vec| <= max_norm. Out-of-place."""
    norm = np.linalg.norm(vec, axis=-1, keepdims=True)
    scale = np.minimum(1.0, max_norm / np.maximum(norm, eps))
    return vec * scale


def integrate_striker(
    striker_pos: np.ndarray,
    striker_vel: np.ndarray,
    cfg: AirHockeyConfig,
) -> np.ndarray:
    """Advance striker positions by one tick, then clamp to legal regions.

    Each striker is constrained to its own half-table when
    `cfg.constrain_strikers_to_half_table` is True; otherwise both can roam
    the full x range (still inside the side walls).
    """
    pos = striker_pos + striker_vel * cfg.dt

    half_l = cfg.table_length / 2
    half_w = cfg.table_width / 2
    sr = cfg.striker_radius

    if cfg.constrain_strikers_to_half_table:
        # The forward-limit line replaces the centerline as the "max forward"
        # boundary for each striker. We still enforce that this line lives
        # in front of the back wall (forward_limit_x > -half_l + sr after
        # sign convention) and is at least as restrictive as the centerline
        # (forward_limit_x >= sr); otherwise the config is mis-specified.
        forward = max(cfg.striker_forward_limit_x, sr)
        pos[0, 0] = np.clip(pos[0, 0], -half_l + sr, -forward)
        pos[1, 0] = np.clip(pos[1, 0], +forward, +half_l - sr)
    else:
        pos[:, 0] = np.clip(pos[:, 0], -half_l + sr, half_l - sr)
    pos[:, 1] = np.clip(pos[:, 1], -half_w + sr, half_w - sr)
    return pos


def integrate_puck(
    puck_pos: np.ndarray, puck_vel: np.ndarray, cfg: AirHockeyConfig
) -> np.ndarray:
    return puck_pos + puck_vel * cfg.dt


def apply_friction(puck_vel: np.ndarray, cfg: AirHockeyConfig) -> np.ndarray:
    """Viscous decay v_next = v * (1 - friction_coef * dt).

    Direction preserved; speed shrinks exponentially with half-life
    ln(2) / friction_coef seconds.
    """
    decay = max(0.0, 1.0 - cfg.friction_coef * cfg.dt)
    return puck_vel * decay


def clip_puck_speed(puck_vel: np.ndarray, cfg: AirHockeyConfig) -> np.ndarray:
    return _clip_by_norm(puck_vel, cfg.max_puck_speed)


def clip_striker_velocity(action: np.ndarray, cfg: AirHockeyConfig) -> np.ndarray:
    """Clamp each striker's commanded velocity to max_striker_speed.

    `action` has shape (2, 2): [player_idx, xy]. The clamp is applied per
    striker independently.
    """
    return _clip_by_norm(action, cfg.max_striker_speed)
