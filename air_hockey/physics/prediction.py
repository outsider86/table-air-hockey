"""Puck trajectory prediction with friction + top/bottom wall reflections.

Used by the heuristic policy to anticipate where the puck will be in the
future without actually running the simulator forward. We solve the
1D position equation under viscous decay, then mirror the y axis to
account for top/bottom wall bounces.

Goal-edge (left/right) reflections are NOT modeled here: those are short-
range concerns where the puck either scores or bounces back, and the
heuristic only ever asks about positions strictly inside the play area.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from air_hockey.config import AirHockeyConfig


def _decay(cfg: AirHockeyConfig) -> float:
    """Per-step velocity multiplier from viscous friction."""
    return max(0.0, 1.0 - cfg.friction_coef * cfg.dt)


def _fold_to_band(value: float, lo: float, hi: float) -> float:
    """Fold `value` into [lo, hi] by reflecting at the band boundaries.

    Models elastic reflections off two parallel walls. The unfolded line
    extends infinitely; folding it back via modular arithmetic gives the
    physically-correct reflected position.
    """
    if hi <= lo:
        return value
    width = hi - lo
    period = 2.0 * width
    shifted = (value - lo) % period
    if shifted > width:
        shifted = period - shifted
    return lo + shifted


def predict_position_at_time(
    puck_pos: np.ndarray,
    puck_vel: np.ndarray,
    t: float,
    cfg: AirHockeyConfig,
) -> np.ndarray:
    """Predict puck position after `t` seconds, with friction + wall folding.

    Friction is treated as a per-step geometric decay (matching the sim),
    integrated in closed form. The y axis is folded through the top/bottom
    walls. The x axis is left unfolded — callers that care about goal-line
    arrival use :func:`predict_arrival_at_x` instead.
    """
    if t <= 0.0:
        return puck_pos.copy()
    n_steps = t / cfg.dt
    d = _decay(cfg)
    # Closed-form integration of x(t) = x0 + dt * v0 * (1 - d^n) / (1 - d)
    if d >= 1.0:
        travel = puck_vel * t
    else:
        travel = puck_vel * cfg.dt * (1.0 - d ** n_steps) / (1.0 - d)
    unfolded = puck_pos + travel
    half_w = cfg.table_width / 2 - cfg.puck_radius
    folded_y = _fold_to_band(float(unfolded[1]), -half_w, half_w)
    return np.array([float(unfolded[0]), folded_y])


@dataclass(frozen=True)
class ArrivalPrediction:
    """Where + when the puck will cross the target x line.

    `y` is folded through the side walls. `vy_sign` is the y-velocity sign
    at arrival (after an even/odd number of wall bounces), which a defender
    can use to anticipate post-collision motion.
    """

    t: float            # seconds until arrival; +inf if it'll never get there
    y: float            # folded y position at arrival
    vy_sign: float      # +1 or -1; matches puck.vy parity at arrival
    bounces: int        # number of top/bottom wall reflections before arrival


def predict_arrival_at_x(
    puck_pos: np.ndarray,
    puck_vel: np.ndarray,
    target_x: float,
    cfg: AirHockeyConfig,
    *,
    max_time: float = 4.0,
) -> Optional[ArrivalPrediction]:
    """Predict if/when the puck reaches `target_x`, with side-wall folding.

    Returns None if the puck is moving away from `target_x`, has too little
    energy under friction to reach it, or won't arrive within `max_time`
    seconds.

    The y position is folded into [-W/2 + r, +W/2 - r] to account for top/
    bottom wall bounces along the way.
    """
    dx = float(target_x - puck_pos[0])
    vx = float(puck_vel[0])
    # Moving in the wrong direction or at rest: no arrival.
    if vx == 0.0 or np.sign(vx) != np.sign(dx) or dx == 0.0:
        return None

    d = _decay(cfg)
    # Total x distance the puck can ever cover under friction is the sum of
    # a geometric series of per-step travels: |vx| * dt / (1 - d). If our
    # target is further than that, the puck stops first.
    if d < 1.0:
        max_reach = abs(vx) * cfg.dt / (1.0 - d)
        if abs(dx) > max_reach - 1e-9:
            return None
        # Solve for n_steps such that vx * dt * (1 - d^n) / (1 - d) = dx
        ratio = 1.0 - dx * (1.0 - d) / (vx * cfg.dt)
        if ratio <= 0.0:
            return None
        import math
        n_steps = math.log(ratio) / math.log(d)
        t = n_steps * cfg.dt
    else:
        t = dx / vx
    if t > max_time:
        return None

    # y unfolded under the same friction integration.
    if d < 1.0:
        unfolded_y = float(puck_pos[1]) + float(puck_vel[1]) * cfg.dt * (1.0 - d ** (t / cfg.dt)) / (1.0 - d)
    else:
        unfolded_y = float(puck_pos[1]) + float(puck_vel[1]) * t

    half_w = cfg.table_width / 2 - cfg.puck_radius
    folded_y = _fold_to_band(unfolded_y, -half_w, half_w)

    # Number of wall reflections = how many half-periods we crossed.
    width = 2.0 * half_w
    shifted = (unfolded_y - (-half_w)) % (2.0 * width)
    bounces = int((unfolded_y - (-half_w)) // width) - int(shifted >= 0)
    # Simpler: count crossings directly.
    n_half_crossings = int(abs(unfolded_y - puck_pos[1]) // width) if width > 0 else 0
    vy_sign = float(np.sign(puck_vel[1])) if puck_vel[1] != 0.0 else 0.0
    if n_half_crossings % 2 == 1:
        vy_sign = -vy_sign
    return ArrivalPrediction(t=t, y=folded_y, vy_sign=vy_sign, bounces=n_half_crossings)
