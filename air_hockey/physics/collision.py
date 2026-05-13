"""Striker-puck collision resolution.

Two models, both resolved sequentially (striker 0 first, then striker 1):

* `direct_transfer` (default, elastic): closed-form elastic collision with
  an infinitely-massive striker. In the striker's reference frame the
  puck's normal velocity component is reflected (with restitution `e`),
  tangential preserved:

      new_puck_vel_n = (1 + e) * striker_vel_n  -  e * puck_vel_n
      new_puck_vel_t = puck_vel_t

  Special cases at e = 1:
    - stationary striker, incoming puck -> puck reverses (defense by
      standing still works)
    - moving striker, stationary puck    -> puck flies off at 2 * v_s_n
      (slap-shot amplification)

  An approaching-only guard prevents phantom re-bounces when the two
  bodies are already separating.

* `normal_impulse` (alternative): impulse along the contact normal,
  scaled by `striker_puck_velocity_transfer`. Only applied when bodies
  are closing in.
"""

from __future__ import annotations

import numpy as np

from air_hockey.config import AirHockeyConfig


def _resolve_one(
    striker_idx: int,
    state_puck_pos: np.ndarray,
    state_puck_vel: np.ndarray,
    state_striker_pos: np.ndarray,
    state_striker_vel: np.ndarray,
    cfg: AirHockeyConfig,
) -> None:
    """Resolve a single striker-puck contact in place.

    Modifies state_puck_pos and state_puck_vel; striker is treated as
    rigid (its position is never adjusted to satisfy non-penetration).
    """
    s_pos = state_striker_pos[striker_idx]
    s_vel = state_striker_vel[striker_idx]

    delta = state_puck_pos - s_pos
    dist = float(np.linalg.norm(delta))
    contact_dist = cfg.puck_radius + cfg.striker_radius
    if dist >= contact_dist:
        return

    safe_dist = max(dist, cfg.collision_eps)
    normal = delta / safe_dist  # unit vector pointing from striker to puck

    # Position correction: push the puck out along the contact normal until
    # it just rests at the collision boundary. Striker stays put.
    penetration = max(contact_dist - dist, 0.0)
    state_puck_pos += normal * penetration

    if cfg.collision_mode == "direct_transfer":
        e = float(cfg.striker_puck_restitution)
        s_vel_n = float(np.dot(s_vel, normal))
        puck_vel_n = float(np.dot(state_puck_vel, normal))
        # Approaching-only guard: skip resolution if bodies are already
        # separating along the normal. (puck_vel_n - s_vel_n) < 0 means
        # they're closing in.
        if (puck_vel_n - s_vel_n) >= 0.0:
            return
        puck_vel_t = state_puck_vel - puck_vel_n * normal
        new_puck_vel_n = (1.0 + e) * s_vel_n - e * puck_vel_n
        state_puck_vel[:] = puck_vel_t + new_puck_vel_n * normal

    elif cfg.collision_mode == "normal_impulse":
        relative_vel = s_vel - state_puck_vel
        approaching_speed = float(np.dot(relative_vel, normal))
        if approaching_speed <= 0.0:
            return
        transfer = cfg.striker_puck_velocity_transfer * approaching_speed * normal
        state_puck_vel += transfer

    else:
        raise ValueError(f"Unknown collision_mode: {cfg.collision_mode!r}")


def resolve_striker_puck_collision(
    puck_pos: np.ndarray,
    puck_vel: np.ndarray,
    striker_pos: np.ndarray,
    striker_vel: np.ndarray,
    cfg: AirHockeyConfig,
) -> None:
    """Resolve both strikers' contact with the puck (sequentially, in place).

    Simultaneous double-contact is rare under the half-table constraint, so
    sequential resolution is good enough and easier to reason about.
    """
    _resolve_one(0, puck_pos, puck_vel, striker_pos, striker_vel, cfg)
    _resolve_one(1, puck_pos, puck_vel, striker_pos, striker_vel, cfg)
