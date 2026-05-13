"""Static configuration for the air-hockey simulator.

A frozen dataclass holding every physical and curricular knob of the
environment. The simulator and the heuristic policies both consume it; the
config is the single source of truth for table geometry, mass/restitution
parameters, friction, and per-episode reset behavior.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Literal


@dataclass(frozen=True)
class AirHockeyConfig:
    # ---------- simulation step ----------
    dt: float = 0.02                       # seconds per physics tick

    # ---------- table geometry (meters) ----------
    table_length: float = 1.2              # x extent: [-L/2, +L/2]
    table_width: float = 0.7               # y extent: [-W/2, +W/2]
    goal_width: float = 0.22               # |y| <= goal_width/2 on either end edge

    puck_radius: float = 0.03
    striker_radius: float = 0.03

    # ---------- dynamics ----------
    # Viscous friction. v_next = v * (1 - friction_coef * dt) each step;
    # exponential decay with half-life ~ ln(2) / friction_coef seconds.
    friction_coef: float = 1.0

    # Hard L2 ceilings on commanded striker velocity and resulting puck speed.
    max_striker_speed: float = 1.5
    max_puck_speed: float = 3.0

    # ---------- collision model ----------
    # `direct_transfer` is an elastic collision against an infinitely-massive
    # striker (the puck's normal component is reflected in the striker's
    # frame). `normal_impulse` is an alternative impulse-along-normal model.
    collision_mode: Literal["direct_transfer", "normal_impulse"] = "direct_transfer"
    striker_puck_restitution: float = 1.0  # used by direct_transfer
    striker_puck_velocity_transfer: float = 1.0  # used by normal_impulse
    wall_restitution: float = 1.0

    # ---------- striker constraints ----------
    # When True, each striker is clamped to its own half: player_0 to
    # x in [-L/2 + sr, -striker_forward_limit_x] and player_1 to
    # x in [+striker_forward_limit_x, +L/2 - sr]. The forward-limit line
    # is the "extra" boundary: strikers cannot approach the centerline any
    # closer than this. Setting `striker_forward_limit_x = striker_radius`
    # recovers the old "striker can just touch the centerline" behavior;
    # a larger value carves out a neutral strip in the middle that neither
    # mallet can enter (a "no-mallet zone").
    constrain_strikers_to_half_table: bool = True
    striker_forward_limit_x: float = 0.10

    # ---------- stall recovery ----------
    # If the puck stops moving inside the neutral strip (|puck.x| <
    # striker_forward_limit_x), neither striker can reach it and the rally
    # would otherwise grind on until the step cap. When `reset_puck_on_stall`
    # is True, the simulator silently re-spawns the puck after the puck has
    # been "stalled" (speed below `puck_stall_speed`) for `puck_stall_frames`
    # consecutive steps. Strikers, score, and step_count are left alone —
    # only the puck position + velocity are re-sampled from the usual init
    # mode. This keeps episodes flowing without artificially terminating.
    reset_puck_on_stall: bool = True
    puck_stall_speed: float = 0.05      # m/s
    puck_stall_frames: int = 30         # 30 * dt = 0.6 s at default dt=0.02

    # ---------- episode + reset ----------
    max_episode_steps: int = 1000
    history_len: int = 256                 # frames kept in the ring buffer

    # Puck spawn at episode start.
    # "center"       : uniform inside a disk of radius puck_init_radius at origin
    # "own_half"     : uniform inside player_0's half (x < 0)
    # "opp_half"     : uniform inside player_1's half (x > 0)
    puck_init_mode: str = "center"
    puck_init_radius: float = 0.15

    # If True, the spawn velocity has magnitude puck_init_speed and a random
    # direction (uniform on the circle). If False, the puck starts at rest.
    randomize_initial_puck_velocity: bool = False
    puck_init_speed: float = 1.0

    randomize_striker_position: bool = False

    # ---------- numerics ----------
    collision_eps: float = 1e-6

    # ---------- RNG ----------
    seed: int = 0


def replace_config(cfg: AirHockeyConfig, **overrides: Any) -> AirHockeyConfig:
    return replace(cfg, **overrides)
