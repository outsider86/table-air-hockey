"""Wall reflection + goal detection.

Reflections are applied in place by mirroring the impacted velocity
component and clamping the position back inside the play area. The right
and left end edges each have a slot |y| <= goal_width/2 that counts as a
goal instead of reflecting.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from air_hockey.config import AirHockeyConfig


@dataclass(frozen=True)
class GoalResult:
    left_goal: bool   # player_1 scored (puck exited the left edge through the goal slot)
    right_goal: bool  # player_0 scored


def resolve_walls_and_goals(
    puck_pos: np.ndarray,
    puck_vel: np.ndarray,
    cfg: AirHockeyConfig,
) -> GoalResult:
    """Apply wall reflections in place and return which (if any) goal was scored."""
    half_l = cfg.table_length / 2
    half_w = cfg.table_width / 2
    pr = cfg.puck_radius
    rest = cfg.wall_restitution
    half_goal = cfg.goal_width / 2

    # Top / bottom: no goals on these edges.
    if puck_pos[1] + pr > half_w:
        puck_pos[1] = half_w - pr
        puck_vel[1] = -abs(puck_vel[1]) * rest
    elif puck_pos[1] - pr < -half_w:
        puck_pos[1] = -half_w + pr
        puck_vel[1] = abs(puck_vel[1]) * rest

    in_goal_slot = abs(puck_pos[1]) <= half_goal

    right_goal = False
    left_goal = False
    if puck_pos[0] + pr > half_l:
        if in_goal_slot:
            right_goal = True
        else:
            puck_pos[0] = half_l - pr
            puck_vel[0] = -abs(puck_vel[0]) * rest
    elif puck_pos[0] - pr < -half_l:
        if in_goal_slot:
            left_goal = True
        else:
            puck_pos[0] = -half_l + pr
            puck_vel[0] = abs(puck_vel[0]) * rest

    return GoalResult(left_goal=left_goal, right_goal=right_goal)
