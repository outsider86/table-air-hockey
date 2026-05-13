"""Plain dataclasses for the simulator's runtime state and step result.

All arrays are numpy, all shapes are unbatched (single env). The simulator
mutates a :class:`SimState` in-place each step and returns an immutable
:class:`StepResult` for downstream consumers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# Player indexing convention used throughout the package.
#   player 0 = left, defends -x edge, attacks +x edge
#   player 1 = right, defends +x edge, attacks -x edge
PLAYER_LEFT = 0
PLAYER_RIGHT = 1


@dataclass
class SimState:
    """Mutable simulator state, single env.

    Shapes:
      puck_pos:        (2,)        x, y in table frame
      puck_vel:        (2,)
      striker_pos:     (2, 2)      [player_idx, xy]
      striker_vel:     (2, 2)
      step_count:      int
      done:            bool
    """

    puck_pos: np.ndarray
    puck_vel: np.ndarray
    striker_pos: np.ndarray
    striker_vel: np.ndarray
    step_count: int = 0
    done: bool = False


@dataclass(frozen=True)
class StepResult:
    """One frame of simulator output.

    `reward` is from player_0's perspective: +1 on player_0 scoring, -1 on
    player_0 conceding, 0 otherwise. The zero-sum mirror is implicit.
    """

    obs: dict          # {puck_pos, puck_vel, striker_pos, striker_vel}: np arrays
    reward: float
    terminated: bool   # True if a goal was scored this step
    truncated: bool    # True if step_count >= max_episode_steps
    info: dict         # {left_goal: bool, right_goal: bool}
