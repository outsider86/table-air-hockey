"""Abstract policy interface.

All policies in the package implement a single method::

    act(obs) -> np.ndarray of shape (2,)

`obs` is the raw simulator observation (the dict returned by
:meth:`AirHockeyEnv.get_obs`) *with the puck and strikers in the table
frame*. The policy chooses the action for whichever side it was
constructed for (`player_id` 0 = left, 1 = right) and returns a 2D
velocity command in the **table frame** (NOT canonical / mirrored).

Driver loops join two policies into a (2, 2) joint action and pass it to
`AirHockeyEnv.step`.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np


class Policy(Protocol):
    """Structural type for any policy."""

    name: str
    player_id: int

    def act(self, obs: dict) -> np.ndarray:
        ...

    def reset(self) -> None:  # called at episode start; default no-op
        ...


class BasePolicy:
    """Convenience base class that handles the boilerplate.

    Subclasses override :meth:`act`. `player_id` controls which striker
    we're commanding and what the "own" / "opponent" goal lines are.
    """

    name: str = "base"

    def __init__(self, player_id: int) -> None:
        if player_id not in (0, 1):
            raise ValueError(f"player_id must be 0 or 1, got {player_id}")
        self.player_id = int(player_id)

    @property
    def attack_sign(self) -> float:
        """+1 if this player attacks +x (player_0), -1 otherwise."""
        return 1.0 if self.player_id == 0 else -1.0

    @property
    def own_goal_x(self) -> float:
        """x-coordinate of this player's own goal line. Sign convention:
        player_0 defends x = -L/2, player_1 defends x = +L/2."""
        return -self.attack_sign  # signed unit; multiplied by table half-length by caller

    def own_pos(self, obs: dict) -> np.ndarray:
        return obs["striker_pos"][self.player_id].copy()

    def own_vel(self, obs: dict) -> np.ndarray:
        return obs["striker_vel"][self.player_id].copy()

    def opp_pos(self, obs: dict) -> np.ndarray:
        return obs["striker_pos"][1 - self.player_id].copy()

    def opp_vel(self, obs: dict) -> np.ndarray:
        return obs["striker_vel"][1 - self.player_id].copy()

    def reset(self) -> None:
        pass

    def act(self, obs: dict) -> np.ndarray:
        raise NotImplementedError
