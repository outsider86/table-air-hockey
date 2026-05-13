"""Gymnasium-compatible wrapper around :class:`AirHockeyEnv`.

Single-agent: the wrapper controls player_0; the action space is just
player_0's 2D velocity command. Player_1 is driven by an injected
opponent policy (default: a stationary striker — `lambda obs: zeros(2)`).

Exists mostly as a convenience for off-the-shelf Gym-based tooling.
The native simulator API (:class:`AirHockeyEnv`) is the primary
interface used everywhere else in the package.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "gymnasium is required for AirHockeyGymEnv. Install: pip install gymnasium"
    ) from e

from air_hockey.config import AirHockeyConfig
from air_hockey.env import AirHockeyEnv


OpponentFn = Callable[[dict], np.ndarray]


def _stationary(_obs: dict) -> np.ndarray:
    return np.zeros(2, dtype=np.float64)


class AirHockeyGymEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        cfg: AirHockeyConfig | None = None,
        opponent: OpponentFn = _stationary,
    ) -> None:
        super().__init__()
        self.cfg = cfg or AirHockeyConfig()
        self.env = AirHockeyEnv(self.cfg)
        self.opponent = opponent

        self.observation_space = spaces.Dict({
            "puck_pos": spaces.Box(-np.inf, np.inf, shape=(2,), dtype=np.float32),
            "puck_vel": spaces.Box(-np.inf, np.inf, shape=(2,), dtype=np.float32),
            "striker_pos": spaces.Box(-np.inf, np.inf, shape=(2, 2), dtype=np.float32),
            "striker_vel": spaces.Box(-np.inf, np.inf, shape=(2, 2), dtype=np.float32),
        })
        self.action_space = spaces.Box(
            low=-self.cfg.max_striker_speed,
            high=+self.cfg.max_striker_speed,
            shape=(2,),
            dtype=np.float32,
        )

    def reset(self, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self.env._rng = np.random.default_rng(int(seed))
        obs = self.env.reset()
        return self._cast_obs(obs), {}

    def step(self, action: np.ndarray):
        action = np.asarray(action, dtype=np.float64)
        obs = self.env.get_obs()
        opp_action = np.asarray(self.opponent(obs), dtype=np.float64)
        joint = np.stack([action, opp_action], axis=0)
        res = self.env.step(joint)
        return (
            self._cast_obs(res.obs),
            float(res.reward),
            bool(res.terminated),
            bool(res.truncated),
            res.info,
        )

    @staticmethod
    def _cast_obs(obs: dict) -> dict[str, np.ndarray]:
        return {k: v.astype(np.float32) for k, v in obs.items()}

    def close(self) -> None:
        pass
