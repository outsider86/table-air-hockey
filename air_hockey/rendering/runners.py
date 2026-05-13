"""Runners that wire the simulator to a rendering session.

Three modes, all with the same surface area expected by `server.build_app`:

  * :class:`KeyboardRunner` — both strikers driven by browser keyboard
    state (WASD for player_0, arrow keys for player_1).
  * :class:`PolicyDuelRunner` — both strikers driven by `Policy` objects.
    Keyboard input is ignored. Used to watch the heuristic play itself.
  * :class:`MixedRunner` — one keyboard player vs one policy. The
    `keyboard_player` argument picks which side is human.

Each `step_once()` returns a snapshot dict consumed by the frontend.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from air_hockey.config import AirHockeyConfig
from air_hockey.env import AirHockeyEnv
from air_hockey.policies.base import BasePolicy
from air_hockey.policies.heuristic import HeuristicPolicy
from air_hockey.policies.keyboard import KeyboardPolicy


def _snapshot(env: AirHockeyEnv, obs: dict, reward: float, terminated: bool,
              truncated: bool, mode_label: str, debug: Optional[dict] = None) -> dict:
    cfg = env.cfg
    snap = {
        "table": {
            "length": cfg.table_length,
            "width": cfg.table_width,
            "goal_width": cfg.goal_width,
            "forward_limit_x": cfg.striker_forward_limit_x,
        },
        "entities": {
            "puck": {
                "pos": obs["puck_pos"].tolist(),
                "radius": cfg.puck_radius,
            },
            "strikers": [
                {"pos": obs["striker_pos"][0].tolist(), "radius": cfg.striker_radius},
                {"pos": obs["striker_pos"][1].tolist(), "radius": cfg.striker_radius},
            ],
        },
        "reward": float(reward),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "step": int(env.step_count),
        "mode": mode_label,
    }
    if debug is not None:
        snap["debug"] = debug
    return snap


class KeyboardRunner:
    """Both strikers driven by browser keyboard."""

    def __init__(self, cfg: Optional[AirHockeyConfig] = None, fps: int = 60) -> None:
        self.env = AirHockeyEnv(cfg or AirHockeyConfig())
        self.fps = int(fps)
        self._kb0 = KeyboardPolicy(0, action_limit=self.env.cfg.max_striker_speed)
        self._kb1 = KeyboardPolicy(1, action_limit=self.env.cfg.max_striker_speed)

    def update_action(self, player_1: list[float], player_2: list[float]) -> None:
        # The frontend's player_1/player_2 are 1-indexed (legacy); player_1
        # is the LEFT striker (our player_id 0), player_2 is RIGHT (id 1).
        self._kb0.set_command(player_1[0], player_1[1])
        self._kb1.set_command(player_2[0], player_2[1])

    def step_once(self) -> dict:
        obs = self.env.get_obs()
        a0 = self._kb0.act(obs)
        a1 = self._kb1.act(obs)
        joint = np.stack([a0, a1], axis=0)
        res = self.env.step(joint)
        return _snapshot(self.env, res.obs, res.reward, res.terminated, res.truncated, "keyboard")


class PolicyDuelRunner:
    """Two `Policy` objects play each other; keyboard input ignored."""

    def __init__(
        self,
        left_policy: BasePolicy,
        right_policy: BasePolicy,
        *,
        cfg: Optional[AirHockeyConfig] = None,
        fps: int = 60,
    ) -> None:
        self.env = AirHockeyEnv(cfg or AirHockeyConfig())
        self.fps = int(fps)
        if left_policy.player_id != 0:
            raise ValueError("left_policy must have player_id=0")
        if right_policy.player_id != 1:
            raise ValueError("right_policy must have player_id=1")
        self.left = left_policy
        self.right = right_policy
        self._mode = f"duel({left_policy.name}_vs_{right_policy.name})"

    def update_action(self, player_1: list[float], player_2: list[float]) -> None:
        # Keyboard is a no-op in pure-policy mode.
        return

    def step_once(self) -> dict:
        obs = self.env.get_obs()
        a0 = self.left.act(obs)
        a1 = self.right.act(obs)
        joint = np.stack([a0, a1], axis=0)
        res = self.env.step(joint)
        if res.terminated or res.truncated:
            # Reset policy internal state on episode boundary.
            self.left.reset()
            self.right.reset()
        debug = self._collect_debug()
        return _snapshot(self.env, res.obs, res.reward, res.terminated, res.truncated, self._mode, debug)

    def _collect_debug(self) -> Optional[dict]:
        """Pull per-policy debug info for the renderer overlay."""
        out: dict = {}
        for side_name, p in (("left", self.left), ("right", self.right)):
            if isinstance(p, HeuristicPolicy) and p.last_debug is not None:
                d = p.last_debug
                out[side_name] = {
                    "phase": d.phase,
                    "target": d.target.tolist(),
                    "aim": d.aim_point.tolist(),
                }
        return out or None


class MixedRunner:
    """One keyboard side, one policy side."""

    def __init__(
        self,
        policy: BasePolicy,
        *,
        keyboard_player: int = 0,
        cfg: Optional[AirHockeyConfig] = None,
        fps: int = 60,
    ) -> None:
        if keyboard_player not in (0, 1):
            raise ValueError("keyboard_player must be 0 or 1")
        if policy.player_id == keyboard_player:
            raise ValueError("policy and keyboard cannot share a side")
        self.env = AirHockeyEnv(cfg or AirHockeyConfig())
        self.fps = int(fps)
        self.keyboard_player = int(keyboard_player)
        self.policy = policy
        self.kb = KeyboardPolicy(keyboard_player, action_limit=self.env.cfg.max_striker_speed)
        self._mode = f"mixed(keyboard_p{keyboard_player}_vs_{policy.name})"

    def update_action(self, player_1: list[float], player_2: list[float]) -> None:
        cmd = player_1 if self.keyboard_player == 0 else player_2
        self.kb.set_command(cmd[0], cmd[1])

    def step_once(self) -> dict:
        obs = self.env.get_obs()
        a_kb = self.kb.act(obs)
        a_pol = self.policy.act(obs)
        if self.keyboard_player == 0:
            joint = np.stack([a_kb, a_pol], axis=0)
        else:
            joint = np.stack([a_pol, a_kb], axis=0)
        res = self.env.step(joint)
        if res.terminated or res.truncated:
            self.policy.reset()
        return _snapshot(self.env, res.obs, res.reward, res.terminated, res.truncated, self._mode)
