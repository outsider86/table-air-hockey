"""Single-env air-hockey simulator.

Per-step pipeline (mirrors the spec in ARCH.md):

  1. Clamp commanded striker velocities to max_striker_speed (L2).
  2. Integrate striker positions; clamp to legal regions.
  3. Integrate puck position.
  4. Apply viscous friction to puck velocity.
  5. Resolve striker-puck collisions sequentially (in place on puck state).
  6. Clamp puck speed to max_puck_speed.
  7. Reflect off top/bottom + side walls; check both goal slots.
  8. If a goal was scored OR the step cap is hit, reset the env.
  9. Append the current frame to the history ring buffer.

Reward (returned in the StepResult): +1 on player_0 scoring, -1 on player_0
conceding, 0 otherwise. Zero-sum, so player_1's reward is the negation.
"""

from __future__ import annotations

import math

import numpy as np

from air_hockey.config import AirHockeyConfig
from air_hockey.history import History
from air_hockey.physics.collision import resolve_striker_puck_collision
from air_hockey.physics.integrator import (
    apply_friction,
    clip_puck_speed,
    clip_striker_velocity,
    integrate_puck,
    integrate_striker,
)
from air_hockey.physics.wall import resolve_walls_and_goals
from air_hockey.types import StepResult


class AirHockeyEnv:
    """Stateful single-env simulator."""

    def __init__(self, cfg: AirHockeyConfig | None = None) -> None:
        self.cfg = cfg or AirHockeyConfig()
        self._rng = np.random.default_rng(self.cfg.seed)

        self.puck_pos = np.zeros(2, dtype=np.float64)
        self.puck_vel = np.zeros(2, dtype=np.float64)
        self.striker_pos = np.zeros((2, 2), dtype=np.float64)
        self.striker_vel = np.zeros((2, 2), dtype=np.float64)
        self.step_count = 0
        self._stall_counter = 0  # consecutive frames the puck has been "stuck"

        self.history = History(self.cfg.history_len)
        self.reset()

    # ---------------- introspection ----------------

    def get_obs(self) -> dict:
        return {
            "puck_pos": self.puck_pos.copy(),
            "puck_vel": self.puck_vel.copy(),
            "striker_pos": self.striker_pos.copy(),
            "striker_vel": self.striker_vel.copy(),
        }

    @property
    def contact_dist(self) -> float:
        return self.cfg.puck_radius + self.cfg.striker_radius

    # ---------------- lifecycle ----------------

    def reset(self) -> dict:
        self._sample_initial_state()
        self.step_count = 0
        self._stall_counter = 0
        self.history.reset()
        self.history.write(self.puck_pos, self.striker_pos)
        return self.get_obs()

    def respawn_puck(self) -> None:
        """Re-sample just the puck position + velocity. Strikers, score,
        and step counter are untouched. Used by the stall-recovery hook
        and available to callers who want a manual puck reset."""
        self._sample_puck()
        self._stall_counter = 0

    def step(self, action: np.ndarray) -> StepResult:
        cfg = self.cfg
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (2, 2):
            raise ValueError(f"action shape must be (2, 2), got {action.shape}")

        self.striker_vel = clip_striker_velocity(action, cfg)
        self.striker_pos = integrate_striker(self.striker_pos, self.striker_vel, cfg)

        self.puck_pos = integrate_puck(self.puck_pos, self.puck_vel, cfg)
        self.puck_vel = apply_friction(self.puck_vel, cfg)

        resolve_striker_puck_collision(
            self.puck_pos, self.puck_vel, self.striker_pos, self.striker_vel, cfg
        )
        self.puck_vel = clip_puck_speed(self.puck_vel, cfg)

        goal = resolve_walls_and_goals(self.puck_pos, self.puck_vel, cfg)

        reward = 0.0
        if goal.right_goal:
            reward = 1.0
        elif goal.left_goal:
            reward = -1.0
        terminated = goal.right_goal or goal.left_goal

        self.step_count += 1
        truncated = self.step_count >= cfg.max_episode_steps

        info = {"left_goal": goal.left_goal, "right_goal": goal.right_goal}

        if terminated or truncated:
            # Auto-reset so chained callers always see a fresh starting state.
            # The pre-reset terminal frame is still in the StepResult below.
            obs_pre_reset = self.get_obs()
            self.reset()
            return StepResult(
                obs=obs_pre_reset,
                reward=reward,
                terminated=terminated,
                truncated=truncated,
                info=info,
            )

        # Stall recovery: puck stopped in the neutral strip → re-spawn it.
        # We only count "stalled" when both speed and position make the puck
        # genuinely unreachable; transient slow frames during normal play
        # outside the strip don't trip the counter.
        info["puck_respawned"] = False
        if cfg.reset_puck_on_stall:
            speed = float(np.linalg.norm(self.puck_vel))
            in_strip = abs(self.puck_pos[0]) < cfg.striker_forward_limit_x
            if speed < cfg.puck_stall_speed and in_strip:
                self._stall_counter += 1
            else:
                self._stall_counter = 0
            if self._stall_counter >= cfg.puck_stall_frames:
                self.respawn_puck()
                info["puck_respawned"] = True

        self.history.write(self.puck_pos, self.striker_pos)
        return StepResult(
            obs=self.get_obs(),
            reward=reward,
            terminated=False,
            truncated=False,
            info=info,
        )

    # ---------------- spawn ----------------

    def _sample_puck(self) -> None:
        """Sample puck position + velocity from the configured init mode."""
        cfg = self.cfg
        half_l = cfg.table_length / 2
        half_w = cfg.table_width / 2
        pr = cfg.puck_radius

        if cfg.puck_init_mode == "own_half":
            self.puck_pos[:] = [
                self._rng.uniform(-half_l + pr, -pr),
                self._rng.uniform(-half_w + pr, half_w - pr),
            ]
        elif cfg.puck_init_mode == "opp_half":
            self.puck_pos[:] = [
                self._rng.uniform(pr, half_l - pr),
                self._rng.uniform(-half_w + pr, half_w - pr),
            ]
        elif cfg.puck_init_mode == "center":
            r = cfg.puck_init_radius * math.sqrt(self._rng.uniform(0.0, 1.0))
            theta = self._rng.uniform(0.0, 2.0 * math.pi)
            self.puck_pos[:] = [r * math.cos(theta), r * math.sin(theta)]
        else:
            raise ValueError(f"Unknown puck_init_mode: {cfg.puck_init_mode!r}")

        if cfg.randomize_initial_puck_velocity:
            theta = self._rng.uniform(0.0, 2.0 * math.pi)
            self.puck_vel[:] = [
                cfg.puck_init_speed * math.cos(theta),
                cfg.puck_init_speed * math.sin(theta),
            ]
        else:
            self.puck_vel[:] = 0.0

    def _sample_initial_state(self) -> None:
        cfg = self.cfg
        half_l = cfg.table_length / 2
        half_w = cfg.table_width / 2
        sr = cfg.striker_radius

        self._sample_puck()

        # Striker positions. The forward-limit line carves out a neutral
        # strip in the middle of the table; spawn must respect it.
        forward = max(cfg.striker_forward_limit_x, sr)
        if cfg.randomize_striker_position:
            self.striker_pos[0] = [
                self._rng.uniform(-half_l + sr, -forward),
                self._rng.uniform(-half_w + sr, half_w - sr),
            ]
            self.striker_pos[1] = [
                self._rng.uniform(+forward, half_l - sr),
                self._rng.uniform(-half_w + sr, half_w - sr),
            ]
        else:
            # Default spawn: clamp the legacy "quarter-table" point to be
            # consistent with the forward limit, in case the user set the
            # limit deeper than 0.25 * table_length.
            default_x = max(cfg.table_length * 0.25, forward + sr)
            self.striker_pos[0] = [-default_x, 0.0]
            self.striker_pos[1] = [+default_x, 0.0]
        self.striker_vel[:] = 0.0
