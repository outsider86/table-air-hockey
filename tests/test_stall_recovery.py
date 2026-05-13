"""Puck-stall detection + auto-respawn tests."""

from __future__ import annotations

import numpy as np

from air_hockey.config import AirHockeyConfig
from air_hockey.env import AirHockeyEnv


def test_stalled_puck_in_neutral_strip_gets_respawned():
    """Puck sitting at rest in the no-mallet strip should respawn after
    `puck_stall_frames` steps, with a True `info["puck_respawned"]` flag
    on the firing step."""
    cfg = AirHockeyConfig(
        reset_puck_on_stall=True,
        puck_stall_frames=5,
        puck_stall_speed=0.05,
    )
    env = AirHockeyEnv(cfg)
    # Stop the puck dead at the centerline (well inside the neutral strip).
    env.puck_pos[:] = [0.0, 0.0]
    env.puck_vel[:] = [0.0, 0.0]
    env._stall_counter = 0

    respawned_step = None
    for i in range(20):
        res = env.step(np.zeros((2, 2)))
        if res.info["puck_respawned"]:
            respawned_step = i
            break
    assert respawned_step == cfg.puck_stall_frames - 1, respawned_step


def test_stall_counter_resets_when_puck_moves():
    cfg = AirHockeyConfig(reset_puck_on_stall=True, puck_stall_frames=5)
    env = AirHockeyEnv(cfg)
    env.puck_pos[:] = [0.0, 0.0]
    env.puck_vel[:] = [0.0, 0.0]
    env._stall_counter = 0

    # Three stalled steps, then a kick, then more stalled steps. The counter
    # should reset on the kick so we don't trip the threshold prematurely.
    for _ in range(3):
        env.step(np.zeros((2, 2)))
    assert env._stall_counter == 3
    env.puck_vel[:] = [0.3, 0.0]  # well above stall_speed
    env.step(np.zeros((2, 2)))
    assert env._stall_counter == 0


def test_stalled_puck_outside_strip_is_not_respawned():
    """A puck that stalls deep in player_0's half (reachable by player_0's
    striker) should NOT trigger respawn — the rally is still playable."""
    cfg = AirHockeyConfig(reset_puck_on_stall=True, puck_stall_frames=3)
    env = AirHockeyEnv(cfg)
    env.puck_pos[:] = [-0.4, 0.0]  # outside the strip
    env.puck_vel[:] = [0.0, 0.0]
    env._stall_counter = 0

    for _ in range(10):
        res = env.step(np.zeros((2, 2)))
        assert not res.info["puck_respawned"]


def test_respawn_preserves_step_count_and_strikers():
    cfg = AirHockeyConfig(reset_puck_on_stall=True, puck_stall_frames=2)
    env = AirHockeyEnv(cfg)
    env.puck_pos[:] = [0.0, 0.0]
    env.puck_vel[:] = [0.0, 0.0]
    env._stall_counter = 0
    striker_pos_before = env.striker_pos.copy()

    for _ in range(3):
        env.step(np.zeros((2, 2)))

    # Strikers untouched.
    assert np.allclose(env.striker_pos, striker_pos_before)
    # Step count advanced normally (no episode reset).
    assert env.step_count == 3


def test_disable_flag_skips_stall_check():
    cfg = AirHockeyConfig(reset_puck_on_stall=False, puck_stall_frames=2)
    env = AirHockeyEnv(cfg)
    env.puck_pos[:] = [0.0, 0.0]
    env.puck_vel[:] = [0.0, 0.0]
    for _ in range(20):
        res = env.step(np.zeros((2, 2)))
        assert not res.info["puck_respawned"]


def test_snapshot_exposes_forward_limit():
    """The renderer's runner snapshot must include the forward limit so
    the canvas can draw the constraint lines."""
    from air_hockey.policies import HeuristicPolicy
    from air_hockey.rendering.runners import PolicyDuelRunner

    cfg = AirHockeyConfig(striker_forward_limit_x=0.12)
    runner = PolicyDuelRunner(
        HeuristicPolicy(0, cfg),
        HeuristicPolicy(1, cfg),
        cfg=cfg,
    )
    snap = runner.step_once()
    assert "forward_limit_x" in snap["table"]
    assert snap["table"]["forward_limit_x"] == 0.12
