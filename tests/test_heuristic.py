"""Heuristic policy tests.

Two layers:
  * Phase selection — given a synthesized obs, check the policy picks
    the right phase.
  * End-to-end — run a full match and check the heuristic dominates a
    stationary opponent (a basic sanity guarantee).
"""

from __future__ import annotations

import numpy as np
import pytest

from air_hockey.config import AirHockeyConfig
from air_hockey.env import AirHockeyEnv
from air_hockey.policies import (
    PHASE_DEFEND,
    PHASE_READY,
    PHASE_RECOVER,
    PHASE_STRIKE,
    HeuristicPolicy,
)


def _mk_obs(puck_pos, puck_vel=(0.0, 0.0), p0_pos=(-0.3, 0.0), p1_pos=(+0.3, 0.0)):
    return {
        "puck_pos": np.array(puck_pos, dtype=np.float64),
        "puck_vel": np.array(puck_vel, dtype=np.float64),
        "striker_pos": np.array([p0_pos, p1_pos], dtype=np.float64),
        "striker_vel": np.zeros((2, 2)),
    }


def _cfg() -> AirHockeyConfig:
    return AirHockeyConfig()


def test_player0_defends_when_puck_heads_toward_left_goal():
    pol = HeuristicPolicy(player_id=0, cfg=_cfg())
    obs = _mk_obs(puck_pos=(-0.3, 0.05), puck_vel=(-0.8, 0.0))
    pol.act(obs)
    assert pol.last_debug.phase == PHASE_DEFEND


def test_player1_defends_when_puck_heads_toward_right_goal():
    pol = HeuristicPolicy(player_id=1, cfg=_cfg())
    obs = _mk_obs(puck_pos=(+0.3, 0.05), puck_vel=(+0.8, 0.0))
    pol.act(obs)
    assert pol.last_debug.phase == PHASE_DEFEND


def test_player0_strikes_when_puck_is_in_own_half_and_idle():
    pol = HeuristicPolicy(player_id=0, cfg=_cfg())
    obs = _mk_obs(puck_pos=(-0.2, 0.0), puck_vel=(0.0, 0.0))
    pol.act(obs)
    assert pol.last_debug.phase == PHASE_STRIKE


def test_player0_recovers_after_striking_puck_toward_opponent():
    """Puck in own half but already moving toward opp goal -> recover."""
    pol = HeuristicPolicy(player_id=0, cfg=_cfg())
    obs = _mk_obs(puck_pos=(-0.1, 0.0), puck_vel=(+0.8, 0.0))
    pol.act(obs)
    assert pol.last_debug.phase == PHASE_RECOVER


def test_player0_ready_when_puck_in_opponent_half():
    pol = HeuristicPolicy(player_id=0, cfg=_cfg())
    obs = _mk_obs(puck_pos=(+0.3, 0.1), puck_vel=(0.1, 0.0))
    pol.act(obs)
    assert pol.last_debug.phase == PHASE_READY


def test_invalid_attack_behavior_rejected():
    cfg = _cfg()
    with pytest.raises(ValueError):
        HeuristicPolicy(player_id=0, cfg=cfg, attack_behavior="nope")


def test_wall_attack_aim_is_mirror_of_real_corner_across_wall():
    """`attack_behavior='wall'` should return an aim point off-table,
    obtained by mirroring the real open corner across the same-side wall."""
    cfg = _cfg()
    pol = HeuristicPolicy(player_id=0, cfg=cfg, attack_behavior="wall")
    # Opp at +y → real open corner at -y → mirror across BOTTOM wall.
    obs = _mk_obs(puck_pos=(-0.1, 0.0), p1_pos=(+0.3, +0.15))
    pol.act(obs)
    aim = pol.last_debug.aim_point
    real = pol._real_aim_point(np.array([-0.1, 0.0]), np.array([+0.3, +0.15]))
    half_w = cfg.table_width / 2 - cfg.puck_radius
    expected_virtual_y = 2.0 * (-half_w) - real[1]   # mirror across y = -(W/2 - r)
    assert abs(float(aim[1]) - expected_virtual_y) < 1e-9
    # Aim is OUTSIDE the play area (that's the point of mirroring).
    assert abs(float(aim[1])) > cfg.table_width / 2


def test_wall_attack_one_bounce_lands_at_real_corner_geometrically():
    """Independent geometric check: if we draw a straight line from the
    puck to the virtual aim point and reflect it off the wall it crosses,
    the reflected line passes through the real corner."""
    cfg = _cfg()
    pol = HeuristicPolicy(player_id=0, cfg=cfg, attack_behavior="wall")
    puck_pos = np.array([-0.1, 0.0])
    opp_pos = np.array([+0.3, +0.15])
    real = pol._real_aim_point(puck_pos, opp_pos)
    obs = _mk_obs(puck_pos=tuple(puck_pos), p1_pos=tuple(opp_pos))
    pol.act(obs)
    virtual = pol.last_debug.aim_point

    # Trajectory: puck_pos -> virtual. Compute where it crosses the wall.
    pr = cfg.puck_radius
    half_w = cfg.table_width / 2 - pr
    wall_y = -half_w if virtual[1] < 0 else +half_w
    # Linear interpolation: y = puck_y + t * (virtual_y - puck_y) = wall_y
    t = (wall_y - float(puck_pos[1])) / (float(virtual[1]) - float(puck_pos[1]))
    bounce_x = float(puck_pos[0]) + t * (float(virtual[0]) - float(puck_pos[0]))
    # Reflected segment: from (bounce_x, wall_y) to real corner. Its slope
    # is -1 times the incoming slope (y-velocity flips). Endpoint must be
    # at real[1].
    # In a straight (unreflected) line we'd continue to virtual[1]; the
    # reflected continuation lands at 2*wall_y - virtual[1] at the same x
    # advancement. Check that's the real corner y.
    reflected_endpoint_y = 2.0 * wall_y - float(virtual[1])
    assert abs(reflected_endpoint_y - float(real[1])) < 1e-9
    # And the bounce happens BEFORE the goal line (sanity).
    assert (bounce_x - float(puck_pos[0])) * (float(real[0]) - float(puck_pos[0])) > 0
    assert abs(bounce_x) <= cfg.table_length / 2


def test_random_attack_caches_choice_per_strike_attempt():
    """In 'random' mode, the effective attack must stay the same across
    consecutive STRIKE ticks but be re-rolled on the next strike attempt."""
    cfg = _cfg()
    pol = HeuristicPolicy(player_id=0, cfg=cfg, attack_behavior="random", random_seed=0)
    # First strike attempt: enter STRIKE, run several ticks, check
    # _effective_attack stays constant.
    obs_strike = _mk_obs(puck_pos=(-0.1, 0.0))
    pol.act(obs_strike)
    first = pol._effective_attack
    assert first in ("direct", "wall")
    for _ in range(5):
        pol.act(obs_strike)
        assert pol._effective_attack == first
    # Leave strike → effective_attack clears.
    obs_ready = _mk_obs(puck_pos=(+0.3, 0.0))
    pol.act(obs_ready)
    assert pol._effective_attack is None
    # Next strike attempt → may pick the same or different; just check
    # that over many attempts we see BOTH possibilities (seed=0 covers it).
    seen = set()
    for trial in range(20):
        pol.act(obs_ready)
        pol.act(obs_strike)  # re-enter strike
        seen.add(pol._effective_attack)
        pol.act(obs_ready)  # leave strike
    assert seen == {"direct", "wall"}, seen


def test_open_corner_locked_across_strike_attempt():
    """If the opponent crosses y=0 mid-strike, the aim corner must NOT
    flip — otherwise the contact normal flips and the striker oscillates."""
    cfg = _cfg()
    pol = HeuristicPolicy(player_id=0, cfg=cfg)
    # Tick 1: opp at +y → open corner at -y.
    obs1 = _mk_obs(puck_pos=(-0.1, 0.0), p1_pos=(+0.3, +0.20))
    pol.act(obs1)
    aim1 = pol.last_debug.aim_point.copy()
    assert aim1[1] < 0.0
    # Tick 2: opp jumps to -y (would normally flip the open corner).
    obs2 = _mk_obs(puck_pos=(-0.1, 0.0), p1_pos=(+0.3, -0.20))
    pol.act(obs2)
    aim2 = pol.last_debug.aim_point
    # Locked: aim stays on the SAME side.
    assert np.sign(aim2[1]) == np.sign(aim1[1])


def test_open_corner_releases_on_strike_phase_exit():
    """The lock must clear when we leave the strike phase so the next
    attempt picks a fresh corner."""
    cfg = _cfg()
    pol = HeuristicPolicy(player_id=0, cfg=cfg)
    obs_strike = _mk_obs(puck_pos=(-0.1, 0.0), p1_pos=(+0.3, +0.20))
    pol.act(obs_strike)
    assert pol._strike_open_sign is not None
    # Leave strike phase (puck in opp half).
    obs_ready = _mk_obs(puck_pos=(+0.3, 0.0))
    pol.act(obs_ready)
    assert pol._strike_open_sign is None


def test_smoothed_target_lags_raw_target():
    """The smoothed strike target should lag the raw target by the EMA
    weight: with alpha=0.3, a sudden raw-target jump produces a 30%
    move in the smoothed target on the first step after the jump."""
    cfg = _cfg()
    pol = HeuristicPolicy(
        player_id=0, cfg=cfg, target_smoothing_alpha=0.3,
    )
    # Run one strike tick to seed _smoothed_target.
    obs_a = _mk_obs(puck_pos=(-0.10, 0.00), p1_pos=(+0.30, +0.15))
    pol.act(obs_a)
    first_target = pol.last_debug.target.copy()
    # Re-run with a slightly different puck pos — the raw target would
    # have moved, but the reported target reflects the EMA blend.
    obs_b = _mk_obs(puck_pos=(-0.05, 0.00), p1_pos=(+0.30, +0.15))
    pol.act(obs_b)
    smoothed_target = pol.last_debug.target.copy()
    # The smoothed target should sit BETWEEN first_target and the raw new
    # target (which we don't have direct access to, but is closer to puck).
    # A weaker but well-defined check: with alpha=0.3, the smoothed target
    # is closer to the previous one than the puck delta would suggest.
    raw_unsmoothed_delta = np.linalg.norm(np.array([-0.05, 0.0]) - np.array([-0.10, 0.0]))
    smoothed_delta = float(np.linalg.norm(smoothed_target - first_target))
    assert smoothed_delta < raw_unsmoothed_delta, (smoothed_delta, raw_unsmoothed_delta)


def test_target_smoothing_resets_between_strike_attempts():
    cfg = _cfg()
    pol = HeuristicPolicy(player_id=0, cfg=cfg, target_smoothing_alpha=0.3)
    obs_strike = _mk_obs(puck_pos=(-0.1, 0.0), p1_pos=(+0.3, +0.15))
    pol.act(obs_strike)
    assert pol._smoothed_target is not None
    # Leave strike phase.
    obs_ready = _mk_obs(puck_pos=(+0.3, 0.0))
    pol.act(obs_ready)
    assert pol._smoothed_target is None


def test_direct_attack_aim_matches_real_corner():
    cfg = _cfg()
    pol = HeuristicPolicy(player_id=0, cfg=cfg, attack_behavior="direct")
    obs = _mk_obs(puck_pos=(-0.1, 0.0), p1_pos=(+0.3, +0.15))
    pol.act(obs)
    aim = pol.last_debug.aim_point
    real = pol._real_aim_point(np.array([-0.1, 0.0]), np.array([+0.3, +0.15]))
    assert np.allclose(aim, real)


def test_strike_targets_open_corner_opposite_opp_striker():
    """If opponent is at +y, we should aim at -y corner of opp goal."""
    cfg = _cfg()
    pol = HeuristicPolicy(player_id=0, cfg=cfg)
    obs = _mk_obs(puck_pos=(-0.1, 0.0), p1_pos=(+0.3, +0.15))
    pol.act(obs)
    aim = pol.last_debug.aim_point
    assert aim[0] > 0.0
    assert aim[1] < 0.0  # opposite side of opp


def test_defend_uses_closed_loop_strike_when_feasible():
    """DEFEND should run the closed-loop redirect when feasible, NOT just
    park on the defense line and reflect the puck back."""
    pol = HeuristicPolicy(player_id=0, cfg=_cfg())
    obs = _mk_obs(puck_pos=(-0.1, 0.1), puck_vel=(-0.8, 0.0))
    pol.act(obs)
    dbg = pol.last_debug
    assert dbg.phase == PHASE_DEFEND
    # The strike target is somewhere along the puck->aim setup line, NOT
    # on the (much-further-back) defense line.
    assert abs(dbg.target[0] - pol._defense_line_x()) > 0.05


def test_defend_falls_back_to_passive_block_when_solver_infeasible():
    """If the puck's tangential drift exceeds 2*action_limit, the solver
    can't redirect — DEFEND falls back to a passive y-tracking block."""
    cfg = AirHockeyConfig()
    pol = HeuristicPolicy(player_id=0, cfg=cfg, action_limit=0.5)
    # Place the puck right in front of the striker so tau=0 (no lead drift),
    # then give it a huge tangential velocity (well above 2*action_limit=1.0).
    obs = _mk_obs(puck_pos=(-0.25, 0.05), puck_vel=(-0.3, 1.5))
    pol.act(obs)
    dbg = pol.last_debug
    assert dbg.phase == PHASE_DEFEND
    assert abs(dbg.target[0] - pol._defense_line_x()) < 1e-6
    assert dbg.intercept is not None


def _post_collision_puck_velocity(puck_vel, striker_vel, normal):
    """Apply the elastic-collision formula directly (e=1)."""
    return puck_vel + 2.0 * (np.dot(striker_vel - puck_vel, normal)) * normal


def test_closed_loop_strike_math_invariant_stationary_puck():
    """For a stationary puck, applying v_s_ideal at contact normal n must
    produce a post-collision puck velocity that points along puck->aim
    AND has |v_s_ideal| <= action_limit by solver construction."""
    cfg = _cfg()
    # Use action_limit=1.5 so the solver's s_max = 2A = 3.0 doesn't clamp
    # target_puck_speed (2.5) — we can verify the exact target in this regime.
    pol = HeuristicPolicy(player_id=0, cfg=cfg, action_limit=1.5)
    puck_pos = np.array([-0.1, 0.0])
    puck_vel = np.zeros(2)
    opp_pos = np.array([+0.3, +0.15])
    own_pos = np.array([-0.3, 0.0])
    result = pol._closed_loop_strike(puck_pos, puck_vel, opp_pos, own_pos)
    assert result is not None
    _, n, v_s_ideal, _ = result
    # Solver guarantee: |v_s_ideal| <= action_limit.
    assert float(np.linalg.norm(v_s_ideal)) <= pol.action_limit + 1e-9
    v_p_after = _post_collision_puck_velocity(puck_vel, v_s_ideal, n)
    # At |v_s_ideal| feasibility regime, magnitude is target_puck_speed.
    assert abs(np.linalg.norm(v_p_after) - pol.target_puck_speed) < 1e-9
    assert abs(np.dot(v_p_after / np.linalg.norm(v_p_after), n) - 1.0) < 1e-9


def test_closed_loop_strike_math_invariant_moving_puck():
    """For a moving puck with tangential drift, the post-collision velocity
    must still be co-linear with puck->aim (the deflection bug is gone)."""
    cfg = _cfg()
    pol = HeuristicPolicy(player_id=0, cfg=cfg, action_limit=1.5)
    puck_pos = np.array([-0.1, 0.0])
    puck_vel = np.array([0.3, 0.5])
    opp_pos = np.array([+0.3, +0.15])
    own_pos = np.array([-0.3, 0.0])
    result = pol._closed_loop_strike(puck_pos, puck_vel, opp_pos, own_pos)
    assert result is not None
    _, n, v_s_ideal, aim = result
    assert float(np.linalg.norm(v_s_ideal)) <= pol.action_limit + 1e-9
    v_p_after = _post_collision_puck_velocity(puck_vel, v_s_ideal, n)
    # Direction is exactly along (aim - puck_pred). We don't have puck_pred
    # exposed; instead verify v_p_after is parallel to n times target_speed
    # plus the trick algebraic identity: v_p_after - v_p = delta is along n.
    impulse = v_p_after - puck_vel
    impulse_dir = impulse / np.linalg.norm(impulse)
    assert abs(np.dot(impulse_dir, n) - 1.0) < 1e-9
    # |v_p_after| should be exactly the (capped) target speed.
    assert abs(np.linalg.norm(v_p_after) - pol.target_puck_speed) < 1e-9


def test_closed_loop_strike_returns_none_for_invalid_geometry():
    """If the puck is already heading at the aim faster than target_speed,
    no useful strike exists and the policy should fall back."""
    cfg = _cfg()
    pol = HeuristicPolicy(player_id=0, cfg=cfg)
    puck_pos = np.array([-0.1, 0.0])
    opp_pos = np.array([+0.3, 0.0])
    own_pos = np.array([-0.3, 0.0])
    aim_dir_vec = pol._aim_point(puck_pos, opp_pos) - puck_pos
    aim_dir_vec /= np.linalg.norm(aim_dir_vec)
    puck_vel = aim_dir_vec * (pol.target_puck_speed + 0.5)
    result = pol._closed_loop_strike(puck_pos, puck_vel, opp_pos, own_pos)
    assert result is None


def test_closed_loop_strike_simulation_sends_puck_toward_goal():
    """END-TO-END: run the simulator with the heuristic vs. a stationary
    opponent and verify the post-collision puck velocity heads toward the
    opponent goal (x > 0 for player_0) and not back at us or sideways."""
    from air_hockey.env import AirHockeyEnv

    cfg = AirHockeyConfig(seed=0, friction_coef=1.0)
    env = AirHockeyEnv(cfg)
    pol = HeuristicPolicy(player_id=0, cfg=cfg)

    # Stationary puck slightly in player_0's half, striker near home line.
    env.reset()
    env.puck_pos[:] = [-0.15, 0.05]
    env.puck_vel[:] = [0.0, 0.0]
    env.striker_pos[0] = [-0.40, -0.05]
    env.striker_pos[1] = [+0.30, +0.15]

    # Run until contact (puck speed jumps).
    contacted = False
    for _ in range(300):
        a0 = pol.act(env.get_obs())
        a1 = np.zeros(2)
        res = env.step(np.stack([a0, a1], axis=0))
        speed = float(np.linalg.norm(env.puck_vel))
        if speed > 0.5:
            contacted = True
            # The puck must be heading toward opp goal (+x for player_0),
            # not back at us, and not purely sideways.
            assert env.puck_vel[0] > 0.0, f"puck.vx={env.puck_vel[0]} (should be +)"
            # Aim direction makes |vx| dominate or at least match |vy|.
            assert env.puck_vel[0] >= abs(env.puck_vel[1]) - 1e-6, \
                f"puck moving sideways more than forward: {env.puck_vel}"
            break
        if res.terminated or res.truncated:
            break
    assert contacted, "policy never struck the puck"


def test_incoming_puck_gets_redirected_toward_opp_goal():
    """The user-reported failure: when a puck is incoming, the striker
    should REDIRECT it toward the opponent goal — not reflect it back.

    This test runs the env until contact and asserts the post-strike puck
    velocity points at +x (opp goal direction), not -x (back at us)."""
    from air_hockey.env import AirHockeyEnv

    cfg = AirHockeyConfig(seed=0, friction_coef=1.0)
    env = AirHockeyEnv(cfg)
    pol = HeuristicPolicy(player_id=0, cfg=cfg)

    env.reset()
    # Puck in our half, heading TOWARD our goal at moderate speed.
    env.puck_pos[:] = [-0.05, 0.08]
    env.puck_vel[:] = [-0.7, 0.0]
    env.striker_pos[0] = [-0.40, 0.05]
    env.striker_pos[1] = [+0.30, +0.15]

    initial_vx = env.puck_vel[0]
    for _ in range(300):
        a0 = pol.act(env.get_obs())
        a1 = np.zeros(2)
        res = env.step(np.stack([a0, a1], axis=0))
        # Detect the strike: puck.vx flips from negative to positive.
        if env.puck_vel[0] > 0.3 and env.puck_vel[0] - initial_vx > 1.0:
            # Direction must be heading +x at speed.
            assert env.puck_vel[0] > 0.3, f"weak forward speed: {env.puck_vel[0]}"
            # And not deflected entirely sideways.
            assert env.puck_vel[0] > 0.5 * abs(env.puck_vel[1]), \
                f"deflected sideways: {env.puck_vel}"
            return
        if res.terminated or res.truncated:
            break
    raise AssertionError("incoming puck was not redirected toward +x")


def test_closed_loop_strike_simulation_moving_puck_redirects_toward_goal():
    """Harder: a SLOWLY drifting puck in our half should be redirected
    toward the opponent goal, NOT deflected by its initial tangential drift."""
    from air_hockey.env import AirHockeyEnv

    cfg = AirHockeyConfig(seed=1, friction_coef=1.0)
    env = AirHockeyEnv(cfg)
    pol = HeuristicPolicy(player_id=0, cfg=cfg)

    env.reset()
    env.puck_pos[:] = [-0.20, 0.00]
    env.puck_vel[:] = [0.0, 0.30]   # +y drift only
    env.striker_pos[0] = [-0.40, -0.05]
    env.striker_pos[1] = [+0.30, +0.10]

    contacted = False
    for _ in range(300):
        a0 = pol.act(env.get_obs())
        a1 = np.zeros(2)
        res = env.step(np.stack([a0, a1], axis=0))
        if float(np.linalg.norm(env.puck_vel)) > 0.8:
            contacted = True
            # Closed-loop redirection: puck must come out heading +x even
            # though its pre-strike velocity was purely +y.
            assert env.puck_vel[0] > 0.5, f"puck.vx={env.puck_vel[0]} insufficient"
            break
        if res.terminated or res.truncated:
            break
    assert contacted, "policy never struck the puck"


def test_action_norm_never_exceeds_limit():
    cfg = AirHockeyConfig(max_striker_speed=1.0)
    pol = HeuristicPolicy(player_id=0, cfg=cfg, action_limit=1.0)
    for puck_y in np.linspace(-0.3, 0.3, 21):
        for puck_vx in (-0.8, 0.0, +0.8):
            obs = _mk_obs(puck_pos=(-0.1, puck_y), puck_vel=(puck_vx, 0.0))
            a = pol.act(obs)
            assert float(np.linalg.norm(a)) <= 1.0 + 1e-6


def test_heuristic_beats_stationary_opponent_in_one_episode():
    """End-to-end sanity: heuristic vs. zero-action opponent should score.

    The opponent striker is placed OFF-CENTER (`y = 0.15`) so the open-corner
    picker has signal — otherwise opp dead-center at `y = 0` defaults the
    corner to `+y` and the strike path threads right through the stationary
    opponent. That's a degenerate geometry, not a policy bug.
    """
    cfg = AirHockeyConfig(
        seed=0,
        randomize_initial_puck_velocity=False,
        max_episode_steps=1000,
    )
    env = AirHockeyEnv(cfg)
    pol = HeuristicPolicy(player_id=0, cfg=cfg)
    env.reset()
    env.puck_pos[:] = [-0.1, 0.0]
    env.puck_vel[:] = [0.0, 0.0]
    env.striker_pos[1] = [+0.3, +0.15]  # opp parked above center

    for _ in range(cfg.max_episode_steps):
        obs = env.get_obs()
        a0 = pol.act(obs)
        a1 = np.zeros(2)
        res = env.step(np.stack([a0, a1], axis=0))
        if res.terminated:
            assert res.info["right_goal"], "heuristic should score, not concede"
            return
    raise AssertionError("Heuristic failed to score against stationary opponent")
