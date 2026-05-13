"""Multi-turn heuristic air-hockey policy.

A single-file rule-based striker controller that sustains play across
many rallies. The policy operates directly in the table frame (no
canonical mirroring); `player_id` controls which side and which goal
we defend / attack.

DESIGN
------

Each tick the policy picks one of four phases and emits a velocity
command toward a phase-specific target:

  DEFEND  — puck is in our half and heading toward our goal.
            Compute where the puck will cross our defense line using
            friction + side-wall reflections; park there to block.
            When the puck is very close, drive into it for a return kick.

  STRIKE  — puck is reachable, near-stationary or moving with us, and
            we have an offensive opening.
            Aim at the open corner of the opponent goal (the corner
            furthest from the opponent striker's y), place an
            "approach point" behind the puck on that aim line, and
            drive through. If the chase line would clip the puck the
            wrong way, sidestep first.

  RECOVER — we just struck the puck and it's heading away. Pull back
            toward a defensive ready position to handle the return.

  READY   — puck is in the opponent's half and not threatening, or the
            game just reset. Track the puck's y to be ready to either
            defend (if it bounces back) or attack (if it returns slow).

PHASE SELECTION is deterministic from the puck state plus a tiny
amount of internal hysteresis (we remember the previous phase so we
don't flicker between STRIKE and DEFEND when the puck is near v_x = 0).

ALL ACTIONS are produced as a velocity vector clamped to
`action_limit`. The policy never modifies the env state — it only
reads `obs` and returns the desired striker velocity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from air_hockey.config import AirHockeyConfig
from air_hockey.physics.prediction import (
    ArrivalPrediction,
    predict_arrival_at_x,
)
from air_hockey.policies.base import BasePolicy


# Internal phase labels — exported for tests and debug overlays.
PHASE_DEFEND = "DEFEND"
PHASE_STRIKE = "STRIKE"
PHASE_RECOVER = "RECOVER"
PHASE_READY = "READY"


@dataclass(frozen=True)
class HeuristicDebug:
    """Optional per-step introspection so tests + the renderer can see
    why the policy did what it did."""

    phase: str
    target: np.ndarray          # the position the policy is heading toward
    aim_point: np.ndarray       # where on the opponent goal we're aiming
    intercept: Optional[ArrivalPrediction]  # filled when DEFEND-ing


class HeuristicPolicy(BasePolicy):
    """Multi-turn rule-based air-hockey policy.

    Parameters
    ----------
    player_id : int
        0 (left) or 1 (right).
    cfg : AirHockeyConfig
        Geometry + dynamics. Needed to predict puck trajectories and to
        respect striker bounds.
    action_limit : float | None
        Velocity cap; defaults to ``cfg.max_striker_speed``.
    defense_x_frac : float
        Where to sit when defending, as a fraction of own half-length
        from own goal (0 = on the goal line, 1 = centerline). 0.20 puts
        the striker close to the goal but with room to react.
    ready_x_frac : float
        Where to wait when the puck is in the opponent half (same scale).
    strike_offset : float
        Extra distance behind the puck (beyond contact_dist) where the
        "approach point" sits. Larger = more wind-up before striking.
    approach_tol : float
        Distance to the approach point at which we switch from chase to
        through-strike.
    recover_speed_threshold : float
        Below this puck speed (m/s), RECOVER ends and we transition to
        READY. Stops the policy from sliding all the way to home base
        when the puck has already lost most of its energy.
    open_corner_margin : float
        Distance from the goal's exact corner that we aim at. Aiming
        precisely at the post gives near-zero margin for collision
        randomness; a small inset margin trades off precision for
        robustness.
    """

    name = "heuristic"

    # Policy-level speed ceiling. This is independent of (and intentionally
    # lower than) `cfg.max_striker_speed`: the env caps any commanded
    # velocity at the bigger number, but the heuristic itself never asks
    # for more than `DEFAULT_MAX_SPEED`. Lower cap = more controllable +
    # more realistic strikes. Override per-instance via `action_limit=`.
    DEFAULT_MAX_SPEED: float = 1.0

    # Valid attack behaviors.
    ATTACK_BEHAVIORS = ("direct", "wall", "random")

    def __init__(
        self,
        player_id: int,
        cfg: AirHockeyConfig,
        *,
        action_limit: Optional[float] = None,
        defense_x_frac: float = 0.20,
        ready_x_frac: float = 0.30,
        strike_offset: float = 0.02,
        approach_tol: float = 0.02,
        recover_speed_threshold: float = 0.3,
        open_corner_margin: float = 0.04,
        phase_hysteresis_speed: float = 0.05,
        target_puck_speed: float = 2.5,
        attack_behavior: str = "direct",
        random_seed: Optional[int] = None,
        target_smoothing_alpha: float = 0.35,
    ) -> None:
        super().__init__(player_id)
        self.cfg = cfg
        # Cap at min(requested, env cap) so we never command something the
        # env will silently clip.
        env_cap = cfg.max_striker_speed
        requested = action_limit if action_limit is not None else self.DEFAULT_MAX_SPEED
        self.action_limit = float(min(requested, env_cap))
        # Closed-loop strike: target post-collision puck speed (m/s). Caps
        # at the env's puck-speed ceiling.
        self.target_puck_speed = float(min(target_puck_speed, cfg.max_puck_speed))

        # Attack flavor — controls how :meth:`_aim_point` chooses the strike
        # target.
        #   "direct" : aim at the open corner of the opponent goal.
        #   "wall"   : aim at the MIRROR of the open corner across the
        #              same-side top/bottom wall. By the law of reflection,
        #              a puck launched at this virtual point bounces off
        #              that wall exactly once and arrives at the real
        #              corner — a one-bounce bank shot, computed with zero
        #              changes to the closed-loop solver.
        #   "random" : per strike attempt, randomly pick "direct" or "wall".
        #              The choice is cached for the duration of the attack
        #              so the aim doesn't jitter between ticks.
        if attack_behavior not in self.ATTACK_BEHAVIORS:
            raise ValueError(
                f"attack_behavior must be one of {self.ATTACK_BEHAVIORS}, got {attack_behavior!r}"
            )
        self.attack_behavior = str(attack_behavior)
        self._rng = np.random.default_rng(random_seed)
        # Active choice for the current strike attempt; reset to None
        # whenever the phase machine leaves a strike phase.
        self._effective_attack: Optional[str] = None
        # Locked open-corner sign for the current strike attempt. Without
        # this lock, `_real_aim_point` would re-pick the corner each tick
        # based on the opponent's current y — if the opponent hovers near
        # y=0 (or moves), the corner flips, the contact normal flips, and
        # the striker oscillates chasing a target that won't sit still.
        self._strike_open_sign: Optional[float] = None
        # EMA smoothing on the strike target across ticks. Each tick the
        # closed-loop solver produces a fresh strike target (sensitive to
        # tiny puck_vel changes from friction + integration). Blending the
        # new target with the previous one damps high-frequency wobble
        # without adding the lag of action-level smoothing.
        self.target_smoothing_alpha = float(target_smoothing_alpha)
        self._smoothed_target: Optional[np.ndarray] = None
        # Hysteresis on the chase->strike-drive transition. Once we're
        # "in position" (within approach_tol), driving at v_s_ideal sends
        # the striker FORWARD through the strike target toward the puck.
        # Without hysteresis, the next tick the striker is past the target
        # and we flip back to chase (which goes backward, away from the
        # puck). That ping-pong is a major oscillation source.
        # `_in_strike_drive` latches True once we enter the strike-drive
        # and only flips back when the chase target moves far away (which
        # happens naturally after the collision sends the puck away).
        self._in_strike_drive: bool = False
        self.defense_x_frac = float(defense_x_frac)
        self.ready_x_frac = float(ready_x_frac)
        self.strike_offset = float(strike_offset)
        self.approach_tol = float(approach_tol)
        self.recover_speed_threshold = float(recover_speed_threshold)
        self.open_corner_margin = float(open_corner_margin)
        self.phase_hysteresis_speed = float(phase_hysteresis_speed)

        # Derived bounds — these MUST match the integrator's clamps in
        # `air_hockey.physics.integrator.integrate_striker`. If the policy's
        # target lies outside this range the controller will spin chasing
        # an unreachable point; we conservatively clamp targets ourselves.
        half_l = cfg.table_length / 2
        sr = cfg.striker_radius
        forward = max(cfg.striker_forward_limit_x, sr) if cfg.constrain_strikers_to_half_table else sr
        if self.player_id == 0:
            self.x_min = -half_l + sr
            self.x_max = -forward
        else:
            self.x_min = +forward
            self.x_max = +half_l - sr
        half_w = cfg.table_width / 2
        self.y_min = -half_w + sr
        self.y_max = half_w - sr
        self.contact_dist = cfg.puck_radius + cfg.striker_radius

        # Internal phase memory for hysteresis.
        self._prev_phase: str = PHASE_READY
        self.last_debug: Optional[HeuristicDebug] = None

    def reset(self) -> None:
        self._prev_phase = PHASE_READY
        self._effective_attack = None
        self._strike_open_sign = None
        self._smoothed_target = None
        self._in_strike_drive = False
        self.last_debug = None

    # ---------------- geometry helpers ----------------

    def _own_goal_x(self) -> float:
        half_l = self.cfg.table_length / 2
        return -half_l if self.player_id == 0 else +half_l

    def _opp_goal_x(self) -> float:
        half_l = self.cfg.table_length / 2
        return +half_l if self.player_id == 0 else -half_l

    def _defense_line_x(self) -> float:
        """x of the defense parking line, just in front of our goal.

        Clamped to the legal striker x range so the target stays reachable
        even when `striker_forward_limit_x` carves out an aggressively
        large no-mallet strip in the middle.
        """
        own = self._own_goal_x()
        x = own + self.attack_sign * self.defense_x_frac * (self.cfg.table_length / 2)
        return float(np.clip(x, self.x_min, self.x_max))

    def _ready_line_x(self) -> float:
        """x of the ready/home line, further out than the defense line."""
        own = self._own_goal_x()
        x = own + self.attack_sign * self.ready_x_frac * (self.cfg.table_length / 2)
        return float(np.clip(x, self.x_min, self.x_max))

    def _puck_is_in_own_half(self, puck_pos: np.ndarray) -> bool:
        return self.attack_sign * puck_pos[0] < 0.0

    def _puck_heading_to_own_goal(self, puck_vel: np.ndarray) -> bool:
        # Player 0 defends -x: incoming means vx < 0. Player 1 defends +x: vx > 0.
        return self.attack_sign * puck_vel[0] < -self.phase_hysteresis_speed

    def _puck_heading_to_opp_goal(self, puck_vel: np.ndarray) -> bool:
        return self.attack_sign * puck_vel[0] > self.phase_hysteresis_speed

    def _clip_to_table(self, target: np.ndarray) -> np.ndarray:
        return np.array(
            [
                np.clip(target[0], self.x_min, self.x_max),
                np.clip(target[1], self.y_min, self.y_max),
            ]
        )

    # ---------------- aim picker ----------------

    def _real_aim_point(self, puck_pos: np.ndarray, opp_pos: np.ndarray) -> np.ndarray:
        """Open corner of the real opponent goal (no mirroring).

        If a strike attempt is in progress (`_strike_open_sign` is set),
        use the locked open-corner sign — this prevents the aim from
        flipping mid-strike if the opponent crosses y=0 or wiggles. When
        called outside a strike attempt (debug / loose queries) the sign
        is computed fresh from the current obs.
        """
        opp_goal_x = self._opp_goal_x()
        half_goal = self.cfg.goal_width / 2
        if self._strike_open_sign is not None:
            open_sign = self._strike_open_sign
        else:
            open_sign = self._compute_open_sign(puck_pos, opp_pos)
        target_y = open_sign * (half_goal - self.open_corner_margin)
        return np.array([opp_goal_x, target_y])

    def _aim_point(self, puck_pos: np.ndarray, opp_pos: np.ndarray) -> np.ndarray:
        """Return the aim point the solver should target this tick.

        For "direct" attacks this is the real open corner. For "wall"
        attacks it's the MIRROR of the real corner across the wall on the
        same side as the corner — by the law of reflection, a puck
        launched along the puck->virtual line bounces off that wall once
        and arrives at the real corner. The solver and the rest of the
        policy don't know or care; the wall bank emerges from the geometry.

        For "random" the active behavior is cached in `self._effective_attack`
        for the duration of the current strike attempt (refreshed in
        :meth:`act` when entering a strike phase).
        """
        real_aim = self._real_aim_point(puck_pos, opp_pos)
        behavior = self._effective_attack or self.attack_behavior
        if behavior != "wall":
            return real_aim
        # Mirror across the wall on the same side as the open corner. That
        # side is OPPOSITE the opponent striker, so a one-bounce bank shot
        # curls around the opponent rather than into them.
        half_w = self.cfg.table_width / 2
        pr = self.cfg.puck_radius
        sign = float(np.sign(real_aim[1])) if real_aim[1] != 0.0 else 1.0
        wall_y = sign * (half_w - pr)
        virtual_y = 2.0 * wall_y - float(real_aim[1])
        return np.array([float(real_aim[0]), virtual_y])

    # ---------------- DEFEND (passive-block fallback) ----------------

    def _defend_target(
        self,
        puck_pos: np.ndarray,
        puck_vel: np.ndarray,
    ) -> tuple[np.ndarray, Optional[ArrivalPrediction]]:
        """Passive intercept: park on the defense line at the predicted
        arrival y. Only used when the closed-loop redirect is infeasible
        (puck moving too fast for the striker to set up an aimed strike)."""
        defense_x = self._defense_line_x()
        intercept = predict_arrival_at_x(puck_pos, puck_vel, defense_x, self.cfg)
        if intercept is None:
            target_y = float(np.clip(puck_pos[1], self.y_min, self.y_max))
        else:
            target_y = float(np.clip(intercept.y, self.y_min, self.y_max))
        return np.array([defense_x, target_y]), intercept

    # ---------------- shared closed-loop strike action ----------------

    def _strike_action(
        self,
        puck_pos: np.ndarray,
        puck_vel: np.ndarray,
        opp_pos: np.ndarray,
        own_pos: np.ndarray,
    ) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Produce an action that drives the closed-loop strike.

        Returns (action, striker_target, aim) or None when no useful strike
        is computable. Caller falls back to passive block in that case.
        """
        result = self._closed_loop_strike(puck_pos, puck_vel, opp_pos, own_pos)
        if result is None:
            return None
        striker_target, n, v_s_ideal, aim = result
        # EMA smoothing on the strike target. The raw target wobbles each
        # tick from friction + integration noise; chasing the smoothed
        # target gives the striker a stable point to converge to.
        alpha = self.target_smoothing_alpha
        if 0.0 < alpha < 1.0 and self._smoothed_target is not None:
            striker_target = (
                alpha * striker_target + (1.0 - alpha) * self._smoothed_target
            )
            striker_target = self._clip_to_table(striker_target)
        self._smoothed_target = striker_target.copy()

        # Hysteresis: enter strike-drive at `approach_tol`, stay in it until
        # the chase target is significantly far away. After the collision,
        # the puck departs, the recomputed target follows, distance grows,
        # and we drop back to chase naturally.
        to_target_dist = float(np.linalg.norm(striker_target - own_pos))
        exit_tol = 5.0 * self.approach_tol
        if self._in_strike_drive:
            if to_target_dist > exit_tol:
                self._in_strike_drive = False
        elif to_target_dist < self.approach_tol:
            self._in_strike_drive = True

        if self._in_strike_drive:
            action = v_s_ideal.copy()
        else:
            action = self._chase_avoiding_puck(own_pos, puck_pos, striker_target)
        return action, striker_target, aim

    # ---------------- STRIKE (closed-loop) ----------------

    def _closed_loop_strike(
        self,
        puck_pos: np.ndarray,
        puck_vel: np.ndarray,
        opp_pos: np.ndarray,
        own_pos: np.ndarray,
    ) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Solve for the strike that sends the puck straight at the goal.

        Formulated as a constrained optimization:

            variables:   striker velocity v_s,  target puck speed s
            collision:   v_p' = v_p + 2 * ((v_s - v_p) . n) * n
                         where n = (v_p' - v_p) / |v_p' - v_p|
            boundary:    v_p' parallel to aim_dir,  v_p' = aim_dir * s
            bounds:      |v_s| <= action_limit,   s > 0

        Driving v_s along n (open-loop) fails to cancel the puck's tangential
        drift. The correct closed-loop solution is
            v_s_ideal = (v_p + v_p_desired) / 2
        which makes the *relative* velocity v_s - v_p point along n; the
        elastic reflection in the striker frame then sends the puck along
        +n in the lab frame, exactly equal to v_p_desired.

        Plug in v_p_desired = aim_dir * s and decompose along aim and perp:
            |v_s|^2 = (v_p_aim + s)^2 / 4  +  v_p_perp^2 / 4
        with v_p_aim = v_p . aim_dir, v_p_perp = v_p . perp(aim_dir).
        The cap |v_s| <= action_limit gives the quadratic
            (v_p_aim + s)^2  <=  4 * action_limit^2 - v_p_perp^2
        Largest forward-going root is
            s_max = -v_p_aim + sqrt(4 * action_limit^2 - v_p_perp^2)
        Feasibility: 4*action_limit^2 > v_p_perp^2 (puck's tangential
        drift must be less than 2 * action_limit) AND s_max > 0.

        Returns (striker_target, n, v_s_ideal, aim_point) or None when the
        problem is infeasible. The returned v_s_ideal is guaranteed to
        satisfy |v_s_ideal| <= action_limit exactly, so no post-hoc clipping
        is needed in the caller.
        """
        # Lead-the-puck prediction (kinematic closed-loop on positioning).
        dist_to_puck = float(np.linalg.norm(puck_pos - own_pos))
        travel = max(0.0, dist_to_puck - self.contact_dist - self.strike_offset)
        tau = travel / max(self.action_limit, 1e-3)
        tau = min(tau, 0.4)
        puck_pred = puck_pos + puck_vel * tau

        aim = self._aim_point(puck_pred, opp_pos)
        aim_diff = aim - puck_pred
        aim_norm = float(np.linalg.norm(aim_diff))
        if aim_norm < 1e-6:
            return None
        aim_dir = aim_diff / aim_norm
        perp_aim = np.array([-aim_dir[1], aim_dir[0]])

        v_p_aim = float(np.dot(puck_vel, aim_dir))
        v_p_perp = float(np.dot(puck_vel, perp_aim))

        # Feasibility: the puck's tangential drift must lie strictly inside
        # +-2*action_limit, otherwise no v_s can cancel it within the budget.
        discriminant = 4.0 * self.action_limit ** 2 - v_p_perp ** 2
        if discriminant <= 0.0:
            return None
        s_max = -v_p_aim + float(np.sqrt(discriminant))
        if s_max <= 0.0:
            return None

        # Choose the largest target speed within the user's preferred ceiling.
        target_speed = float(min(self.target_puck_speed, s_max))
        if target_speed <= 0.0:
            return None

        v_p_desired = aim_dir * target_speed
        delta = v_p_desired - puck_vel
        delta_norm = float(np.linalg.norm(delta))
        if delta_norm < 1e-6:
            return None
        n = delta / delta_norm

        # Geometry check: n must point roughly from striker toward puck
        # (so the puck departs along +n, i.e., toward the aim).
        if float(np.dot(n, aim_dir)) <= 0.0:
            return None

        # Solver-derived closed-loop striker velocity. By construction,
        # |v_s_ideal| <= action_limit.
        v_s_ideal = 0.5 * (puck_vel + v_p_desired)

        striker_target = puck_pred - n * (self.contact_dist + self.strike_offset)
        striker_target = self._clip_to_table(striker_target)
        return striker_target, n, v_s_ideal, aim

    def _chase_avoiding_puck(
        self,
        own_pos: np.ndarray,
        puck_pos: np.ndarray,
        target: np.ndarray,
    ) -> np.ndarray:
        """Velocity command to reach `target` without bumping the puck the wrong way.

        If the straight-line chase would pass within contact_dist of the
        current puck position, sidestep in y first (purely y motion away
        from the puck) until cleared, then resume chase.
        """
        chase_vec = target - own_pos
        chase_len = float(np.linalg.norm(chase_vec))
        if chase_len < 1e-6:
            return np.zeros(2)
        chase_dir = chase_vec / chase_len

        # Closest point on chase line to the puck.
        to_puck = puck_pos - own_pos
        proj = float(np.dot(to_puck, chase_dir))
        proj_clamped = max(0.0, min(chase_len, proj))
        closest = own_pos + proj_clamped * chase_dir
        clearance = float(np.linalg.norm(puck_pos - closest))

        if clearance < self.contact_dist + 0.005:
            # Sidestep in y, away from the puck.
            dy = own_pos[1] - puck_pos[1]
            sign_y = 1.0 if dy >= 0.0 else -1.0
            return np.array([0.0, sign_y * self.action_limit])

        return chase_dir * self.action_limit

    # ---------------- top-level act ----------------

    def act(self, obs: dict) -> np.ndarray:
        puck_pos = obs["puck_pos"]
        puck_vel = obs["puck_vel"]
        own_pos = self.own_pos(obs)
        opp_pos = self.opp_pos(obs)
        puck_speed = float(np.linalg.norm(puck_vel))

        phase = self._pick_phase(puck_pos, puck_vel, puck_speed)
        # Manage the strike-attempt-scoped state (attack flavor, open
        # corner, smoothing) BEFORE we compute the action — the aim and
        # strike target both depend on it.
        self._update_attack_choice(phase, puck_pos, opp_pos)
        action, target, aim, intercept = self._act_for_phase(
            phase, puck_pos, puck_vel, own_pos, opp_pos
        )

        # Final safety clamp on the commanded velocity.
        speed = float(np.linalg.norm(action))
        if speed > self.action_limit:
            action = action * (self.action_limit / max(speed, 1e-12))

        self.last_debug = HeuristicDebug(
            phase=phase, target=target, aim_point=aim, intercept=intercept,
        )
        self._prev_phase = phase
        return action

    # Phases where we are actively trying to strike the puck. The attack
    # behavior is refreshed on the rising edge into this set.
    _STRIKE_PHASES = frozenset({PHASE_DEFEND, PHASE_STRIKE})

    def _compute_open_sign(self, puck_pos: np.ndarray, opp_pos: np.ndarray) -> float:
        """Pick the +/-1 open-corner sign — opposite to the opponent's y
        when they're meaningfully off-center, otherwise biased by the puck."""
        if abs(opp_pos[1]) > 0.05:
            return -float(np.sign(opp_pos[1]))
        if puck_pos[1] != 0.0:
            return float(np.sign(puck_pos[1]))
        return 1.0

    def _update_attack_choice(
        self,
        phase: str,
        puck_pos: np.ndarray,
        opp_pos: np.ndarray,
    ) -> None:
        """Manage per-strike-attempt state: attack flavor, open-corner sign,
        and the EMA target buffer. All three are bound to a single strike
        attempt — set on the rising edge into a strike phase, held across
        all consecutive strike ticks, cleared on phase exit. This keeps
        the strike target stable and prevents defensive oscillation when
        the opponent or puck-velocity wiggle would otherwise flip our aim.
        """
        is_strike = phase in self._STRIKE_PHASES
        if not is_strike:
            self._effective_attack = None
            self._strike_open_sign = None
            self._smoothed_target = None
            self._in_strike_drive = False
            return
        prev_in_strike = self._prev_phase in self._STRIKE_PHASES
        rising_edge = not prev_in_strike or self._effective_attack is None
        if rising_edge:
            # New strike attempt — sample attack flavor + lock open corner.
            if self.attack_behavior == "random":
                self._effective_attack = "wall" if self._rng.random() < 0.5 else "direct"
            else:
                self._effective_attack = self.attack_behavior
            self._strike_open_sign = self._compute_open_sign(puck_pos, opp_pos)
            self._smoothed_target = None  # reset EMA, will seed on next strike action

    def _pick_phase(
        self,
        puck_pos: np.ndarray,
        puck_vel: np.ndarray,
        puck_speed: float,
    ) -> str:
        """Phase decision tree, with hysteresis around v_x = 0."""
        in_own = self._puck_is_in_own_half(puck_pos)
        incoming = self._puck_heading_to_own_goal(puck_vel)
        outgoing = self._puck_heading_to_opp_goal(puck_vel)

        # If puck is racing toward our goal, defend, regardless of x.
        if incoming:
            return PHASE_DEFEND

        # Puck heading toward opp goal: we either just struck it (recover)
        # or it's already in the opp half (ready).
        if outgoing:
            if in_own:
                return PHASE_RECOVER
            return PHASE_READY

        # Puck is roughly idle (|vx| < hysteresis).
        if in_own:
            return PHASE_STRIKE
        return PHASE_READY

    def _act_for_phase(
        self,
        phase: str,
        puck_pos: np.ndarray,
        puck_vel: np.ndarray,
        own_pos: np.ndarray,
        opp_pos: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, Optional[ArrivalPrediction]]:
        aim = self._aim_point(puck_pos, opp_pos)

        if phase == PHASE_DEFEND:
            # Try the closed-loop redirect FIRST: solve for v_s that sends
            # the (incoming) puck back at the opponent goal instead of just
            # reflecting it.
            strike = self._strike_action(puck_pos, puck_vel, opp_pos, own_pos)
            if strike is not None:
                action, striker_target, aim = strike
                # Provide the intercept prediction for the debug overlay so the
                # canvas can still show where the puck would land if we missed.
                intercept = predict_arrival_at_x(
                    puck_pos, puck_vel, self._defense_line_x(), self.cfg
                )
                return action, striker_target, aim, intercept
            # Solver infeasible (puck tangential drift > 2*action_limit, or
            # no forward-going solution). Fall back to a passive block on
            # the defense line.
            target, intercept = self._defend_target(puck_pos, puck_vel)
            action = self._toward(own_pos, target)
            return action, target, aim, intercept

        if phase == PHASE_STRIKE:
            strike = self._strike_action(puck_pos, puck_vel, opp_pos, own_pos)
            if strike is not None:
                action, striker_target, aim = strike
                return action, striker_target, aim, None
            # Solver infeasible — hold at ready and let the situation evolve.
            target = np.array([self._ready_line_x(),
                               float(np.clip(puck_pos[1], self.y_min, self.y_max))])
            return self._toward(own_pos, target), target, aim, None

        if phase == PHASE_RECOVER:
            # Pull back toward the ready line. Once the puck is slow enough
            # OR has crossed centerline, transition naturally to READY.
            target = np.array([self._ready_line_x(), float(np.clip(puck_pos[1], self.y_min, self.y_max))])
            action = self._toward(own_pos, target)
            return action, target, aim, None

        # PHASE_READY
        target = np.array([self._ready_line_x(), float(np.clip(puck_pos[1], self.y_min, self.y_max))])
        action = self._toward(own_pos, target)
        return action, target, aim, None

    def _toward(self, pos: np.ndarray, target: np.ndarray) -> np.ndarray:
        """Saturated proportional control: move toward `target` at full speed
        unless we're already very close, in which case scale down to land on it."""
        diff = target - pos
        d = float(np.linalg.norm(diff))
        if d < 1e-6:
            return np.zeros(2)
        # Decelerate gracefully when within one tick of the target so we
        # don't overshoot. dt * speed = travel per step.
        max_travel = self.action_limit * self.cfg.dt
        if d < max_travel:
            return diff / self.cfg.dt
        return self.action_limit * diff / d
