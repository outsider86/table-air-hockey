# Architecture

Module-by-module reference. Read [`README.md`](README.md) first for the
overview; this doc focuses on interfaces, data flow, and design choices.

## Table of contents

1. [Simulator (`air_hockey.env`)](#1-simulator-air_hockeyenv)
2. [Physics (`air_hockey.physics`)](#2-physics-air_hockeyphysics)
3. [Trajectory prediction](#3-trajectory-prediction-air_hockeyphysicsprediction)
4. [History buffer](#4-history-buffer-air_hockeyhistory)
5. [Policies](#5-policies-air_hockeypolicies)
6. [Closed-loop strike solver](#6-closed-loop-strike-solver)
7. [Heuristic phase machine](#7-heuristic-phase-machine)
8. [Anti-oscillation mechanisms](#8-anti-oscillation-mechanisms)
9. [YAML loaders](#9-yaml-loaders-air_hockeyloader)
10. [Rendering](#10-rendering-air_hockeyrendering)
11. [Gym wrapper](#11-gym-wrapper-air_hockeygym_env)
12. [Data shapes cheat sheet](#12-data-shapes-cheat-sheet)

---

## 1. Simulator (`air_hockey/env.py`)

`AirHockeyEnv` holds the entire state of a single match. All arrays are
numpy, all shapes are unbatched.

```python
puck_pos:       np.ndarray  shape (2,)
puck_vel:       np.ndarray  shape (2,)
striker_pos:    np.ndarray  shape (2, 2)   [player_idx, xy]
striker_vel:    np.ndarray  shape (2, 2)
step_count:     int
_stall_counter: int
history:        History
```

`get_obs()` returns a dict of **copies** so external callers can't
mutate the env's internal state.

### Per-step pipeline (`step(action)`)

```
1. Clamp commanded striker velocity to max_striker_speed (L2 norm).
2. Integrate striker pos += vel * dt; clamp to legal regions
   (per-side half-table + forward-limit line + side walls).
3. Integrate puck pos += vel * dt.
4. Apply viscous friction to puck velocity.
5. Resolve striker-puck collisions sequentially (in place).
6. Clamp puck speed to max_puck_speed.
7. Reflect off top/bottom + side walls; check both goal slots.
8. If terminated OR step_count >= max_episode_steps, auto-reset.
9. Check stall recovery: if `|puck.x| < striker_forward_limit_x`
   AND `|puck.vel| < puck_stall_speed` for `puck_stall_frames`
   consecutive steps, re-spawn the puck (strikers + step_count
   untouched, info["puck_respawned"] = True).
10. Append (puck_pos, striker_pos) to the history ring buffer.
```

`step()` returns a `StepResult` (immutable dataclass) with the
post-step obs, scalar reward (+1 / -1 from player_0's perspective),
`terminated`, `truncated`, and an `info` dict carrying
`{left_goal, right_goal, puck_respawned}`.

`respawn_puck()` is exposed as a public method so callers can manually
trigger a puck-only reset without ending the episode.

### `AirHockeyConfig` (`config.py`)

Frozen dataclass; the YAML schema in `configs/physics.yaml` mirrors it
1-for-1. Notable fields beyond the obvious geometry / dynamics knobs:

```python
constrain_strikers_to_half_table: bool = True
striker_forward_limit_x: float = 0.10   # neutral-strip half-width
collision_mode: "direct_transfer" | "normal_impulse" = "direct_transfer"
striker_puck_restitution: float = 1.0   # e in elastic formula
puck_init_mode: "center" | "own_half" | "opp_half" = "center"
reset_puck_on_stall: bool = True
puck_stall_speed: float = 0.05
puck_stall_frames: int = 30
```

---

## 2. Physics (`air_hockey/physics/`)

### Collision (`collision.py`)

Both `direct_transfer` and `normal_impulse` share the same overlap
test (`dist < puck_r + striker_r`), position correction (push puck along
contact normal out of overlap), and sequential resolution. They differ
in the velocity update:

**`direct_transfer`** (default, elastic): closed-form result of
reflecting the puck's normal velocity component in the striker's frame
with restitution `e`:

```
new_puck_vel_n = (1 + e) * striker_vel_n - e * puck_vel_n
new_puck_vel_t = puck_vel_t
```

At `e = 1`:

* Stationary striker, incoming puck → puck reverses.
* Moving striker, stationary puck → puck flies off at `2 * v_s_n`.

**Approaching-only guard**: skip the update when
`puck_vel_n - striker_vel_n >= 0` (bodies separating). Prevents phantom
energy injection on already-separated contacts.

**`normal_impulse`**: impulse along the contact normal scaled by
`striker_puck_velocity_transfer`. Only applied when closing in.

### Integrator (`integrator.py`)

* `integrate_striker(pos, vel, cfg)` — Euler step on striker position.
  When `constrain_strikers_to_half_table=True`, clamp x to the per-side
  half-table further restricted by `striker_forward_limit_x`:
  `x in [-L/2+sr, -forward]` for player_0,
  `x in [+forward, +L/2-sr]` for player_1.
  Always clamp y to the play area.
* `apply_friction(v, cfg)` — `v_next = v * (1 - friction_coef * dt)`.
* `clip_puck_speed`, `clip_striker_velocity` — L2-norm caps.

### Wall + goal (`wall.py`)

Reflect off top/bottom + side walls in place; the slot
`|y| <= goal_width/2` on each end edge is a goal that returns
`GoalResult(left_goal, right_goal)`.

---

## 3. Trajectory prediction (`air_hockey/physics/prediction.py`)

The puck's position under viscous friction is a closed-form geometric
series (per-step decay), and the y axis can be **folded** through the
top/bottom walls to account for reflections.

* `predict_position_at_time(p, v, t, cfg)` — solves the integrated
  position; folds y into `[-W/2 + r, +W/2 - r]`.

* `predict_arrival_at_x(p, v, target_x, cfg)` — solves the closed-form
  decay equation for the time at which the puck crosses `target_x`.
  Returns an `ArrivalPrediction(t, y, vy_sign, bounces)` or `None` if:
  * the puck is moving away from `target_x`,
  * the puck is stationary,
  * friction would stop it before reaching `target_x`
    (we check the total reach `|vx| * dt / (1 - d)` against the
    distance),
  * arrival is more than `max_time` seconds away.

  Validated against the simulator in `tests/test_prediction.py`:
  predicted arrival time matches simulated arrival within one `dt`,
  including across a y-wall bounce.

The heuristic's passive-block fallback parks at the predicted
`(defense_x, y)`.

---

## 4. History buffer (`air_hockey/history.py`)

Circular buffer over the last `history_len = 256` frames of puck and
striker positions. `write` increments a monotonic index; `get_last_k(k)`
returns a copy of the k most recent frames in chronological order.

The env resets the buffer on every episode boundary and seeds it with
the spawn frame. Nothing in the heuristic consumes the buffer right now
(it reads `puck_vel` directly from the obs); it's preserved so future
policies (e.g. one that derives a smoothed velocity estimate from
multiple frames) can use it without changing the env.

---

## 5. Policies (`air_hockey/policies/`)

All policies inherit `BasePolicy(player_id)` and implement
`act(obs) -> np.ndarray of shape (2,)`. The action is a **table-frame**
velocity command — the policy is told its `player_id` at construction
time and figures out which side to play.

| Class             | Purpose |
|-------------------|---------|
| `RandomPolicy`    | uniform-random velocity baseline |
| `KeyboardPolicy`  | command fed by the browser renderer |
| `HeuristicPolicy` | the multi-turn rule-based policy |

Driver loops (`PolicyDuelRunner`, `benchmark_policy.py`, tests) stack
the two players' actions into a `(2, 2)` array and pass it to
`env.step`.

---

## 6. Closed-loop strike solver

The core of the heuristic. Formulated as a constrained optimization in
two scalar variables:

```
variables:   striker velocity v_s,  target post-collision puck speed s
collision:   v_p' = v_p + 2 * ((v_s - v_p) . n) * n
boundary:    v_p' parallel to aim_dir,  v_p' = aim_dir * s
bounds:      |v_s| <= action_limit,  s > 0
```

The unique `v_s` satisfying collision + boundary together is
`v_s = (v_p + v_p_desired) / 2` with contact normal
`n = (v_p_desired - v_p) / |v_p_desired - v_p|`. Proof:

```
v_s - v_p                = (v_p_desired - v_p) / 2  =  delta / 2
(v_s - v_p) . n          = |delta| / 2                (delta parallel to n)
v_p + 2 * |delta|/2 * n  = v_p + delta             =  v_p_desired   OK
```

Substituting `v_p_desired = aim_dir * s` and decomposing
`v_s = (v_p_aim + s)/2 * aim_dir + v_p_perp/2 * perp(aim_dir)`:

```
|v_s|^2 = ((v_p_aim + s)^2 + v_p_perp^2) / 4
```

Setting `|v_s|^2 <= action_limit^2` and solving for `s`:

```
(v_p_aim + s)^2  <=  4 * action_limit^2  -  v_p_perp^2
s_max            =  -v_p_aim + sqrt(4 * action_limit^2 - v_p_perp^2)
```

**Feasibility**: `4 * action_limit^2 > v_p_perp^2`, i.e. the puck's
tangential drift must be strictly less than `2 * action_limit`.
Otherwise no `v_s` can both cancel that drift and stay within the
budget — solver returns `None`, the caller falls back to passive block.

The solver returns
`(striker_target, n, v_s_ideal, aim_point)` where:

* `s = min(target_puck_speed, s_max)`
* `v_s_ideal = (v_p + aim_dir * s) / 2`  (guaranteed `|.| <= action_limit`)
* `striker_target = puck_pred - n * (contact_dist + strike_offset)`
* `puck_pred = puck_pos + puck_vel * tau` (lead-the-puck;
  `tau = travel_to_strike_target / action_limit`)

### Wall-bank attacks

The solver doesn't know or care about wall bounces. `_aim_point` is
free to return any point in the plane; the closed-form solution still
holds. For `attack_behavior="wall"` the aim point is the **mirror** of
the real open corner across the same-side top/bottom wall (at
`y = sign * (W/2 - puck_radius)`). By the law of reflection, a straight
puck trajectory toward this virtual point bounces once on that wall and
arrives at the real corner.

---

## 7. Heuristic phase machine

`HeuristicPolicy.act(obs)`:

```
puck_pos, puck_vel = obs["puck_pos"], obs["puck_vel"]
in_own       = (attack_sign * puck.x) < 0
incoming     = (attack_sign * puck.vx) < -hysteresis
outgoing     = (attack_sign * puck.vx) > +hysteresis

phase:
    incoming                 -> DEFEND
    outgoing & in_own        -> RECOVER
    outgoing & ~in_own       -> READY
    ~moving & in_own         -> STRIKE
    ~moving & ~in_own        -> READY
```

Per-phase target + action:

| Phase   | Action |
|---------|--------|
| DEFEND  | `_strike_action`: closed-loop redirect at the predicted contact point. If solver infeasible, fall back to passive block at the defense line. |
| STRIKE  | `_strike_action`: closed-loop redirect at the lead-corrected approach point. If solver infeasible, hold at the ready line. |
| RECOVER | Move toward the home line on own side, y-tracking the puck. |
| READY   | Same as RECOVER (kept distinct for future asymmetric tuning). |

`_strike_action` chains the solver with:

* **EMA target smoothing** —
  `smoothed = alpha * raw + (1 - alpha) * previous_smoothed`. Damps
  high-frequency target wobble from per-tick `puck_pred` shifts.

* **Hysteresis on the chase <-> strike-drive transition** — enter
  strike-drive at `to_target < approach_tol`, stay in until
  `to_target > 5 * approach_tol`. Without this, the strike command
  sends the striker past the target each tick, then chase pulls it
  back; the result is visible oscillation in front of the puck.

* **Chase-line safety check** in `_chase_avoiding_puck` — project the
  puck onto the chase line; if its closest approach is within
  `contact_dist`, sidestep purely in y away from the puck instead.

### Aim picker

`_real_aim_point(puck, opp)` returns the real open goal corner — the
y-side **opposite** the opponent striker. If the opponent's y is near
zero, it falls back to the puck's y sign.

`_aim_point(puck, opp)` wraps `_real_aim_point` and applies the
attack-behavior mirror for `wall` shots.

`_strike_open_sign` (locked at the rising edge into a strike attempt)
overrides the per-tick corner-pick during a strike, so the aim doesn't
flip when the opponent crosses `y = 0`.

### `last_debug` snapshot

Each `act()` call writes `policy.last_debug` with phase, target, aim
point, and (when defending) the `ArrivalPrediction`. The browser
renderer overlays this on the canvas as `+` markers.

---

## 8. Anti-oscillation mechanisms

Four pieces of state, all bound to a single strike attempt (set on the
rising edge into `{DEFEND, STRIKE}`, cleared on phase exit by
`_update_attack_choice`):

| State | Without it … |
|---|---|
| `_strike_open_sign` | Aim corner flips each tick if opp hovers near `y=0`; contact normal flips; striker oscillates chasing a target that won't sit still. |
| `_effective_attack` | For `attack_behavior="random"`, the coin would be re-flipped each tick — wall and direct aim points would alternate, jittering the strike. |
| `_smoothed_target` | Raw `puck_pred` shifts each tick from friction + integration noise; the chase command flickers in direction. |
| `_in_strike_drive` | Striker overshoots the strike target in one tick, reverts to CHASE, retreats, re-enters STRIKE-DRIVE, overshoots again. Worst offender. |

---

## 9. YAML loaders (`air_hockey/loader.py`)

Two functions:

```python
load_physics_config(path) -> AirHockeyConfig
load_heuristic_policy(path, cfg) -> HeuristicPolicy
```

Both call `yaml.safe_load` on the file, validate that the result is a
mapping, and pass the dict as kwargs to the dataclass / constructor.

The loaders rely on the constructors themselves to reject unknown keys
(via `TypeError`), and on
`tests/test_loader.py::test_bundled_yamls_match_dataclass_defaults` /
`test_bundled_player_yamls_match_constructor_kwargs` to catch silent
drift between the YAML and the Python schema.

---

## 10. Rendering (`air_hockey/rendering/`)

`server.build_app(runner)` returns a FastAPI app that serves the
static HTML/JS frontend and a `/ws` WebSocket. Each tick the server
calls `runner.step_once()` and forwards the snapshot to the browser.

**Caching**: every response carries `Cache-Control: no-store`, and the
`/` endpoint rewrites `index.html` to point at
`/static/app.js?v=<startup_timestamp>` so a server restart forces a
fresh JS fetch even on browsers that ignore the no-cache headers.

`runners.py` defines three runners with a common surface
(`fps`, `step_once()`, `update_action()`):

| Class               | Left action          | Right action         | Keyboard? |
|---------------------|----------------------|----------------------|-----------|
| `KeyboardRunner`    | WASD via browser     | Arrow keys           | Yes       |
| `PolicyDuelRunner`  | `left_policy.act()`  | `right_policy.act()` | Ignored   |
| `MixedRunner`       | Keyboard or policy   | Policy or keyboard   | One side  |

The frontend (`web/app.js`) draws the table, center line, goal slots,
puck trail, strikers, puck, debug target/aim markers, and — drawn last
so they overlay everything — the **bold white dashed forward-limit
lines** at `x = +-table.forward_limit_x`.

---

## 11. Gym wrapper (`air_hockey/gym_env.py`)

`AirHockeyGymEnv` is a thin `gymnasium.Env` wrapper around
`AirHockeyEnv` where the agent controls player_0 and a caller-supplied
`opponent(obs)` function controls player_1 (default: a stationary
striker). Provided for compatibility with Gym-based tooling; the
package's own scripts never go through it.

`gymnasium` is an optional dependency — importing `air_hockey` does NOT
require it; only constructing `AirHockeyGymEnv` does.

---

## 12. Data shapes cheat sheet

```
Action sent to env.step:           (2, 2)   [player_idx, xy]
Observation dict:
    puck_pos        (2,)
    puck_vel        (2,)
    striker_pos     (2, 2)
    striker_vel     (2, 2)

History.get_last_k(k):
    puck_pos        (k, 2)
    striker_pos     (k, 2, 2)

Policy.act(obs):                   (2,)     [vx, vy] table frame
HeuristicPolicy.last_debug:        HeuristicDebug(phase, target, aim_point, intercept)
ArrivalPrediction:                 (t, y, vy_sign, bounces)
```
