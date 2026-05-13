# Table Air Hockey

A 2D air-hockey simulator and a rule-based policy that plays it.

This is a single-environment, single-CPU project. No RL, no torch, no batch
parallelism — just numpy. The goal is to get the **physics right** and to
build a **transparent, tunable rule-based opponent** that can sustain
multi-rally play.

The simulator and the policy are both wired up to YAML configs and to a
FastAPI + Canvas browser frontend, so you can play against the heuristic
with the keyboard or watch two heuristics duel each other.

---

## What's in here

* **Numpy single-env simulator** (`air_hockey.env.AirHockeyEnv`)
  Elastic striker-puck collision (closed-form, infinite-mass-striker
  reflection in the striker's frame), viscous friction, wall reflections,
  goal detection. Configurable forward-limit lines so neither mallet can
  cross into a neutral middle strip. Auto-respawns the puck if it dies
  inside that strip.

* **Closed-form puck-trajectory predictor**
  (`air_hockey.physics.prediction`). Given the current puck state, tells
  you where the puck will arrive at a target x line, accounting for
  friction and top/bottom wall reflections (the y axis is "folded"). The
  heuristic uses this for defensive interception.

* **Multi-turn heuristic policy** (`air_hockey.policies.HeuristicPolicy`)
  Four phases: `DEFEND` / `STRIKE` / `RECOVER` / `READY`. Both DEFEND and
  STRIKE run a closed-form **solver** that picks the striker velocity
  which, subject to the elastic collision equation and to
  `|v_s| <= action_limit`, sends the puck along the puck->open-corner
  line at the maximum feasible speed. Three attack flavors: aim direct,
  bank one wall (using the law of reflection — a "virtual goal" mirrored
  across the side wall), or coin-flip between them per attempt. Three
  anti-oscillation mechanisms (locked aim corner, EMA-smoothed strike
  target, hysteresis on the chase->strike-drive transition) keep the
  striker stable during defense.

* **YAML configuration**
  `configs/physics.yaml` for the table + dynamics + episode behavior,
  `configs/player_left.yaml` and `configs/player_right.yaml` for each
  player's heuristic knobs. Loaders enforce that the YAMLs cover every
  dataclass field / constructor kwarg.

* **Browser visualizer** (FastAPI + WebSocket + HTML Canvas).
  Three modes: two heuristics dueling each other, one human vs the
  heuristic (WASD or arrow keys), or two humans on the same keyboard.
  The canvas draws the forward-limit lines, each side's current strike
  target and aim corner, and a fading puck trail.

* **Headless benchmark.** Run N matches between two YAML-configured
  policies and print win / tie / loss percentages.

---

## Install

```bash
conda env create -f environment.yml
conda activate airhockey
pytest tests/         # 78 tests, all green
```

Manual:

```bash
pip install -e .
pip install fastapi uvicorn pytest    # only for the browser demos / tests
```

The package itself only needs `numpy` and `pyyaml`. `fastapi`/`uvicorn`
are required if you want to launch the rendering server. `gymnasium`
is an optional dependency used only by the (thin) `AirHockeyGymEnv`
wrapper.

---

## Quick start

### Watch two heuristics play each other

```bash
python scripts/run_heuristic_duel.py
# open http://localhost:8000
```

Edit `configs/player_{left,right}.yaml` and reload — no rebuild needed.
The canvas shows:

* Blue striker (left, `player_id=0`), red striker (right, `player_id=1`).
* Yellow puck with a fading trail.
* Two **white dashed verticals** at `x = +-striker_forward_limit_x` —
  the forward-limit lines (neither striker can cross them).
* Two `+` markers per side: one for the policy's current target
  position, one for its aim point on the opponent goal (off-canvas
  for wall-bank attacks, which is the expected visual).

### Play against the heuristic with the keyboard

```bash
python scripts/run_heuristic_duel.py --keyboard left
# WASD controls the left striker; right is the heuristic.

python scripts/run_heuristic_duel.py --keyboard right
# Arrow keys control the right striker; left is the heuristic.
```

### Two humans on the same keyboard

```bash
python scripts/run_keyboard_demo.py
# WASD vs arrow keys, no AI.
```

### Headless benchmark

```bash
python scripts/benchmark_policy.py --episodes 200
# Runs 200 matches between configs/player_left.yaml and configs/player_right.yaml.

python scripts/benchmark_policy.py --episodes 200 \
    --left configs/player_left.yaml \
    --right experiments/aggressive.yaml
```

---

## Configuration

Three YAML files at the repo root drive everything tunable.

```
configs/
├── physics.yaml          # AirHockeyConfig: physics + table + episode + stall recovery
├── player_left.yaml      # HeuristicPolicy kwargs, player_id=0
└── player_right.yaml     # HeuristicPolicy kwargs, player_id=1
```

The loader (`air_hockey.loader`) validates the YAMLs against the
dataclass / constructor signatures — unknown keys raise `TypeError`
(typo guard) and the bundled YAMLs are tested to cover every field
(`tests/test_loader.py`).

To launch a game programmatically:

```python
from air_hockey import load_physics_config, load_heuristic_policy, AirHockeyEnv

cfg = load_physics_config("configs/physics.yaml")
left = load_heuristic_policy("configs/player_left.yaml", cfg)
right = load_heuristic_policy("configs/player_right.yaml", cfg)

env = AirHockeyEnv(cfg)
obs = env.reset()
res = env.step(numpy.stack([left.act(obs), right.act(obs)], axis=0))
```

---

## Physics

### Coordinate system

* Table-frame: `x in [-L/2, +L/2]`, `y in [-W/2, +W/2]`.
* Player 0 (blue, left) defends `x = -L/2`, attacks `+x`.
* Player 1 (red, right) defends `x = +L/2`, attacks `-x`.
* The slot `|y| <= goal_width/2` on each end edge is a goal.

### Striker-puck collision (`direct_transfer`, default)

Closed-form elastic collision against an infinitely-massive striker:

```
new_puck_vel_n = (1 + e) * striker_vel_n  -  e * puck_vel_n     (along contact normal n)
new_puck_vel_t = puck_vel_t                                     (tangential preserved)
```

At `e = striker_puck_restitution = 1.0`:

* Stationary striker, incoming puck → puck reverses.
* Moving striker, stationary puck → puck flies off at `2 * v_s_n`.

Sequential resolution (striker 0 first, then striker 1) with an
approaching-only guard. Position correction pushes the puck out of
overlap along `n`; the striker is treated as rigid.

An alternative `collision_mode="normal_impulse"` model is also
available — see `air_hockey/physics/collision.py`.

### Friction + walls

* **Viscous friction**: `v_next = v * (1 - friction_coef * dt)`.
  Half-life is `ln(2) / friction_coef`.
* **Top / bottom walls**: y-velocity reflects, no goal.
* **Left / right walls**: x-velocity reflects if `|y| > goal_width/2`,
  otherwise the puck enters the goal slot and the episode terminates.

### Striker forward-limit line

Each mallet is constrained to its own half AND must stay back from the
centerline by `striker_forward_limit_x` (default `0.10`). With the
default this carves out a `2 * 0.10 = 0.20` m **neutral strip** down the
middle that neither mallet can enter. The canvas draws this as two
white dashed verticals.

### Puck stall recovery

The puck *can* enter the neutral strip; the strikers can't. So a slow
puck that dies inside the strip is genuinely unreachable. The
simulator detects this (`|puck.x| < striker_forward_limit_x` AND
`|puck.vel| < puck_stall_speed` for `puck_stall_frames` consecutive
steps) and silently re-spawns the puck via `_sample_puck()`. The
strikers, score, and step counter are left alone. The firing step has
`info["puck_respawned"] = True`.

### Per-step pipeline

```
1. Clamp commanded striker velocity to max_striker_speed (L2 norm).
2. Integrate striker pos += vel * dt; clamp to legal regions
   (per-side half-table, forward-limit line, side walls).
3. Integrate puck pos += vel * dt.
4. Apply viscous friction to puck velocity.
5. Resolve striker-puck collisions sequentially (in place).
6. Clamp puck speed to max_puck_speed.
7. Reflect off top/bottom + side walls; check goal slots.
8. Auto-reset on terminate / truncate; auto-respawn puck on stall.
9. Append (puck_pos, striker_pos) to the history ring buffer.
```

### Trajectory prediction (`air_hockey.physics.prediction`)

Two functions:

* `predict_position_at_time(p, v, t, cfg)` — closed-form integration of
  the per-step decay; the y axis is folded through the top/bottom walls
  so reflections are accounted for.
* `predict_arrival_at_x(p, v, target_x, cfg)` — when (and where in y)
  will the puck cross the target x line? Returns `None` if it can't get
  there (moving away, friction stops it short, or arrival is beyond
  `max_time`). Validated against the simulator within one `dt`.

The heuristic's `DEFEND` fallback parks at the predicted intercept y on
the defense line.

---

## Heuristic policy

`HeuristicPolicy(player_id, cfg, ...)` is a stateful rule-based striker
controller. Every tick:

```
1. Pick a PHASE from puck.x / puck.vx (with hysteresis).
2. Refresh strike-attempt-scoped state (attack flavor, locked aim corner,
   EMA target buffer) on the rising edge into a strike phase.
3. Produce a velocity command for the current phase.
```

### Phase machine

```
in_own    = (attack_sign * puck.x) < 0
incoming  = (attack_sign * puck.vx) < -hysteresis
outgoing  = (attack_sign * puck.vx) > +hysteresis

incoming                  -> DEFEND   (closed-loop redirect, passive block on solver failure)
outgoing & in_own         -> RECOVER  (retreat to home, ready for the return)
outgoing & ~in_own        -> READY    (puck in opp half, hold home line, track y)
~moving & in_own          -> STRIKE   (closed-loop redirect)
~moving & ~in_own         -> READY
```

### Closed-loop strike solver

Both `DEFEND` and `STRIKE` invoke the same solver. Formulated as a
constrained optimization:

```
variables:   striker velocity v_s,  target post-collision puck speed s
collision:   v_p' = v_p + 2 * ((v_s - v_p) . n) * n
boundary:    v_p' parallel to aim_dir,  v_p' = aim_dir * s
bounds:      |v_s| <= action_limit,   s > 0
```

The unique `v_s` satisfying the collision + boundary equations is
`v_s = (v_p + v_p_desired) / 2` with contact normal
`n = (v_p_desired - v_p) / |v_p_desired - v_p|`. Substituting and applying
`|v_s| <= action_limit` reduces to a 1D quadratic in `s`; the largest
forward-going root is

```
s_max = -v_p_aim + sqrt(4 * action_limit^2 - v_p_perp^2)
```

The solver picks `s = min(target_puck_speed, s_max)`, then returns
`v_s_ideal = (v_p + aim_dir * s) / 2`. By construction
`|v_s_ideal| <= action_limit` exactly — no post-hoc scale-clipping.

If `|v_p_perp| >= 2 * action_limit` (the puck's tangential drift exceeds
our budget) or no positive `s` exists, the solver returns `None` and
`DEFEND` falls back to a passive y-tracking block on the defense line.

### Attack behaviors

`attack_behavior` selects how `_aim_point` chooses the strike target:

* **`direct`** — aim at the real open corner of the opponent goal.
* **`wall`** — aim at the **mirror** of the real open corner across
  the same-side top/bottom wall. By the law of reflection, a straight
  trajectory toward this virtual point bounces once and arrives at the
  real corner. The solver is unchanged; only the aim shifts.
* **`random`** — coin-flip between `direct` and `wall` per strike
  attempt (cached so the aim doesn't jitter mid-strike).

### Anti-oscillation

Three mechanisms keep the policy stable during defense:

1. **Locked open-corner sign per strike attempt.** Without this,
   `_real_aim_point` re-picks the corner each tick based on the
   opponent's current y; if the opponent hovers near `y = 0`, the
   corner flips, `n` flips, the strike target jumps, the striker
   chases its tail. The locked sign holds across all ticks of a strike
   attempt and clears on phase exit.

2. **EMA-smoothed strike target.**
   `smoothed = alpha * raw + (1 - alpha) * previous_smoothed`. Damps the
   tick-by-tick jitter in `puck_pred = puck + puck_vel * tau` from
   friction and integration noise. Default `alpha = 0.35`.

3. **Hysteresis on the chase ↔ strike-drive transition.**
   Once "in position" (within `approach_tol` of the strike target), the
   striker drives at `v_s_ideal`, which sends it *through* the target
   toward the puck. Without hysteresis the striker overshoots, switches
   back to CHASE (which goes *backward*), and oscillates. The
   `_in_strike_drive` latch only releases at `5 * approach_tol`, which
   happens naturally after the collision pushes the puck away.

---

## Project layout

```
table_air_hockey/
├── README.md
├── ARCH.md
├── environment.yml
├── pyproject.toml
│
├── configs/
│   ├── physics.yaml          # AirHockeyConfig fields
│   ├── player_left.yaml      # HeuristicPolicy kwargs + player_id=0
│   └── player_right.yaml     # HeuristicPolicy kwargs + player_id=1
│
├── air_hockey/
│   ├── __init__.py
│   ├── config.py             # AirHockeyConfig (frozen dataclass)
│   ├── types.py              # SimState, StepResult, PLAYER_LEFT/RIGHT
│   ├── env.py                # AirHockeyEnv: single-env simulator
│   ├── history.py            # ring buffer for puck + striker frames
│   ├── loader.py             # YAML loaders
│   ├── gym_env.py            # optional gymnasium.Env wrapper
│   ├── physics/
│   │   ├── collision.py      # elastic striker-puck contact
│   │   ├── integrator.py     # Euler step, friction, clamps
│   │   ├── wall.py           # wall reflection + goal detection
│   │   └── prediction.py     # trajectory predictor with wall folding
│   ├── policies/
│   │   ├── base.py           # Policy interface + BasePolicy
│   │   ├── heuristic.py      # multi-turn heuristic
│   │   ├── random_policy.py  # uniform random baseline
│   │   └── keyboard.py       # keyboard-fed policy for browser demos
│   └── rendering/
│       ├── server.py         # FastAPI + WebSocket app builder
│       ├── runners.py        # KeyboardRunner / PolicyDuelRunner / MixedRunner
│       └── web/              # index.html, app.js, style.css
│
├── scripts/
│   ├── run_keyboard_demo.py     # two-human keyboard demo
│   ├── run_heuristic_duel.py    # heuristic vs heuristic / vs keyboard
│   └── benchmark_policy.py      # headless win-rate measurement
│
└── tests/
    ├── test_collision.py
    ├── test_wall_reflection.py
    ├── test_goal.py
    ├── test_friction.py
    ├── test_history.py
    ├── test_env.py
    ├── test_striker_bounds.py
    ├── test_stall_recovery.py
    ├── test_prediction.py
    ├── test_heuristic.py
    └── test_loader.py
```

---

## Tests

```bash
pytest tests/ -q     # 78 tests
```

What they cover:

* **Physics correctness**: elastic-collision invariants (slap-shot
  amplification, stationary-striker reflection, approaching-only guard,
  tangential preservation), wall reflections, goal detection,
  friction matching the closed-form decay.
* **Geometry**: striker forward-limit clamps, no-mallet strip, random
  spawn region, puck-stall respawn.
* **Trajectory predictor**: predicted arrival time agrees with the
  simulator within one `dt`, including across a y-wall bounce.
* **Heuristic phase machine**: each phase fires when expected; the
  closed-loop solver math invariant
  (`|v_p_after| = target_puck_speed`); end-to-end simulation tests for
  direct, wall, and incoming-redirect strikes.
* **Anti-oscillation**: locked aim corner doesn't flip mid-strike, EMA
  attenuates target movement, latch state resets on phase exit.
* **YAML loaders**: bundled YAMLs load cleanly, unknown keys are
  rejected, the YAMLs cover every dataclass / constructor field.

---

## License

MIT.
