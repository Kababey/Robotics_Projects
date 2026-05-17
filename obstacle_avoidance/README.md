# Obstacle Avoidance — A\* + DWA

Assignment 4 implementation: a 2-D robot navigates from start **A** to goal
**B** through a 1.5 m × 1.5 m workspace containing a single circular
obstacle. A global **A\*** planner produces a reference path on an
occupancy grid; a local **Dynamic Window Approach (DWA)** planner picks
the actual `(v, ω)` commands every control step, rejecting any rollout
that enters the inflated obstacle.

```
┌──────────────────────────────────────────────┐
│  ★ B (goal)                                  │
│             ╱                                │
│           ╱    ┈┈┈┈┈┈┈                       │
│         ╱    ┈┈       ┈┈                     │
│       ╱    ┈┈   ●obs   ┈┈   ← inflated bdry  │
│     ╱      ┈┈           ┈┈                   │
│   ╱          ┈┈       ┈┈                     │
│  ●A             ┈┈┈┈┈┈                       │
└──────────────────────────────────────────────┘
```

## Quick start

```bash
pip install numpy matplotlib pyyaml
python obstacle_avoidance.py            # uses ./config.yaml
python obstacle_avoidance.py my.yaml    # or a custom config
```

A Matplotlib window opens and animates the robot in real time until it
reaches **B**.

## Files

| File                     | Purpose                                       |
|--------------------------|-----------------------------------------------|
| `obstacle_avoidance.py`  | Grid, A\*, DWA, sim loop, visualiser          |
| `config.yaml`            | All tunable parameters (A, B, obstacle, …)    |
| `Assignment_4.pdf`       | Original assignment statement                 |

## Configuration

Every parameter lives in `config.yaml` — no code changes needed to move
the start, goal, or obstacle.

```yaml
start: [0.15, 0.15]                # A in metres
goal:  [1.35, 1.35]                # B in metres
obstacle:
  position: [0.75, 0.75]
  radius:   0.10
robot:
  radius:          0.09
  max_speed:       0.30
  max_omega:       2.00
  max_accel:       1.00
  max_delta_omega: 5.00
  sensing_radius:  0.40
safety:
  inflation_margin: 0.05           # used by DWA collision check
  astar_extra:      0.12           # extra clearance reserved for A\*
dwa:
  predict_time:   2.00
  v_samples:      10
  omega_samples:  21
  w_goal:         2.0
  w_path:         0.0
  w_heading:      1.5
  w_obstacle:     3.0
  w_speed:        2.0
  obs_activation: 0.10
```

## How the pieces fit together

### Task 1 — A\* global path
`Grid` discretises the workspace at `world.resolution` (0.05 m by
default → 30 × 30 cells). The inflated obstacle is marked on the grid
before planning, so `astar()` returns a waypoint list that already
routes around it via an 8-connected search.

### Task 2 — DWA local planner
For the robot's current `(v, ω)` the dynamic window is
`[v − a·dt, v + a·dt] × [ω − α·dt, ω + α·dt]` clipped to physical
limits. The window is sampled on a `v_samples × omega_samples` grid;
each pair is simulated forward for `predict_time` seconds using the
unicycle model.

### Task 3 — Obstacle avoidance
The obstacle is inflated by `robot_radius + inflation_margin` for
collision tests. Any rollout that pierces the inflated circle is
rejected (cost = ∞). Surviving rollouts get a bounded proximity
penalty that activates only within `obs_activation` metres of the
inflated boundary, so far-away trajectories are not punished.

The DWA cost is:

```
cost = w_goal     · ‖end − subgoal‖
     + w_path     · dist(end, A* path)         # 0 by default
     + w_heading  · |θ_end − atan2(subgoal − end)| / π
     + w_obstacle · max(0, obs_activation − clearance) / obs_activation
     − w_speed    · |v|
```

A monotonic **carrot pointer** picks the subgoal: the first A\*
waypoint at least `lookahead` metres ahead of the robot. The pointer
never moves backwards, so subgoals don't snap when the robot deviates.

### Task 4 — Visualisation
`FuncAnimation` draws every frame:

- **blue dashed** — A\* global path
- **grey** — sampled DWA rollouts (non-colliding)
- **green** — the chosen rollout
- **magenta** — path actually taken
- **red disc** — physical obstacle
- **red dashed circle** — inflated safety boundary
- **navy disc** — robot body, with a cyan heading arrow
- **dotted blue circle** — sensing radius
- **green dot / yellow star** — A and B

## Verification

Headless run (`python -c "from obstacle_avoidance import Sim; ..."`)
with the default config:

```
[A*] path found: 37 waypoints
[Sim] Goal reached!
>>> Goal reached at step 145 <<<
Min clearance from inflated boundary: +0.131 m  (safe)
Trajectory length: 1.851 m
```

## Extending

- **Different obstacles** → change `obstacle.position`/`radius` in YAML;
  add more entries and pass them to `Grid.mark_circle` / `DWA`.
- **MPPI instead of DWA** → swap `DWA.plan` for a sampler that perturbs
  a nominal control sequence; the cost function and collision check
  carry over unchanged.
- **Task 5 (unknown obstacle)** → discover an obstacle at runtime by
  raycasting within `sensing_radius`, call `Grid.mark_circle` to add it
  to the planner, append it to `DWA.obstacles`, and rerun A\* from the
  robot's current pose.
