#!/usr/bin/env python3
"""
Assignment 4 — A* Global Planning + DWA Local Obstacle Avoidance
Usage:  python obstacle_avoidance.py [config.yaml]
"""
import heapq
import math
import os
import sys

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.animation import FuncAnimation


# ─────────────────────────────── Config ──────────────────────────────────────

def load_cfg(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ──────────────────────────── Occupancy Grid ─────────────────────────────────

class Grid:
    """2-D occupancy grid.  (0, 0) is the bottom-left corner of the world."""

    def __init__(self, width: float, height: float, res: float) -> None:
        self.res  = res
        self.W    = int(math.ceil(width  / res))
        self.H    = int(math.ceil(height / res))
        self.data = np.zeros((self.H, self.W), dtype=np.uint8)

    def w2g(self, x: float, y: float) -> tuple:
        """World (x, y) → grid (row, col) — clamped to grid bounds."""
        c = int(x / self.res)
        r = int(y / self.res)
        return (max(0, min(self.H - 1, r)), max(0, min(self.W - 1, c)))

    def g2w(self, r: int, c: int) -> tuple:
        """Grid (row, col) → world centre of that cell."""
        return ((c + 0.5) * self.res, (r + 0.5) * self.res)

    def valid(self, r: int, c: int) -> bool:
        return 0 <= r < self.H and 0 <= c < self.W

    def mark_circle(self, cx: float, cy: float, radius: float) -> None:
        """Mark all cells whose centres lie within *radius* of (cx, cy)."""
        nr = int(math.ceil(radius / self.res)) + 1
        cr, cc = self.w2g(cx, cy)
        for dr in range(-nr, nr + 1):
            for dc in range(-nr, nr + 1):
                rr, rc = cr + dr, cc + dc
                if self.valid(rr, rc):
                    wx, wy = self.g2w(rr, rc)
                    if math.hypot(wx - cx, wy - cy) <= radius:
                        self.data[rr, rc] = 1


# ──────────────────────────────── A* ─────────────────────────────────────────

_DIRS8 = [(-1, -1), (-1, 0), (-1, 1),
          ( 0, -1),           (0, 1),
          ( 1, -1), ( 1, 0), ( 1, 1)]


def astar(grid: Grid, start: tuple, goal: tuple) -> list:
    """
    Run A* on *grid* (Task 1: empty grid, no obstacles at planning time).
    Returns a list of (x, y) world-frame waypoints from start to goal,
    or an empty list if no path exists.
    """
    sg = grid.w2g(*start)
    gg = grid.w2g(*goal)
    res = grid.res

    def h(r, c):
        return math.hypot(c - gg[1], r - gg[0]) * res

    open_q = [(h(*sg), sg)]
    came: dict  = {}
    g_val: dict = {sg: 0.0}

    while open_q:
        _, cur = heapq.heappop(open_q)
        if cur == gg:
            path = []
            while cur in came:
                path.append(grid.g2w(*cur))
                cur = came[cur]
            path.append(grid.g2w(*sg))
            path.reverse()
            return path

        for dr, dc in _DIRS8:
            nb = (cur[0] + dr, cur[1] + dc)
            if not grid.valid(*nb) or grid.data[nb]:
                continue
            ng = g_val[cur] + math.hypot(dr, dc) * res
            if ng < g_val.get(nb, float('inf')):
                came[nb]  = cur
                g_val[nb] = ng
                heapq.heappush(open_q, (ng + h(*nb), nb))
    return []


# ──────────────────────────────── Robot ──────────────────────────────────────

class Robot:
    """Unicycle (differential-drive) robot state."""

    def __init__(self, x: float, y: float, theta: float = 0.0) -> None:
        self.x = x
        self.y = y
        self.theta = theta
        self.v = 0.0   # current linear velocity
        self.w = 0.0   # current angular velocity

    def move(self, v: float, omega: float, dt: float) -> None:
        self.x     += v * math.cos(self.theta) * dt
        self.y     += v * math.sin(self.theta) * dt
        self.theta += omega * dt
        self.v, self.w = v, omega

    def clone(self) -> "Robot":
        r = Robot(self.x, self.y, self.theta)
        r.v, r.w = self.v, self.w
        return r


# ───────────────────────────────── DWA ───────────────────────────────────────

class DWA:
    """
    Dynamic Window Approach local planner (Task 2).

    Samples (v, ω) pairs inside the dynamic window, simulates each for
    predict_time seconds, scores them, and returns the best command.

    Cost = w_goal  * dist_to_subgoal(end)
         + w_path  * dist_to_path(end)
         + w_obs   * bounded_obstacle_penalty   [0 far away, 1 at inflated boundary]
         - w_speed * |v|                         [incentive to keep moving]
    Collision → cost = ∞  (Task 3: hard rejection)
    """

    def __init__(self, dwa_cfg: dict, robot_cfg: dict,
                 obstacles: list) -> None:
        """
        obstacles: [(cx, cy, inflated_radius), …]
        """
        d, r = dwa_cfg, robot_cfg
        self.dt      = d['dt']
        self.T       = d['predict_time']
        self.nv      = d['v_samples']
        self.nw      = d['omega_samples']
        self.wg      = d['w_goal']
        self.wp      = d['w_path']
        self.wh      = d.get('w_heading', 1.5)
        self.wo      = d['w_obstacle']
        self.wv      = d.get('w_speed', 1.0)
        self.obs_act = d.get('obs_activation', 0.15)
        self.max_v   = r['max_speed']
        self.min_v   = r['min_speed']
        self.max_w   = r['max_omega']
        self.a_v     = r['max_accel']
        self.a_w     = r['max_delta_omega']
        self.obstacles = obstacles
        self.steps   = max(1, int(self.T / self.dt))

    # ── private helpers ───────────────────────────────────────────────────────

    def _window(self, robot: Robot) -> tuple:
        """Compute the feasible (v_min, v_max, ω_min, ω_max) dynamic window."""
        return (
            max(self.min_v,  robot.v - self.a_v * self.dt),
            min(self.max_v,  robot.v + self.a_v * self.dt),
            max(-self.max_w, robot.w - self.a_w * self.dt),
            min(self.max_w,  robot.w + self.a_w * self.dt),
        )

    def _rollout(self, robot: Robot, v: float, omega: float) -> np.ndarray:
        """Simulate the unicycle model for predict_time seconds.
        Returns (steps+1, 2) array of (x, y) positions."""
        x, y, th = robot.x, robot.y, robot.theta
        pts = np.empty((self.steps + 1, 2))
        pts[0] = (x, y)
        for i in range(self.steps):
            x  += v * math.cos(th) * self.dt
            y  += v * math.sin(th) * self.dt
            th += omega * self.dt
            pts[i + 1] = (x, y)
        return pts

    def _collides(self, traj: np.ndarray) -> bool:
        """True if any trajectory point enters an inflated obstacle circle."""
        for cx, cy, r in self.obstacles:
            if np.hypot(traj[:, 0] - cx, traj[:, 1] - cy).min() <= r:
                return True
        return False

    def _score(self, v: float, omega: float, traj: np.ndarray,
               goal_arr: np.ndarray, path_arr: np.ndarray,
               start_theta: float) -> float:
        """Compute scalar cost; returns ∞ for colliding trajectories."""
        if self._collides(traj):
            return float('inf')

        end = traj[-1]
        goal_d = float(np.hypot(end[0] - goal_arr[0], end[1] - goal_arr[1]))
        path_d = float(np.linalg.norm(path_arr - end, axis=1).min())

        # Heading alignment: angle between final robot heading and subgoal direction
        final_theta = start_theta + omega * self.T
        dx = goal_arr[0] - end[0]
        dy = goal_arr[1] - end[1]
        if math.hypot(dx, dy) > 1e-3:
            goal_th = math.atan2(dy, dx)
            diff    = math.atan2(math.sin(final_theta - goal_th),
                                 math.cos(final_theta - goal_th))
            heading_pen = abs(diff) / math.pi          # 0..1
        else:
            heading_pen = 0.0

        # Bounded penalty: 0 when clearance ≥ obs_activation, 1 at inflated boundary
        min_clr = float('inf')
        for cx, cy, r in self.obstacles:
            clr = float(np.hypot(traj[:, 0] - cx, traj[:, 1] - cy).min()) - r
            min_clr = min(min_clr, clr)
        obs_pen = max(0.0, self.obs_act - min_clr) / self.obs_act

        # Speed incentive: reward moving (subtracted from cost)
        speed_reward = abs(v)

        return (self.wg * goal_d
                + self.wp * path_d
                + self.wh * heading_pen
                + self.wo * obs_pen
                - self.wv * speed_reward)

    # ── public API ────────────────────────────────────────────────────────────

    def plan(self, robot: Robot, goal: tuple,
             path_pts: list) -> tuple:
        """
        Returns (best_v, best_w, best_traj, all_trajs).
        all_trajs: list of (ndarray, score) for every sampled (v, ω).
        """
        vlo, vhi, wlo, whi = self._window(robot)
        vs = np.linspace(vlo, vhi, self.nv)
        ws = np.linspace(wlo, whi, self.nw)

        goal_arr = np.array(goal)
        # Downsample for efficient nearest-path scoring
        path_arr = np.array(path_pts[::max(1, len(path_pts) // 60)])

        best_score = float('inf')
        best_v, best_w = 0.0, 0.2   # fallback: gentle rotation
        best_traj = None
        all_trajs = []

        for v in vs:
            for w in ws:
                traj  = self._rollout(robot, v, w)
                score = self._score(v, w, traj, goal_arr, path_arr, robot.theta)
                all_trajs.append((traj, score))
                if score < best_score:
                    best_score = score
                    best_v, best_w = v, w
                    best_traj = traj

        if best_traj is None:
            best_traj = self._rollout(robot, best_v, best_w)

        return best_v, best_w, best_traj, all_trajs


# ──────────────────────────────── Simulation ─────────────────────────────────

class Sim:
    """Ties together the grid, A*, robot, and DWA into a stepped simulation."""

    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        wc = cfg['world']

        self.grid  = Grid(wc['width'], wc['height'], wc['resolution'])
        self.start = tuple(cfg['start'])
        self.goal  = tuple(cfg['goal'])

        # Obstacle — compute inflated radius first so A* avoids it (Task 3)
        oc = cfg['obstacle']
        rc = cfg['robot']
        sc = cfg['safety']
        self.obs_pos    = tuple(oc['position'])
        self.obs_r      = oc['radius']
        self.inflated_r = self.obs_r + rc['radius'] + sc['inflation_margin']

        # Mark a *more* inflated circle on the planning grid so the A* path
        # has natural clearance from the DWA inflated boundary.  The DWA still
        # uses self.inflated_r for collision checks (Task 3).
        astar_r = self.inflated_r + sc.get('astar_extra', 0.0)
        self.grid.mark_circle(self.obs_pos[0], self.obs_pos[1], astar_r)

        # Task 1: A* on the inflated-obstacle grid
        self.path = astar(self.grid, self.start, self.goal)
        if not self.path:
            raise RuntimeError(
                "A* found no path — check start/goal in config.yaml.")
        print(f"[A*] path found: {len(self.path)} waypoints")

        # Robot
        self.robot     = Robot(*self.start)
        self.robot_r   = rc['radius']
        self.sensing_r = rc['sensing_radius']

        # DWA with inflated obstacle
        obstacles = [(self.obs_pos[0], self.obs_pos[1], self.inflated_r)]
        self.dwa = DWA(cfg['dwa'], rc, obstacles)

        # State
        self.history:    list = [self.start]
        self.done:       bool = False
        self.best_traj        = None
        self.all_trajs:  list = []
        self._path_idx:  int  = 0   # monotonic carrot pointer along A* path

    def _lookahead_goal(self) -> tuple:
        """Return the first A* waypoint at least `lookahead` metres ahead.
        Carrot pointer (`self._path_idx`) only moves forward — prevents the
        subgoal from snapping back when the robot deviates from the path."""
        # Advance the carrot to the nearest waypoint *forward* of the current one
        best_i, best_d = self._path_idx, float('inf')
        for i in range(self._path_idx, len(self.path)):
            px, py = self.path[i]
            d = math.hypot(self.robot.x - px, self.robot.y - py)
            if d < best_d:
                best_d, best_i = d, i
        self._path_idx = best_i

        lookahead = self.cfg['dwa'].get('lookahead', 0.30)
        for i in range(self._path_idx, len(self.path)):
            px, py = self.path[i]
            if math.hypot(self.robot.x - px, self.robot.y - py) >= lookahead:
                return (px, py)
        return self.goal

    def step(self) -> None:
        if self.done:
            return
        if math.hypot(self.robot.x - self.goal[0],
                      self.robot.y - self.goal[1]) < 0.08:
            self.done = True
            print("[Sim] Goal reached!")
            return

        subgoal = self._lookahead_goal()
        best_v, best_w, self.best_traj, self.all_trajs = \
            self.dwa.plan(self.robot, subgoal, self.path)

        self.robot.move(best_v, best_w, self.cfg['dwa']['dt'])
        self.history.append((self.robot.x, self.robot.y))


# ─────────────────────────────── Visualisation ───────────────────────────────

def run(sim: Sim) -> None:
    """
    Task 4: Matplotlib animation showing simultaneously —
      • A* global path          (blue dashed)
      • DWA candidate trajs     (grey, thin)
      • Chosen DWA trajectory   (bright green, thick)
      • Robot body + heading    (navy circle + cyan arrow)
      • Sensing area            (blue dotted circle)
      • Obstacle                (red filled circle)
      • Inflated boundary       (red dashed circle)
      • Path taken              (magenta)
      • Start A / Goal B        (green dot / red star)
    """
    vc  = sim.cfg['visualization']
    wc  = sim.cfg['world']
    fig, ax = plt.subplots(figsize=(8, 8))

    def draw(_frame):
        if not sim.done:
            sim.step()

        ax.cla()
        ax.set_xlim(-0.05, wc['width']  + 0.05)
        ax.set_ylim(-0.05, wc['height'] + 0.05)
        ax.set_aspect('equal')
        title = "Assignment 4 — A* + DWA Obstacle Avoidance"
        if sim.done:
            title += "   ✓ GOAL REACHED"
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_xlabel("x  [m]")
        ax.set_ylabel("y  [m]")
        ax.grid(True, alpha=0.22, lw=0.5)

        # ── 1. Global A* path ────────────────────────────────────────────────
        px, py = zip(*sim.path)
        ax.plot(px, py, color='royalblue', ls='--', lw=1.6, zorder=2)

        # ── 2. DWA candidate trajectories ────────────────────────────────────
        if vc.get('show_candidates', True) and sim.all_trajs:
            max_show = vc.get('max_candidates_displayed', 30)
            stride   = max(1, len(sim.all_trajs) // max_show)
            for traj, score in sim.all_trajs[::stride]:
                if not math.isinf(score):
                    ax.plot(traj[:, 0], traj[:, 1],
                            color='#bbbbbb', lw=0.55, alpha=0.55, zorder=1)

        # ── 3. Chosen trajectory ─────────────────────────────────────────────
        if sim.best_traj is not None:
            ax.plot(sim.best_traj[:, 0], sim.best_traj[:, 1],
                    color='limegreen', lw=2.6, zorder=4)

        # ── 4. Path taken ────────────────────────────────────────────────────
        if len(sim.history) > 1:
            hx, hy = zip(*sim.history)
            ax.plot(hx, hy, color='magenta', lw=1.6, alpha=0.85, zorder=3)

        # ── 5. Obstacle + inflated boundary ──────────────────────────────────
        ax.add_patch(plt.Circle(sim.obs_pos, sim.obs_r,
                                color='red', alpha=0.88, zorder=5))
        ax.add_patch(plt.Circle(sim.obs_pos, sim.inflated_r,
                                color='red', fill=False, ls='--', lw=1.6,
                                zorder=5))

        # ── 6. Robot body + sensing area + heading ────────────────────────────
        rx, ry, rt = sim.robot.x, sim.robot.y, sim.robot.theta
        ax.add_patch(plt.Circle((rx, ry), sim.robot_r,
                                color='navy', zorder=6))
        ax.add_patch(plt.Circle((rx, ry), sim.sensing_r,
                                color='cornflowerblue', fill=False,
                                ls=':', lw=1.0, alpha=0.65, zorder=6))
        ax.annotate(
            '', xy=(rx + sim.robot_r * math.cos(rt),
                    ry + sim.robot_r * math.sin(rt)),
            xytext=(rx, ry),
            arrowprops=dict(arrowstyle='->', color='cyan', lw=2.2),
            zorder=7,
        )

        # ── 7. Start A and Goal B ─────────────────────────────────────────────
        sx, sy = sim.start
        gx, gy = sim.goal
        ax.plot(sx, sy, 'o', color='lime',   ms=10, zorder=8, mec='darkgreen', mew=1.5)
        ax.plot(gx, gy, '*', color='yellow', ms=15, zorder=8, mec='darkorange', mew=1.2)
        ax.text(sx + 0.03, sy + 0.03, 'A', fontsize=9, color='darkgreen', fontweight='bold')
        ax.text(gx + 0.03, gy + 0.03, 'B', fontsize=9, color='darkorange', fontweight='bold')

        # ── Legend ────────────────────────────────────────────────────────────
        legend_entries = [
            mpatches.Patch(color='royalblue',      label='A* global path'),
            mpatches.Patch(color='#bbbbbb',        label='DWA candidates'),
            mpatches.Patch(color='limegreen',      label='Chosen trajectory'),
            mpatches.Patch(color='magenta',        label='Path taken'),
            mpatches.Patch(color='red',            label='Obstacle'),
            plt.Line2D([0], [0], color='red', ls='--', lw=1.5,
                       label='Inflated boundary'),
            mpatches.Patch(color='navy',           label='Robot'),
            plt.Line2D([0], [0], color='cornflowerblue', ls=':', lw=1.0,
                       label='Sensing area'),
        ]
        ax.legend(handles=legend_entries, loc='upper left',
                  fontsize=7.5, framealpha=0.85, ncol=2)

    ani = FuncAnimation(fig, draw,
                        interval=vc.get('update_interval', 50),
                        cache_frame_data=False)
    plt.tight_layout()
    plt.show()


# ─────────────────────────────────── Main ────────────────────────────────────

if __name__ == '__main__':
    cfg_path = sys.argv[1] if len(sys.argv) > 1 else 'config.yaml'
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    cfg = load_cfg(cfg_path)
    sim = Sim(cfg)
    run(sim)
