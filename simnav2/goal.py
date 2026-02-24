from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .util import ControlCommand, clamp, exp_smooth_vec, wrap_to_pi


@dataclass
class GoalPoint:
    goal_id: int
    xy: np.ndarray


@dataclass
class GoalStats:
    goals_spawned: int = 0
    goals_reached: int = 0
    goals_timed_out: int = 0
    active_goal_id: int = -1
    distance_to_goal: float = 0.0
    heading_error: float = 0.0
    active: bool = False
    last_event: str = ""
    active_elapsed_s: float = 0.0


class GoalTracker:
    """High-level goal tracker that outputs velocity commands for the mjlab locomotion policy."""

    def __init__(
        self,
        *,
        bounds_xy: tuple[float, float, float, float] = (-5.0, 5.0, -4.0, 4.0),
        reach_radius: float = 0.45,
        timeout_s: float = 20.0,
        auto_cycle: bool = False,
        seed: int = 123,
    ) -> None:
        self.bounds_xy = bounds_xy
        self.reach_radius = float(reach_radius)
        self.timeout_s = float(timeout_s)
        self.auto_cycle = bool(auto_cycle)
        self.rng = np.random.default_rng(seed)

        self.active = False
        self.goal: GoalPoint | None = None
        self._next_goal_id = 1
        self._active_elapsed = 0.0
        self._cmd_smooth = np.zeros(3, dtype=np.float64)
        self.stats = GoalStats()

        # Conservative defaults compatible with the current mjlab velocity policy path.
        self.max_vx_fwd = 0.8
        self.max_vx_back = 0.3
        self.max_vy = 0.28
        self.max_yaw = 0.28
        self.kp_x = 0.8
        self.kp_y = 0.8
        self.kp_yaw = 0.9
        self.slew_hz = 4.0

    def toggle_active(self) -> bool:
        self.active = not self.active
        self.stats.active = self.active
        self.stats.last_event = f"goal_autopilot={'on' if self.active else 'off'}"
        if self.active and self.goal is None:
            self.sample_goal(np.zeros(2, dtype=np.float64))
        return self.active

    def set_active(self, enabled: bool) -> None:
        if self.active == enabled:
            return
        self.toggle_active()

    def clear_goal(self) -> None:
        self.goal = None
        self.stats.active_goal_id = -1
        self.stats.distance_to_goal = 0.0
        self.stats.heading_error = 0.0

    def set_goal_xy(self, xy: np.ndarray) -> GoalPoint:
        xy = np.asarray(xy, dtype=np.float64).reshape(2).copy()
        g = GoalPoint(goal_id=self._next_goal_id, xy=xy)
        self._next_goal_id += 1
        self.goal = g
        self._active_elapsed = 0.0
        self.stats.goals_spawned += 1
        self.stats.active_goal_id = g.goal_id
        self.stats.last_event = f"goal_spawned:{g.goal_id}"
        return g

    def sample_goal(self, torso_xy: np.ndarray) -> GoalPoint:
        x0, x1, y0, y1 = self.bounds_xy
        torso_xy = np.asarray(torso_xy, dtype=np.float64).reshape(2)
        for _ in range(32):
            candidate = np.array(
                [self.rng.uniform(x0, x1), self.rng.uniform(y0, y1)],
                dtype=np.float64,
            )
            if float(np.linalg.norm(candidate - torso_xy)) >= max(1.2, self.reach_radius * 2.0):
                return self.set_goal_xy(candidate)
        return self.set_goal_xy(np.array([(x0 + x1) * 0.5, (y0 + y1) * 0.5], dtype=np.float64))

    def _finish_goal(self, event: str, torso_xy: np.ndarray) -> None:
        self.stats.last_event = event
        if event.startswith("goal_reached"):
            self.stats.goals_reached += 1
        elif event.startswith("goal_timeout"):
            self.stats.goals_timed_out += 1
        self._active_elapsed = 0.0
        if self.auto_cycle and self.active:
            self.sample_goal(torso_xy)
        else:
            self.clear_goal()

    def update(self, dt: float, torso_pos: np.ndarray, torso_yaw: float) -> ControlCommand:
        torso_xy = np.asarray(torso_pos[:2], dtype=np.float64)
        self.stats.active = self.active
        self.stats.active_elapsed_s = self._active_elapsed

        if not self.active:
            self._cmd_smooth[:] = 0.0
            return ControlCommand()

        if self.goal is None:
            self.sample_goal(torso_xy)

        assert self.goal is not None
        delta_w = self.goal.xy - torso_xy
        dist = float(np.linalg.norm(delta_w))
        desired_heading = math.atan2(delta_w[1], delta_w[0]) if dist > 1e-6 else torso_yaw
        heading_err = wrap_to_pi(desired_heading - torso_yaw)
        self.stats.distance_to_goal = dist
        self.stats.heading_error = heading_err
        self.stats.active_goal_id = self.goal.goal_id

        self._active_elapsed += dt
        self.stats.active_elapsed_s = self._active_elapsed
        if dist <= self.reach_radius:
            self._finish_goal(f"goal_reached:{self.goal.goal_id}", torso_xy)
            self._cmd_smooth[:] = 0.0
            return ControlCommand()
        if self.timeout_s > 0 and self._active_elapsed >= self.timeout_s:
            gid = self.goal.goal_id
            self._finish_goal(f"goal_timeout:{gid}", torso_xy)
            self._cmd_smooth[:] = 0.0
            return ControlCommand()

        c = math.cos(torso_yaw)
        s = math.sin(torso_yaw)
        # world -> body
        x_b = c * delta_w[0] + s * delta_w[1]
        y_b = -s * delta_w[0] + c * delta_w[1]

        # Slow down translation if heading error is large to prevent sideways tumbles.
        heading_align = clamp(1.0 - abs(heading_err) / math.radians(95.0), 0.15, 1.0)
        near_scale = clamp(dist / 1.5, 0.2, 1.0)
        transl_scale = min(heading_align, near_scale) if dist < 1.5 else heading_align

        vx_target = self.kp_x * x_b * transl_scale
        vy_target = self.kp_y * y_b * transl_scale
        yaw_target = self.kp_yaw * heading_err

        vx = clamp(vx_target, -self.max_vx_back, self.max_vx_fwd)
        vy = clamp(vy_target, -self.max_vy, self.max_vy)
        yaw_rate = clamp(yaw_target, -self.max_yaw, self.max_yaw)

        alpha = 1.0 - math.exp(-max(1e-6, dt) * self.slew_hz)
        self._cmd_smooth = exp_smooth_vec(
            self._cmd_smooth,
            np.array([vx, vy, yaw_rate], dtype=np.float64),
            alpha,
        )
        return ControlCommand(
            vx=float(self._cmd_smooth[0]),
            vy=float(self._cmd_smooth[1]),
            yaw_rate=float(self._cmd_smooth[2]),
        )

