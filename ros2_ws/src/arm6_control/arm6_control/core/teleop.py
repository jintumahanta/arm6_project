"""Streaming Cartesian teleoperation: target pose -> safe joint command, every control tick.

Safety layers, in order:
  1. workspace limiter (box + reach sphere)       -> target always reachable-ish
  2. closed-form IK, branch closest to current q   -> no elbow/wrist flips mid-motion
  3. collision validator (self, floor, scene)      -> rejected solutions are never sent
  4. singularity guard (manipulability threshold)  -> slow down / hold near singularities
  5. per-joint velocity limit on the command       -> smooth, bounded motion
If the target cannot be served, the arm holds its last safe command and reports why.
"""
from __future__ import annotations

import numpy as np

from .collision import CollisionChecker
from .filters import WorkspaceLimiter
from .kinematics import Arm6, make_T


class TeleopIK:
    def __init__(self, arm: Arm6, obstacles=(), approach=(1.0, 0.0, 0.0), speed_scale: float = 0.6,
                 manip_stop: float = 2e-4, manip_slow: float = 1e-3):
        self.arm = arm
        self.cc = CollisionChecker(arm)
        self.obstacles = list(obstacles)
        self.approach = np.asarray(approach, float)
        self.limiter = WorkspaceLimiter(arm)
        self.speed_scale = speed_scale
        self.manip_stop, self.manip_slow = manip_stop, manip_slow

    def step(self, q_now, target_xyz, roll: float, dt: float, R=None) -> tuple[np.ndarray, dict]:
        """R: optional full 3x3 tool orientation (e.g. from an RViz interactive marker).
        If None, the tool keeps `self.approach` and is rolled by `roll`."""
        q_now = np.asarray(q_now, float)
        approach = self.approach if R is None else np.asarray(R)[:, 0]
        p = self.limiter(target_xyz, approach)
        clamped = bool(np.linalg.norm(p - np.asarray(target_xyz)) > 1e-4)
        T = self.arm.tool_pose(p, self.approach, roll) if R is None else make_T(R, p)
        q_goal = self.arm.ik(T, q_ref=q_now, validator=lambda q: self.cc.is_free(q, self.obstacles))
        status = {"clamped": clamped, "reachable": q_goal is not None, "target_used": p}
        if q_goal is None:
            status["reason"] = "unreachable_or_collision"
            return q_now, status
        m = self.arm.manipulability(q_goal)
        scale = self.speed_scale
        if m < self.manip_stop:
            status["reason"] = "singularity_hold"
            return q_now, status
        if m < self.manip_slow:
            scale *= m / self.manip_slow          # crawl through near-singular region
        step = np.clip(q_goal - q_now, -self.arm.p.vmax * scale * dt, self.arm.p.vmax * scale * dt)
        q_cmd = q_now + step
        if not self.cc.is_free(q_cmd, self.obstacles):   # interpolated point may still collide
            status["reason"] = "path_collision_hold"
            return q_now, status
        status.update({"reason": "ok", "manipulability": m,
                       "tracking_error_mm": float(np.linalg.norm(self.arm.fk(q_cmd)[:3, 3] - p) * 1e3)})
        return q_cmd, status
