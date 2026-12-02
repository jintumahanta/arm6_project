"""Time-parameterised trajectories with velocity/acceleration limits.

* Joint moves: synchronised quintic (minimum-jerk) profile. The duration is the
  smallest T for which every joint respects its v_max and a_max:
      peak velocity     = 15/8      * |dq| / T
      peak acceleration = 10/sqrt(3) * |dq| / T^2
* Cartesian moves: straight line + SLERP orientation with the same quintic time
  scaling, solved point-by-point with the closed-form IK (branch-continuous).
  The duration is stretched until all joint velocity limits hold.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .kinematics import Arm6, R_to_quat, make_T, quat_to_R

PEAK_V = 15.0 / 8.0
PEAK_A = 10.0 / np.sqrt(3.0)


class PlanningError(RuntimeError):
    pass


def quintic(tau):
    tau = np.clip(tau, 0, 1)
    s = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
    ds = 30 * tau ** 2 - 60 * tau ** 3 + 30 * tau ** 4
    dds = 60 * tau - 180 * tau ** 2 + 120 * tau ** 3
    return s, ds, dds


def slerp(q0, q1, s):
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    d = q0 @ q1
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + s * (q1 - q0)
        return q / np.linalg.norm(q)
    th = np.arccos(d)
    return (np.sin((1 - s) * th) * q0 + np.sin(s * th) * q1) / np.sin(th)


@dataclass
class Trajectory:
    t: np.ndarray                      # (N,)
    q: np.ndarray                      # (N,6)
    qd: np.ndarray
    qdd: np.ndarray
    grip: np.ndarray                   # (N,) finger opening per finger [m]
    stages: list = field(default_factory=list)   # [(t_start, name)]
    attached: np.ndarray | None = None           # (N,) bool: box attached to gripper

    @property
    def duration(self) -> float:
        return float(self.t[-1]) if len(self.t) else 0.0

    def sample(self, t):
        i = int(np.clip(np.searchsorted(self.t, t), 0, len(self.t) - 1))
        return self.q[i], self.grip[i], (bool(self.attached[i]) if self.attached is not None else False)

    def stage_at(self, t) -> str:
        name = self.stages[0][1] if self.stages else ""
        for ts, n in self.stages:
            if t >= ts:
                name = n
        return name


def _empty(dt):
    return Trajectory(np.zeros(0), np.zeros((0, 6)), np.zeros((0, 6)), np.zeros((0, 6)), np.zeros(0))


def joint_move(arm: Arm6, q0, q1, grip: float, dt: float = 0.01, speed_scale: float = 1.0) -> Trajectory:
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    dq = q1 - q0
    v, a = arm.p.vmax * speed_scale, arm.p.amax * speed_scale ** 2
    T = max(np.max(PEAK_V * np.abs(dq) / v), np.max(np.sqrt(PEAK_A * np.abs(dq) / a)), 4 * dt)
    T = np.ceil(T / dt) * dt
    t = np.arange(0, T + dt / 2, dt)
    s, ds, dds = quintic(t / T)
    q = q0 + s[:, None] * dq
    qd = (ds / T)[:, None] * dq
    qdd = (dds / T ** 2)[:, None] * dq
    return Trajectory(t, q, qd, qdd, np.full(len(t), grip))


def cartesian_move(arm: Arm6, q_start, T_goal, grip: float, validator=None, dt: float = 0.01,
                   v_lin: float = 0.08, w_ang: float = 1.0, max_step: float = 0.25) -> Trajectory:
    """Straight-line TCP motion from FK(q_start) to T_goal."""
    T0 = arm.fk(q_start)
    p0, p1 = T0[:3, 3], T_goal[:3, 3]
    Q0, Q1 = R_to_quat(T0[:3, :3]), R_to_quat(T_goal[:3, :3])
    L = float(np.linalg.norm(p1 - p0))
    ang = float(2 * np.arccos(np.clip(abs(Q0 @ Q1), -1, 1)))
    T = max(PEAK_V * L / v_lin, PEAK_V * ang / w_ang, 0.2)
    for _attempt in range(6):
        T = np.ceil(T / dt) * dt
        t = np.arange(0, T + dt / 2, dt)
        s, _, _ = quintic(t / T)
        qs = np.zeros((len(t), 6))
        qprev = np.asarray(q_start, float)
        for k, sk in enumerate(s):
            Tk = make_T(quat_to_R(slerp(Q0, Q1, sk)), p0 + sk * (p1 - p0))
            qk = arm.ik(Tk, q_ref=qprev, validator=validator)
            if qk is None:
                raise PlanningError(f"Cartesian path leaves the reachable/free set at s={sk:.2f}")
            if np.max(np.abs(qk - qprev)) > max_step:
                raise PlanningError("IK branch jump (near a singularity) on Cartesian path")
            qs[k] = qprev = qk
        qd = np.gradient(qs, dt, axis=0)
        qdd = np.gradient(qd, dt, axis=0)
        ratio = max(np.max(np.abs(qd) / arm.p.vmax), np.sqrt(np.max(np.abs(qdd) / arm.p.amax)))
        if ratio <= 1.0:
            return Trajectory(t, qs, qd, qdd, np.full(len(t), grip))
        T *= ratio * 1.05
    raise PlanningError("could not satisfy joint velocity limits")


def gripper_move(arm: Arm6, q_hold, g0: float, g1: float, dt: float = 0.01) -> Trajectory:
    T = max(PEAK_V * abs(g1 - g0) / arm.p.finger_vmax, 0.2)
    T = np.ceil(T / dt) * dt
    t = np.arange(0, T + dt / 2, dt)
    s, _, _ = quintic(t / T)
    n = len(t)
    z = np.zeros((n, 6))
    return Trajectory(t, np.tile(q_hold, (n, 1)), z, z.copy(), g0 + s * (g1 - g0))


def concat(segments: list[tuple[str, Trajectory, bool]], dt: float = 0.01) -> Trajectory:
    """segments: (stage_name, trajectory, box_attached)."""
    ts, qs, qds, qdds, gs, att, stages = [], [], [], [], [], [], []
    t0 = 0.0
    for name, tr, attached in segments:
        if len(tr.t) == 0:
            continue
        sl = slice(1, None) if ts else slice(None)   # drop duplicated junction sample
        stages.append((t0 + (tr.t[1] if ts else 0.0), name))
        ts.append(tr.t[sl] + t0)
        qs.append(tr.q[sl]); qds.append(tr.qd[sl]); qdds.append(tr.qdd[sl]); gs.append(tr.grip[sl])
        att.append(np.full(len(tr.t[sl]), attached))
        t0 = ts[-1][-1]
    return Trajectory(np.concatenate(ts), np.vstack(qs), np.vstack(qds), np.vstack(qdds),
                      np.concatenate(gs), stages, np.concatenate(att))


def check_limits(arm: Arm6, tr: Trajectory, tol: float = 1.02) -> dict:
    """Report the worst-case utilisation of position/velocity/acceleration limits."""
    return {
        "pos_ok": bool(np.all(tr.q >= arm.lower - 1e-6) and np.all(tr.q <= arm.upper + 1e-6)),
        "vel_util": float(np.max(np.abs(tr.qd) / arm.p.vmax)),
        "acc_util": float(np.max(np.abs(tr.qdd) / arm.p.amax)),
        "vel_ok": bool(np.max(np.abs(tr.qd) / arm.p.vmax) <= tol),
    }
