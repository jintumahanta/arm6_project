"""Forward kinematics, closed-form inverse kinematics and Jacobian for arm6.

Convention (matches the generated URDF exactly):
  every joint frame has identity orientation at the zero pose, so a joint is
  just a translation from its parent joint followed by a rotation about X, Y or Z.

      J1 (Z)  at  (0, 0, j1_height)                     from base_link
      J2 (Y)  at  (a1, 0, d1 - j1_height)                from J1
      J3 (Y)  at  (0, 0, a2)                              from J2
      J4 (X)  at  (j4_offset, 0, a3)                      from J3
      J5 (Y)  at  (d4 - j4_offset, 0, 0)                  from J4   <- wrist centre
      J6 (X)  at  (j6_offset, 0, 0)                       from J5
      TCP     at  (d6 - j6_offset, 0, 0)                  from J6

The full derivation of the inverse kinematics is in docs/IK_DERIVATION.md.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .params import ArmParams, load_params

AXES = ("z", "y", "y", "x", "y", "x")
_UNIT = {"x": np.array([1.0, 0, 0]), "y": np.array([0, 1.0, 0]), "z": np.array([0, 0, 1.0])}


# ----------------------------------------------------------------------------- SO(3)/SE(3) helpers
def rot(axis: str, a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def make_T(R: np.ndarray | None = None, p=None) -> np.ndarray:
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if p is not None:
        T[:3, 3] = p
    return T


def rpy_to_R(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF/ROS convention: R = Rz(yaw) Ry(pitch) Rx(roll)."""
    return rot("z", yaw) @ rot("y", pitch) @ rot("x", roll)


def R_to_rpy(R: np.ndarray):
    pitch = np.arctan2(-R[2, 0], np.hypot(R[0, 0], R[1, 0]))
    if abs(np.cos(pitch)) < 1e-9:
        return 0.0, pitch, np.arctan2(-R[0, 1], R[1, 1])
    return np.arctan2(R[2, 1], R[2, 2]), pitch, np.arctan2(R[1, 0], R[0, 0])


def R_to_quat(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> quaternion (x, y, z, w)."""
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def quat_to_R(q) -> np.ndarray:
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def rot_error(R_des: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Axis-angle vector (world frame) that rotates R onto R_des."""
    Re = R_des @ R.T
    c = np.clip((np.trace(Re) - 1) / 2, -1, 1)
    ang = np.arccos(c)
    if ang < 1e-9:
        return np.zeros(3)
    if np.pi - ang < 1e-6:  # 180 deg: pick axis from the diagonal
        ax = np.sqrt(np.maximum((np.diag(Re) + 1) / 2, 0))
        i = int(np.argmax(ax))
        ax[(i + 1) % 3] = np.copysign(ax[(i + 1) % 3], Re[i, (i + 1) % 3])
        ax[(i + 2) % 3] = np.copysign(ax[(i + 2) % 3], Re[i, (i + 2) % 3])
        return ang * ax / np.linalg.norm(ax)
    v = np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
    return ang * v / (2 * np.sin(ang))


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


# ----------------------------------------------------------------------------- model
@dataclass
class IKSolution:
    q: np.ndarray
    shoulder: str     # "front" | "back"
    elbow: str        # "up" | "down"
    wrist: str        # "noflip" | "flip"
    in_limits: bool


class Arm6:
    """Kinematic model built from arm_params.yaml."""

    def __init__(self, params: ArmParams | None = None):
        self.p = params or load_params()
        p = self.p
        self.offsets = [
            np.array([0.0, 0.0, p.j1_height]),
            np.array([p.a1, 0.0, p.d1 - p.j1_height]),
            np.array([0.0, 0.0, p.a2]),
            np.array([p.j4_offset, 0.0, p.a3]),
            np.array([p.d4 - p.j4_offset, 0.0, 0.0]),
            np.array([p.j6_offset, 0.0, 0.0]),
        ]
        self.tcp_offset = np.array([p.d6 - p.j6_offset, 0.0, 0.0])
        self.L3 = float(np.hypot(p.d4, p.a3))
        self.beta = float(np.arctan2(p.d4, p.a3))   # forearm angle from upper-arm direction at q3 = 0
        self.lower, self.upper = p.lower.copy(), p.upper.copy()
        self.n = 6

    # ---------------------------------------------------------------- FK
    def fk_all(self, q) -> list[np.ndarray]:
        """World transforms of J1..J6 frames (after their rotation) and the TCP (7 items)."""
        T = np.eye(4)
        out = []
        for i in range(6):
            T = T @ make_T(p=self.offsets[i]) @ make_T(rot(AXES[i], q[i]))
            out.append(T.copy())
        out.append(T @ make_T(p=self.tcp_offset))
        return out

    def fk(self, q) -> np.ndarray:
        return self.fk_all(q)[-1]

    def wrist_centre(self, q) -> np.ndarray:
        return self.fk_all(q)[4][:3, 3]

    # ---------------------------------------------------------------- Jacobian
    def jacobian(self, q) -> np.ndarray:
        """6x6 geometric Jacobian at the TCP (rows: v, w) in the base frame."""
        frames = self.fk_all(q)
        pe = frames[-1][:3, 3]
        J = np.zeros((6, 6))
        for i in range(6):
            z = frames[i][:3, :3] @ _UNIT[AXES[i]]
            J[:3, i] = np.cross(z, pe - frames[i][:3, 3])
            J[3:, i] = z
        return J

    def manipulability(self, q) -> float:
        J = self.jacobian(q)
        return float(np.sqrt(max(np.linalg.det(J @ J.T), 0.0)))

    def singularity_report(self, q) -> dict:
        """Distance to each of the three classic singularities of this arm."""
        wc = self.wrist_centre(q)
        gamma = q[2] + self.beta
        return {
            "shoulder_rho_m": float(np.hypot(wc[0], wc[1])),           # wc on the J1 axis
            "elbow_sin_gamma": float(abs(np.sin(gamma))),               # arm fully stretched / folded
            "wrist_sin_q5": float(abs(np.sin(q[4]))),                   # J4 and J6 aligned
            "manipulability": self.manipulability(q),
        }

    # ---------------------------------------------------------------- limits
    def in_limits(self, q, tol: float = 1e-9) -> bool:
        q = np.asarray(q)
        return bool(np.all(q >= self.lower - tol) and np.all(q <= self.upper + tol))

    def _fit_limits(self, q):
        """Shift revolute joints by +-2pi to land inside the limits, if possible."""
        q = wrap(q)
        for i in range(6):
            for k in (0.0, 2 * np.pi, -2 * np.pi):
                if self.lower[i] - 1e-9 <= q[i] + k <= self.upper[i] + 1e-9:
                    q[i] = q[i] + k
                    break
        return q

    # ---------------------------------------------------------------- closed-form IK
    def ik_all(self, T, q4_hint: float = 0.0, q1_hint: float = 0.0) -> list[IKSolution]:
        """All closed-form solutions (up to 8) for a TCP pose T (4x4)."""
        p = self.p
        R, pt = T[:3, :3], T[:3, 3]
        wc = pt - (p.d6) * R[:, 0]                       # tool approach axis = TCP x
        rho = np.hypot(wc[0], wc[1])
        phi = np.arctan2(wc[1], wc[0]) if rho > 1e-9 else q1_hint

        sols: list[IKSolution] = []
        for shoulder, q1 in (("front", phi), ("back", phi + np.pi)):
            c1, s1 = np.cos(q1), np.sin(q1)
            x_planar = c1 * wc[0] + s1 * wc[1]              # wc in the J1-rotated frame
            r = x_planar - p.a1
            s = wc[2] - p.d1
            D = (r * r + s * s - p.a2 ** 2 - self.L3 ** 2) / (2 * p.a2 * self.L3)
            if abs(D) > 1 + 1e-9:
                continue                                    # out of reach for this branch
            D = np.clip(D, -1, 1)
            for elbow, gamma in (("up", np.arccos(D)), ("down", -np.arccos(D))):
                q2 = np.arctan2(r, s) - np.arctan2(self.L3 * np.sin(gamma), p.a2 + self.L3 * np.cos(gamma))
                q3 = gamma - self.beta
                R03 = rot("z", q1) @ rot("y", q2 + q3)
                M = R03.T @ R                               # = Rx(q4) Ry(q5) Rx(q6)
                c5 = np.clip(M[0, 0], -1, 1)
                s5 = np.hypot(M[0, 1], M[0, 2])
                for wrist, sgn in (("noflip", 1.0), ("flip", -1.0)):
                    if s5 < 1e-6:                           # wrist singularity: q4, q6 coupled
                        q5 = 0.0 if c5 > 0 else np.pi
                        q4 = q4_hint
                        # M = Rx(q4) Ry(q5) Rx(q6): pick q6 so that Rx(q4+-q6) matches
                        ang = np.arctan2(M[2, 1], M[1, 1])
                        q6 = (ang - q4) if c5 > 0 else (q4 - ang)
                        if wrist == "flip":
                            continue
                    else:
                        q5 = np.arctan2(sgn * s5, c5)
                        q4 = np.arctan2(sgn * M[1, 0], -sgn * M[2, 0])
                        q6 = np.arctan2(sgn * M[0, 1], sgn * M[0, 2])
                    q = self._fit_limits(np.array([q1, q2, q3, q4, q5, q6]))
                    sols.append(IKSolution(q, shoulder, elbow, wrist, self.in_limits(q)))
        return sols

    def ik(self, T, q_ref=None, weights=None, validator=None) -> np.ndarray | None:
        """Best valid IK solution, closest to q_ref (weighted, wrap-aware).

        validator: optional callable q -> bool (e.g. collision check).
        Returns None if the pose is unreachable within limits.
        """
        q_ref = np.zeros(6) if q_ref is None else np.asarray(q_ref, float)
        w = np.array([2.0, 2.0, 1.5, 1.0, 1.0, 0.7]) if weights is None else np.asarray(weights)
        cands = [s.q for s in self.ik_all(T, q4_hint=q_ref[3], q1_hint=q_ref[0]) if s.in_limits]
        cands.sort(key=lambda q: float(np.sum(w * np.abs(q - q_ref))))
        for q in cands:                      # cheapest first; collision-check lazily
            if validator is None or validator(q):
                return q
        return None

    # ---------------------------------------------------------------- numerical IK (for cross-checking)
    def ik_numeric(self, T, q0, iters: int = 200, tol: float = 1e-8, lam: float = 0.02):
        """Damped-least-squares IK; used only to validate the closed-form solver."""
        q = np.array(q0, float)
        for _ in range(iters):
            F = self.fk(q)
            e = np.hstack([T[:3, 3] - F[:3, 3], rot_error(T[:3, :3], F[:3, :3])])
            if np.linalg.norm(e) < tol:
                break
            J = self.jacobian(q)
            lam_k = lam * min(1.0, 10 * np.linalg.norm(e))      # less damping near convergence
            q = q + J.T @ np.linalg.solve(J @ J.T + lam_k ** 2 * np.eye(6), e)
        return q

    # ---------------------------------------------------------------- reach helpers
    @property
    def max_wc_reach(self) -> float:
        """Max distance from the J2 axis to the wrist centre."""
        return self.p.a2 + self.L3

    def tool_pose(self, xyz, approach=(1, 0, 0), roll: float = 0.0) -> np.ndarray:
        """TCP pose with the tool x-axis along `approach`, rolled by `roll` about it."""
        a = np.asarray(approach, float)
        a /= np.linalg.norm(a)
        ref = np.array([0, 0, 1.0]) if abs(a[2]) < 0.9 else np.array([1.0, 0, 0])
        y = np.cross(ref, a)
        y /= np.linalg.norm(y)
        z = np.cross(a, y)
        R = np.column_stack([a, y, z]) @ rot("x", roll)
        return make_T(R, xyz)
