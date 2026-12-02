"""Recursive Newton-Euler inverse dynamics + motor sizing for arm6.

tau = M(q) qdd + C(q, qd) qd + g(q)

Implemented in the world frame (all link frames are axis-aligned at q = 0, so
link inertias rotate with the joint frame R_i). Gravity enters as an upward
base acceleration (+g), the standard RNEA trick.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .kinematics import AXES, _UNIT, Arm6


class Dynamics:
    def __init__(self, arm: Arm6, payload: float | None = None):
        self.arm = arm
        self.g = arm.p.gravity
        self.set_payload(arm.p.payload_mass if payload is None else payload)

    def set_payload(self, m_payload: float):
        """Lump the payload (point mass at the TCP) into link 6."""
        p = self.arm.p
        self.m = [l.mass for l in p.links]
        self.c = [l.com.copy() for l in p.links]
        self.I = [l.inertia.copy() for l in p.links]
        if m_payload > 0:
            m6, c6, I6 = self.m[5], self.c[5], self.I[5]
            cp = np.array([p.d6 - p.j6_offset, 0, 0]) + p.payload_com   # payload in J6 frame
            m = m6 + m_payload
            c = (m6 * c6 + m_payload * cp) / m
            def shift(I, mass, d):          # parallel-axis theorem
                return I + mass * (d @ d * np.eye(3) - np.outer(d, d))
            self.m[5], self.c[5] = m, c
            self.I[5] = shift(I6, m6, c6 - c) + shift(np.zeros((3, 3)), m_payload, cp - c)
        self.payload = m_payload

    def add_point_mass(self, link: int, mass: float, com):
        """Add e.g. a motor (point mass) to link index 0..5 (com in that link's joint frame)."""
        com = np.asarray(com, float)
        m0, c0 = self.m[link], self.c[link]
        m = m0 + mass
        c = (m0 * c0 + mass * com) / m
        def shift(I, mm, d):
            return I + mm * (d @ d * np.eye(3) - np.outer(d, d))
        self.I[link] = shift(self.I[link], m0, c0 - c) + shift(np.zeros((3, 3)), mass, com - c)
        self.m[link], self.c[link] = m, c

    def rnea(self, q, qd, qdd, gravity: bool = True) -> np.ndarray:
        F = self.arm.fk_all(q)
        R = [f[:3, :3] for f in F[:6]]
        P = [f[:3, 3] for f in F[:6]]
        z = [R[i] @ _UNIT[AXES[i]] for i in range(6)]

        w = np.zeros(3)
        dw = np.zeros(3)
        a = np.array([0, 0, self.g if gravity else 0.0])   # acceleration of the previous joint origin
        p_prev = np.zeros(3)
        Fc, Nc, Cw = [], [], []
        for i in range(6):
            a = a + np.cross(dw, P[i] - p_prev) + np.cross(w, np.cross(w, P[i] - p_prev))
            dw = dw + z[i] * qdd[i] + np.cross(w, z[i] * qd[i])
            w = w + z[i] * qd[i]
            c = R[i] @ self.c[i]                      # COM offset from joint origin, world
            ac = a + np.cross(dw, c) + np.cross(w, np.cross(w, c))
            Iw = R[i] @ self.I[i] @ R[i].T
            Fc.append(self.m[i] * ac)
            Nc.append(Iw @ dw + np.cross(w, Iw @ w))
            Cw.append(c)
            p_prev = P[i]

        tau = np.zeros(6)
        f = np.zeros(3)
        n = np.zeros(3)
        for i in reversed(range(6)):
            r_next = (P[i + 1] - P[i]) if i < 5 else np.zeros(3)
            n = Nc[i] + n + np.cross(Cw[i], Fc[i]) + np.cross(r_next, f)
            f = Fc[i] + f
            tau[i] = n @ z[i]
        return tau

    def gravity_torque(self, q) -> np.ndarray:
        return self.rnea(q, np.zeros(6), np.zeros(6))

    def potential_energy(self, q) -> float:
        F = self.arm.fk_all(q)
        V = 0.0
        for i in range(6):
            c = F[i][:3, :3] @ self.c[i] + F[i][:3, 3]
            V += self.m[i] * self.g * c[2]
        return V

    def mass_matrix(self, q) -> np.ndarray:
        M = np.zeros((6, 6))
        for j in range(6):
            e = np.zeros(6)
            e[j] = 1.0
            M[:, j] = self.rnea(q, np.zeros(6), e, gravity=False)
        return M

    def trajectory_torques(self, tr) -> np.ndarray:
        return np.array([self.rnea(tr.q[k], tr.qd[k], tr.qdd[k]) for k in range(len(tr.t))])


# ----------------------------------------------------------------------------- motor sizing
@dataclass
class ActuatorOption:
    name: str
    motor_torque: float      # usable continuous torque at the motor shaft [N m]
    motor_speed_rpm: float   # usable speed at that torque
    ratios: tuple            # available reduction ratios
    efficiency: float
    mass: float


# Generic actuator classes (datasheet-typical values, derated). Not vendor claims.
ACTUATORS = [
    ActuatorOption("NEMA17 stepper (0.45 N m hold, ~50% usable) + planetary",
                   0.22, 600, (5, 10, 14, 19, 27, 51), 0.75, 0.55),
    ActuatorOption("NEMA17 stepper + cycloidal/harmonic",
                   0.22, 600, (30, 50, 80, 100), 0.70, 0.75),
    ActuatorOption("NEMA23 stepper (1.26 N m hold, ~50% usable) + planetary",
                   0.63, 500, (5, 10, 15, 20, 30, 50), 0.75, 1.30),
    ActuatorOption("Hobby/smart serial servo, 20-35 kg cm class (geared)",
                   2.0, 50, (1,), 1.0, 0.07),
]


def size_joint(required_torque: float, required_speed: float) -> dict:
    """Pick the lightest actuator/ratio meeting torque (incl. SF) and speed."""
    best = None
    for a in ACTUATORS:
        for N in a.ratios:
            t_out = a.motor_torque * N * a.efficiency
            w_out = a.motor_speed_rpm / N * 2 * np.pi / 60
            if t_out >= required_torque and w_out >= required_speed:
                cand = {"actuator": a.name, "ratio": N, "output_torque": t_out,
                        "output_speed_deg_s": np.degrees(w_out), "mass": a.mass,
                        "torque_margin": t_out / required_torque}
                if best is None or (cand["mass"], N) < (best["mass"], best["ratio"]):
                    best = cand
                break
    if best is not None:
        best["speed_limited"] = False
        return best
    # nothing meets both: report the fastest option that still meets the torque (speed-limited)
    alt = None
    for a in ACTUATORS:
        for N in a.ratios:
            t_out = a.motor_torque * N * a.efficiency
            if t_out >= required_torque:
                w = np.degrees(a.motor_speed_rpm / N * 2 * np.pi / 60)
                if alt is None or w > alt["output_speed_deg_s"]:
                    alt = {"actuator": a.name, "ratio": N, "output_torque": t_out, "output_speed_deg_s": w,
                           "mass": a.mass, "torque_margin": t_out / required_torque, "speed_limited": True}
                break
    return alt or {"actuator": "NONE FOUND (raise ratio or motor size)", "speed_limited": True}
