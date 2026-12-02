"""Capsule-based self-collision, ground and scene collision checks."""
from __future__ import annotations

import numpy as np

from .kinematics import Arm6


def seg_seg_dist(p1, q1, p2, q2) -> float:
    """Minimum distance between segments p1-q1 and p2-q2 (Ericson, RTCD 5.1.9)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    eps = 1e-12
    if a <= eps and e <= eps:
        return float(np.linalg.norm(r))
    if a <= eps:
        s, t = 0.0, np.clip(f / e, 0, 1)
    else:
        c = d1 @ r
        if e <= eps:
            t, s = 0.0, np.clip(-c / a, 0, 1)
        else:
            b = d1 @ d2
            den = a * e - b * b
            s = np.clip((b * f - c * e) / den, 0, 1) if den > eps else 0.0
            t = (b * s + f) / e
            if t < 0:
                t, s = 0.0, np.clip(-c / a, 0, 1)
            elif t > 1:
                t, s = 1.0, np.clip((b - c) / a, 0, 1)
    return float(np.linalg.norm((p1 + d1 * s) - (p2 + d2 * t)))


def point_aabb_dist(p, lo, hi) -> float:
    return float(np.linalg.norm(np.maximum(np.maximum(lo - p, 0), p - hi)))


class CollisionChecker:
    """Approximates each link by a capsule (segment + radius)."""

    def __init__(self, arm: Arm6, margin: float = 0.005):
        self.arm = arm
        self.margin = margin
        p = arm.p
        self.radii = {
            "base": 0.105, "turret": 0.060, "upper": 0.030,
            "elbow": 0.040, "forearm": 0.022, "gripper": 0.024,
        }
        self.pairs = [("forearm", "base"), ("forearm", "turret"), ("gripper", "base"),
                      ("gripper", "turret"), ("gripper", "upper"), ("elbow", "turret"),
                      ("gripper", "elbow")]
        self._p = p

    # carried box: sphere at TCP + payload_offset (tool frame), radius = half box size
    payload_offset = np.array([0.02, 0.0, 0.0])
    payload_radius = 0.0

    def capsules(self, q) -> dict:
        F = self.arm.fk_all(q)
        p = self._p
        j2, j3, j4, j5, tcp = F[1][:3, 3], F[2][:3, 3], F[3][:3, 3], F[4][:3, 3], F[6][:3, 3]
        R3 = F[2][:3, :3]
        caps = {
            "base": (np.array([0, 0, 0.0]), np.array([0, 0, 0.02])),
            "turret": (np.array([0, 0, p.j1_height]), j2 - np.array([0, 0, 0.02])),
            "upper": (j2, j3),
            "elbow": (j3 + R3 @ np.array([-0.07, 0, p.a3]), j3 + R3 @ np.array([0.03, 0, p.a3])),
            "forearm": (j4, j5),
            "gripper": (j5, tcp),
        }
        if self.payload_radius > 0:
            c = F[6][:3, :3] @ self.payload_offset + tcp
            caps["payload"] = (c, c)
        return caps

    def set_carrying(self, box_size: float | None, offset_x: float = 0.02):
        """Enable/disable the carried-box collision sphere."""
        self.payload_radius = 0.0 if not box_size else box_size / 2
        self.payload_offset = np.array([offset_x, 0.0, 0.0])
        self.radii["payload"] = self.payload_radius

    def self_collision(self, q) -> list[str]:
        caps = self.capsules(q)
        hits = []
        for a, b in self.pairs:
            d = seg_seg_dist(*caps[a], *caps[b])
            if d < self.radii[a] + self.radii[b] + self.margin:
                hits.append(f"{a}-{b}")
        return hits

    def ground_collision(self, q, floor_z: float = 0.0) -> list[str]:
        caps = self.capsules(q)
        hits = []
        for name in ("elbow", "forearm", "gripper") + (("payload",) if "payload" in caps else ()):
            zmin = min(caps[name][0][2], caps[name][1][2]) - self.radii[name]
            if zmin < floor_z + self.margin:
                hits.append(f"{name}-floor")
        return hits

    def scene_collision(self, q, obstacles) -> list[str]:
        caps = self.capsules(q)
        hits = []
        names = ["upper", "elbow", "forearm", "gripper"] + (["payload"] if "payload" in caps else [])
        for name in names:
            a, b = caps[name]
            pts = a + np.linspace(0, 1, 9)[:, None] * (b - a)
            for ob in obstacles:
                if any(point_aabb_dist(pt, ob.lo, ob.hi) < self.radii[name] + self.margin for pt in pts):
                    hits.append(f"{name}-{ob.name}")
        return hits

    def is_free(self, q, obstacles=()) -> bool:
        return not (self.self_collision(q) or self.ground_collision(q) or
                    (obstacles and self.scene_collision(q, obstacles)))

    def validator(self, obstacles=()):
        return lambda q: self.is_free(q, obstacles)
