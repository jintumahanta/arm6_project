"""Hand features (from 21 MediaPipe landmarks) and the gesture -> TCP target mapping.

Shared by the Windows webcam sender, the ROS 2 gesture bridge and the standalone demo,
so every path uses identical maths.

Gestures
  open hand, move     -> TCP follows (left/right, up/down; hand closer to camera = reach forward)
  pinch thumb+index   -> close gripper (release the pinch to open), with hysteresis
  rotate the hand     -> tool roll about the approach axis
  make a fist         -> CLUTCH: target freezes (re-position your hand, then open it again)
  no hand for 0.5 s   -> hold the last target (dead-man behaviour)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .filters import OneEuroFilter, rate_limit

# MediaPipe hand landmark indices
WRIST, THUMB_TIP, INDEX_MCP, INDEX_TIP, MIDDLE_MCP, MIDDLE_TIP = 0, 4, 5, 8, 9, 12
RING_MCP, RING_TIP, PINKY_MCP, PINKY_TIP = 13, 16, 17, 20


def hand_features(lm) -> dict:
    """lm: (21, 3) normalised landmarks (x right, y down in [0,1], z relative depth)."""
    lm = np.asarray(lm, float)
    palm = float(np.linalg.norm(lm[MIDDLE_MCP, :2] - lm[WRIST, :2]))
    palm = max(palm, 1e-4)
    pinch = float(np.linalg.norm(lm[THUMB_TIP, :2] - lm[INDEX_TIP, :2]) / palm)
    v = lm[PINKY_MCP, :2] - lm[INDEX_MCP, :2]
    roll = float(np.arctan2(v[1], v[0]))                    # absolute; used relative to the engage pose
    tips, mcps = [INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP], [INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]
    curled = sum(np.linalg.norm(lm[t, :2] - lm[WRIST, :2]) < np.linalg.norm(lm[m, :2] - lm[WRIST, :2]) * 1.15
                 for t, m in zip(tips, mcps))
    centre = lm[[WRIST, INDEX_MCP, PINKY_MCP], :2].mean(0)
    return {"valid": True, "x": float(centre[0]), "y": float(centre[1]), "palm": palm,
            "pinch": pinch, "roll": roll, "fist": bool(curled >= 4)}


@dataclass
class GestureConfig:
    # TCP workspace box mapped from the camera image (base frame, metres)
    x_range: tuple = (0.20, 0.48)       # depth: far hand -> x_range[0], near hand -> x_range[1]
    y_range: tuple = (-0.25, 0.25)
    z_range: tuple = (0.08, 0.40)
    palm_far: float = 0.10              # palm size (normalised) when the hand is far from the camera
    palm_near: float = 0.22
    img_margin: float = 0.12            # ignore the outer 12% of the image (hard to reach)
    mirror: bool = True                 # selfie view: move hand right -> robot moves to its right
    pinch_close: float = 0.35
    pinch_open: float = 0.55
    roll_gain: float = 1.0
    roll_limit: float = np.radians(90)
    max_speed: float = 0.25             # m/s cap on the target motion
    lost_timeout: float = 0.5
    min_cutoff: float = 0.8             # One-Euro parameters
    beta: float = 4.0


class GestureMapper:
    def __init__(self, cfg: GestureConfig | None = None, start=None):
        """start=None: the first engagement maps absolutely (hand position -> workspace);
        every later re-engagement after a clutch (fist) is relative, so nothing jumps."""
        self.cfg = cfg or GestureConfig()
        self.filt = OneEuroFilter(self.cfg.min_cutoff, self.cfg.beta)
        self.roll_filt = OneEuroFilter(1.0, 0.5)
        self.target = None if start is None else np.array(start, float)
        self.roll = 0.0
        self.grip_open = True
        self.active = False
        self.offset = np.zeros(3)          # clutch offset so the target does not jump on re-engage
        self.roll_offset = 0.0
        self._clutched = True
        self._last_seen = -1e9
        self._last_t = None

    def _raw(self, f) -> np.ndarray:
        c = self.cfg
        def norm(v):
            return np.clip((v - c.img_margin) / (1 - 2 * c.img_margin), 0, 1)
        u, v = norm(f["x"]), norm(f["y"])
        if c.mirror:
            u = 1 - u
        y = c.y_range[0] + u * (c.y_range[1] - c.y_range[0])
        z = c.z_range[1] - v * (c.z_range[1] - c.z_range[0])
        d = np.clip((f["palm"] - c.palm_far) / (c.palm_near - c.palm_far), 0, 1)
        x = c.x_range[0] + d * (c.x_range[1] - c.x_range[0])
        return np.array([x, y, z])

    def update(self, f: dict | None, t: float) -> dict:
        c = self.cfg
        dt = 0.033 if self._last_t is None else max(t - self._last_t, 1e-3)
        self._last_t = t
        if not f or not f.get("valid", False):
            if t - self._last_seen > c.lost_timeout:
                self.active, self._clutched = False, True
            return self.state("no_hand")
        self._last_seen = t
        if f["fist"]:
            self.active, self._clutched = False, True
            return self.state("clutch")
        raw = self._raw(f)
        if self.target is None:                    # very first engagement: absolute mapping
            self.target = raw.copy()
        if self._clutched:                         # re-engage: keep the target where it is
            self.filt.reset()
            self.offset = self.target - raw
            self.roll_filt.reset()
            self.roll_offset = self.roll - f["roll"] * c.roll_gain
            self._clutched = False
        sm = self.filt(raw + self.offset, t)
        lo = np.array([c.x_range[0], c.y_range[0], c.z_range[0]])
        hi = np.array([c.x_range[1], c.y_range[1], c.z_range[1]])
        self.target = np.clip(rate_limit(self.target, sm, c.max_speed * dt), lo, hi)
        r = float(np.angle(np.exp(1j * (f["roll"] * c.roll_gain + self.roll_offset))))
        self.roll = float(np.clip(self.roll_filt(np.array([r]), t)[0], -c.roll_limit, c.roll_limit))
        if self.grip_open and f["pinch"] < c.pinch_close:
            self.grip_open = False
        elif not self.grip_open and f["pinch"] > c.pinch_open:
            self.grip_open = True
        self.active = True
        return self.state("tracking")

    def state(self, mode: str) -> dict:
        tgt = np.array([0.30, 0.0, 0.25]) if self.target is None else self.target.copy()
        return {"mode": mode, "active": self.active, "target": tgt,
                "roll": self.roll, "grip_open": self.grip_open}
