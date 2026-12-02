"""Signal conditioning for gesture teleoperation."""
from __future__ import annotations

import numpy as np


class OneEuroFilter:
    """One-Euro filter (Casiez et al., CHI 2012): low lag when moving fast,
    strong smoothing when the hand is (almost) still. Works on vectors."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.02, d_cutoff: float = 1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x_prev = None
        self.dx_prev = None
        self.t_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self):
        self.x_prev = self.dx_prev = self.t_prev = None

    def __call__(self, x, t: float):
        x = np.asarray(x, float)
        if self.x_prev is None:
            self.x_prev, self.dx_prev, self.t_prev = x, np.zeros_like(x), t
            return x
        dt = max(t - self.t_prev, 1e-4)
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * np.linalg.norm(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev, self.dx_prev, self.t_prev = x_hat, dx_hat, t
        return x_hat


def rate_limit(x_prev, x_new, max_step):
    """Limit the Euclidean step between consecutive targets."""
    d = np.asarray(x_new) - np.asarray(x_prev)
    n = np.linalg.norm(d)
    return np.asarray(x_new) if n <= max_step else np.asarray(x_prev) + d * (max_step / n)


class WorkspaceLimiter:
    """Keeps a Cartesian TCP target inside a safe box + a reach sphere about the shoulder."""

    def __init__(self, arm, box_lo=(0.10, -0.40, 0.06), box_hi=(0.55, 0.40, 0.55), reach_frac=0.92):
        self.arm = arm
        self.lo, self.hi = np.array(box_lo), np.array(box_hi)
        self.reach_frac = reach_frac

    def __call__(self, p_tcp, approach):
        p = np.clip(np.asarray(p_tcp, float), self.lo, self.hi)
        a = np.asarray(approach, float) / np.linalg.norm(approach)
        prm = self.arm.p
        wc = p - prm.d6 * a
        phi = np.arctan2(wc[1], wc[0])
        sh = np.array([prm.a1 * np.cos(phi), prm.a1 * np.sin(phi), prm.d1])
        v = wc - sh
        rmax = self.arm.max_wc_reach * self.reach_frac
        if np.linalg.norm(v) > rmax:
            wc = sh + v * (rmax / np.linalg.norm(v))
            p = wc + prm.d6 * a
        return p
