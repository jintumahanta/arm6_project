"""Demo scene: a two-level shelf in front of the arm, boxes, a drop tray and a camera.

All values are in the arm base frame (base_link: floor of the arm = mounting plate).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class AABB:
    name: str
    lo: np.ndarray
    hi: np.ndarray
    color: tuple = (0.55, 0.38, 0.22)

    @property
    def centre(self):
        return (self.lo + self.hi) / 2

    @property
    def size(self):
        return self.hi - self.lo


@dataclass
class Box:
    name: str
    centre: np.ndarray
    size: float
    color_name: str
    rgb: tuple


@dataclass
class Camera:
    """Pinhole camera, fixed on a mast of the mobile base, looking at the shelf."""
    position: np.ndarray = field(default_factory=lambda: np.array([-0.02, 0.0, 0.50]))
    look_at: np.ndarray = field(default_factory=lambda: np.array([0.52, 0.0, 0.16]))
    width: int = 640
    height: int = 480
    fx: float = 525.0
    fy: float = 525.0

    @property
    def K(self):
        return np.array([[self.fx, 0, self.width / 2], [0, self.fy, self.height / 2], [0, 0, 1.0]])

    @property
    def R_world_cam(self):
        """Columns = camera x (right), y (down), z (forward) in world (optical frame)."""
        zc = self.look_at - self.position
        zc = zc / np.linalg.norm(zc)
        xc = np.cross(zc, [0, 0, 1.0])
        xc /= np.linalg.norm(xc)
        yc = np.cross(zc, xc)
        return np.column_stack([xc, yc, zc])

    def project(self, P):
        """World points (N,3) -> pixels (N,2) and depth (N,)."""
        P = np.atleast_2d(P)
        Pc = (P - self.position) @ self.R_world_cam
        uv = (Pc @ self.K.T)
        return uv[:, :2] / uv[:, 2:3], Pc[:, 2]

    def ray(self, u, v):
        d_cam = np.linalg.solve(self.K, np.array([u, v, 1.0]))
        d = self.R_world_cam @ d_cam
        return self.position.copy(), d / np.linalg.norm(d)


@dataclass
class Scene:
    shelf_front_x: float = 0.40
    shelf_depth: float = 0.30
    shelf_half_width: float = 0.40
    board_thickness: float = 0.02
    level_tops: tuple = (0.10, 0.32)       # top surface z of each shelf board
    box_size: float = 0.06
    tray_centre: np.ndarray = field(default_factory=lambda: np.array([0.02, -0.33, 0.0]))
    tray_size: np.ndarray = field(default_factory=lambda: np.array([0.16, 0.12, 0.02]))
    camera: Camera = field(default_factory=Camera)
    boxes: list = field(default_factory=list)

    def __post_init__(self):
        if not self.boxes:
            s = self.box_size
            self.boxes = [
                Box("target_box", np.array([0.47, 0.06, self.level_tops[0] + s / 2]), s, "red", (0.85, 0.10, 0.10)),
                Box("distractor", np.array([0.50, -0.16, self.level_tops[0] + s / 2]), s, "blue", (0.10, 0.25, 0.85)),
            ]

    # --------------------------------------------------------------- geometry
    def obstacles(self, include_boxes: bool = False, ignore: str | None = None) -> list[AABB]:
        x0, x1 = self.shelf_front_x, self.shelf_front_x + self.shelf_depth
        w, t = self.shelf_half_width, self.board_thickness
        obs = []
        for i, top in enumerate(self.level_tops):
            obs.append(AABB(f"board_{i}", np.array([x0, -w, top - t]), np.array([x1, w, top])))
        obs.append(AABB("post_left", np.array([x0, w, 0.0]), np.array([x1, w + t, self.level_tops[-1]])))
        obs.append(AABB("post_right", np.array([x0, -w - t, 0.0]), np.array([x1, -w, self.level_tops[-1]])))
        obs.append(AABB("back_panel", np.array([x1, -w, 0.0]), np.array([x1 + t, w, self.level_tops[-1]])))
        lo = self.tray_centre - self.tray_size / 2 * np.array([1, 1, 0])
        obs.append(AABB("tray", lo, lo + self.tray_size, (0.3, 0.3, 0.3)))
        if include_boxes:
            for b in self.boxes:
                if b.name == ignore:
                    continue
                h = b.size / 2
                obs.append(AABB(b.name, b.centre - h, b.centre + h, b.rgb))
        return obs

    def box(self, name: str) -> Box:
        return next(b for b in self.boxes if b.name == name)

    @property
    def place_position(self) -> np.ndarray:
        """Box-centre position on the drop tray."""
        return self.tray_centre + np.array([0, 0, self.tray_size[2] + self.box_size / 2])
