"""Simulated RGB camera + OpenCV colour-box detection.

render():  rasterises the shelf scene through the pinhole camera (per-pixel z-buffer,
           Lambert shading, blur, sensor noise) -> BGR image.
detect():  HSV threshold -> largest contour -> two edge cues (front-bottom edge on the
           board plane, back-top edge on the box-top plane) x each shelf level ->
           keep the hypothesis whose implied edge length matches the known box size
           (robust to one edge being occluded) -> 3-D box centre.
The box is assumed axis-aligned (yaw = 0); that limitation is stated in the docs.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .scene import Scene

HSV_RANGES = {
    "red": [((0, 120, 70), (10, 255, 255)), ((170, 120, 70), (180, 255, 255))],
    "blue": [((100, 120, 50), (130, 255, 255))],
    "green": [((40, 80, 50), (85, 255, 255))],
}

_LIGHT = np.array([-0.4, 0.3, 0.85])
_LIGHT = _LIGHT / np.linalg.norm(_LIGHT)


def _box_faces(lo, hi):
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    V = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                  [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]])
    faces = [((0, 3, 7, 4), (-1, 0, 0)), ((1, 2, 6, 5), (1, 0, 0)), ((0, 1, 5, 4), (0, -1, 0)),
             ((3, 2, 6, 7), (0, 1, 0)), ((0, 1, 2, 3), (0, 0, -1)), ((4, 5, 6, 7), (0, 0, 1))]
    return [(V[list(idx)], np.array(n, float)) for idx, n in faces]


_RAY_CACHE: dict = {}


def _pixel_rays(cam):
    """World-frame ray direction per pixel, scaled so the camera-z component is 1 (t = depth)."""
    key = (cam.width, cam.height, cam.fx, cam.fy, tuple(cam.position), tuple(cam.look_at))
    if key not in _RAY_CACHE:
        u, v = np.meshgrid(np.arange(cam.width) + 0.5, np.arange(cam.height) + 0.5)
        pix = np.stack([u, v, np.ones_like(u)], -1) @ np.linalg.inv(cam.K).T
        _RAY_CACHE.clear()
        _RAY_CACHE[key] = pix @ cam.R_world_cam.T
    return _RAY_CACHE[key]


def render(scene: Scene, rng: np.random.Generator | None = None, noise: float = 4.0) -> np.ndarray:
    """Z-buffered flat-shaded rendering (correct occlusion for any arrangement of boxes/shelves)."""
    cam = scene.camera
    H, W = cam.height, cam.width
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = (200, 205, 210)                                # wall (BGR)
    zbuf = np.full((H, W), np.inf)
    D = _pixel_rays(cam)
    polys = []
    floor = np.array([[0.0, -1.5, 0], [3.0, -1.5, 0], [3.0, 1.5, 0], [0.0, 1.5, 0]])
    polys.append((floor, np.array([0, 0, 1.0]), (0.45, 0.45, 0.47)))
    objs = [(o.lo, o.hi, o.color) for o in scene.obstacles() if o.name != "tray"]
    objs += [(b.centre - b.size / 2, b.centre + b.size / 2, b.rgb) for b in scene.boxes]
    for lo, hi, rgb in objs:
        for verts, n in _box_faces(lo, hi):
            if (verts.mean(0) - cam.position) @ n < 0:         # back-face culling
                polys.append((verts, n, rgb))
    mask = np.zeros((H, W), np.uint8)
    for verts, n, rgb in polys:
        uv, depth = cam.project(verts)
        if np.any(depth <= 0.01):
            continue
        mask[:] = 0
        cv2.fillConvexPoly(mask, np.round(uv * 16).astype(np.int32), 1, cv2.LINE_8, shift=4)
        ys, xs = np.nonzero(mask)
        if len(ys) == 0:
            continue
        den = D[ys, xs] @ n
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ((verts[0] - cam.position) @ n) / den
        vis = (t > 0) & (t < zbuf[ys, xs])
        ys, xs, t = ys[vis], xs[vis], t[vis]
        zbuf[ys, xs] = t
        shade = 0.45 + 0.55 * max(n @ _LIGHT, 0.0)
        img[ys, xs] = [int(255 * np.clip(c * shade, 0, 1)) for c in rgb[::-1]]
    rng = rng or np.random.default_rng()
    img = cv2.GaussianBlur(img, (3, 3), 0.8)
    img = np.clip(img.astype(np.float32) + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
    return img


@dataclass
class Detection:
    color: str
    centre: np.ndarray          # 3-D box centre, base frame
    pixel: tuple                # blob centroid (u, v)
    bbox: tuple                 # x, y, w, h
    level: int
    width_error: float          # |measured width - box size| (m), a confidence cue
    area: float


def mask_for(img_bgr, color: str):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    m = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in HSV_RANGES[color]:
        m |= cv2.inRange(hsv, np.array(lo), np.array(hi))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)


def _ray_plane(cam, u, v, z):
    o, d = cam.ray(u, v)
    if abs(d[2]) < 1e-9:
        return None
    t = (z - o[2]) / d[2]
    return o + t * d if t > 0 else None


def detect(img_bgr, scene: Scene, color: str = "red", min_area: float = 150.0) -> Detection | None:
    m = mask_for(img_bgr, color)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(c)
    if area < min_area:
        return None
    M = cv2.moments(c)
    cu, cv_ = M["m10"] / M["m00"], M["m01"] / M["m00"]
    pts = c[:, 0, :].astype(float)
    s = scene.box_size
    vmax, vmin = pts[:, 1].max(), pts[:, 1].min()
    bottom = pts[pts[:, 1] >= vmax - 3]      # front-bottom edge of the box (rests on the board)
    top = pts[pts[:, 1] <= vmin + 3]         # back-top edge of the top face
    # Two independent cues x every shelf level; keep the one whose implied edge length
    # matches the known box size best. If an object occludes one edge, the other wins.
    cues = [(bottom, vmax, 0.0, np.array([s / 2, 0, s / 2])),
            (top, vmin, s, np.array([-s / 2, 0, -s / 2]))]
    best = None
    for edge, v, dz, to_centre in cues:
        uL, uR = edge[:, 0].min(), edge[:, 0].max()
        for lvl, z in enumerate(scene.level_tops):
            pL, pR = _ray_plane(scene.camera, uL, v, z + dz), _ray_plane(scene.camera, uR, v, z + dz)
            if pL is None or pR is None:
                continue
            width = float(np.linalg.norm(pR - pL))
            centre = (pL + pR) / 2 + to_centre
            err = abs(width - s)
            if best is None or err < best.width_error:
                best = Detection(color, centre, (cu, cv_), cv2.boundingRect(c), lvl, err, area)
    return best
