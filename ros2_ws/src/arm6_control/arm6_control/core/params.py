"""Load the arm parameter YAML (the single source of truth).

Search order for the YAML:
  1. explicit path argument
  2. $ARM6_PARAMS environment variable
  3. installed ROS 2 share directory of `arm6_description` (if ament is available)
  4. walk up from this file to find ros2_ws/src/arm6_description/config/arm_params.yaml
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

_REL = Path("arm6_description") / "config" / "arm_params.yaml"


def find_params_file(path: str | os.PathLike | None = None) -> Path:
    if path:
        return Path(path)
    env = os.environ.get("ARM6_PARAMS")
    if env:
        return Path(env)
    try:  # installed ROS 2 workspace
        from ament_index_python.packages import get_package_share_directory

        p = Path(get_package_share_directory("arm6_description")) / "config" / "arm_params.yaml"
        if p.exists():
            return p
    except Exception:
        pass
    here = Path(__file__).resolve()
    for parent in here.parents:
        for cand in (parent / _REL, parent / "src" / _REL, parent / "ros2_ws" / "src" / _REL):
            if cand.exists():
                return cand
    raise FileNotFoundError("arm_params.yaml not found; set ARM6_PARAMS")


@dataclass
class LinkInertial:
    mass: float
    com: np.ndarray            # (3,) in joint frame
    inertia: np.ndarray        # (3,3) about COM, joint-frame axes


@dataclass
class ArmParams:
    j1_height: float
    d1: float
    a1: float
    a2: float
    a3: float
    j4_offset: float
    d4: float
    j6_offset: float
    d6: float
    joint_names: list
    lower: np.ndarray
    upper: np.ndarray
    vmax: np.ndarray
    amax: np.ndarray
    finger_travel: float
    finger_length: float
    finger_vmax: float
    links: list = field(default_factory=list)       # 6 x LinkInertial
    payload_mass: float = 0.5
    payload_com: np.ndarray = field(default_factory=lambda: np.zeros(3))
    safety_factor: float = 2.0
    gravity: float = 9.81
    source: str = "unknown"
    raw: dict = field(default_factory=dict)


def _inertia(spec: dict) -> np.ndarray:
    m = float(spec["mass"])
    if spec["shape"] == "cylinder":
        r, L = float(spec["radius"]), float(spec["length"])
        i_ax = 0.5 * m * r * r
        i_tr = m * (3 * r * r + L * L) / 12.0
        idx = "xyz".index(spec["axis"])
        d = [i_tr, i_tr, i_tr]
        d[idx] = i_ax
        return np.diag(d)
    if spec["shape"] == "box":
        x, y, z = (float(v) for v in spec["size"])
        return np.diag([m * (y * y + z * z) / 12, m * (x * x + z * z) / 12, m * (x * x + y * y) / 12])
    raise ValueError(f"unknown shape {spec['shape']}")


def load_params(path: str | os.PathLike | None = None) -> ArmParams:
    f = find_params_file(path)
    with open(f, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    k, j, g = raw["kinematics"], raw["joints"], raw["gripper"]
    links = []
    for i in range(1, 7):
        s = raw["links"][f"link_{i}"]
        links.append(LinkInertial(float(s["mass"]), np.array(s["com"], float), _inertia(s)))
    return ArmParams(
        j1_height=k["j1_height"], d1=k["d1"], a1=k["a1"], a2=k["a2"], a3=k["a3"],
        j4_offset=k["j4_offset"], d4=k["d4"], j6_offset=k["j6_offset"], d6=k["d6"],
        joint_names=list(j["names"]),
        lower=np.radians(j["lower_deg"]), upper=np.radians(j["upper_deg"]),
        vmax=np.radians(j["vmax_deg_s"]), amax=np.radians(j["amax_deg_s2"]),
        finger_travel=g["finger_travel"], finger_length=g["finger_length"], finger_vmax=g["vmax"],
        links=links,
        payload_mass=float(raw["payload"]["mass"]),
        payload_com=np.array(raw["payload"]["com_from_tcp"], float),
        safety_factor=float(raw["sizing"]["safety_factor"]),
        gravity=float(raw["sizing"]["gravity"]),
        source=raw.get("meta", {}).get("dimension_source", "unknown"),
        raw=raw,
    )
