"""Small ROS <-> numpy helpers (no cv_bridge needed, avoids NumPy-2 ABI issues)."""
from __future__ import annotations

import numpy as np
from geometry_msgs.msg import Pose
from sensor_msgs.msg import Image

from .core.kinematics import R_to_quat, make_T, quat_to_R


def pose_to_T(pose: Pose) -> np.ndarray:
    q = pose.orientation
    R = quat_to_R([q.x, q.y, q.z, q.w]) if (q.x or q.y or q.z or q.w) else np.eye(3)
    return make_T(R, [pose.position.x, pose.position.y, pose.position.z])


def T_to_pose(T: np.ndarray) -> Pose:
    p = Pose()
    p.position.x, p.position.y, p.position.z = (float(v) for v in T[:3, 3])
    q = R_to_quat(T[:3, :3])
    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = (float(v) for v in q)
    return p


def bgr_to_msg(img: np.ndarray, stamp, frame_id: str) -> Image:
    m = Image()
    m.header.stamp = stamp
    m.header.frame_id = frame_id
    m.height, m.width = img.shape[:2]
    m.encoding = "bgr8"
    m.is_bigendian = 0
    m.step = int(img.shape[1] * 3)
    m.data = np.ascontiguousarray(img, dtype=np.uint8).tobytes()
    return m


def msg_to_bgr(m: Image) -> np.ndarray:
    a = np.frombuffer(bytes(m.data), dtype=np.uint8).reshape(m.height, m.step)
    a = a[:, : m.width * 3].reshape(m.height, m.width, 3)
    return a[:, :, ::-1].copy() if m.encoding == "rgb8" else a.copy()


def duration_to_sec(d) -> float:
    return float(d.sec) + float(d.nanosec) * 1e-9


def sec_to_duration(t: float):
    from builtin_interfaces.msg import Duration
    d = Duration()
    d.sec = int(np.floor(t))
    d.nanosec = int(round((t - np.floor(t)) * 1e9))
    if d.nanosec >= 1_000_000_000:
        d.sec += 1
        d.nanosec -= 1_000_000_000
    return d
