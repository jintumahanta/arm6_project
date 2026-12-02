"""UDP -> ROS bridge for webcam hand tracking.

The webcam + MediaPipe run on Windows (windows/gesture_sender.py), because a webcam
is not visible inside WSL2 by default. The sender streams compact hand features as
JSON over UDP; this node maps them to a TCP target with the shared GestureMapper.

UDP  0.0.0.0:<port>  JSON {"t","valid","x","y","palm","pinch","roll","fist"}
pub  /arm6/target_pose     geometry_msgs/PoseStamped
pub  /arm6/gripper_target  std_msgs/Float64  (0 closed / 1 open)
pub  /arm6/gesture_state   std_msgs/String   (JSON, for debugging)
"""
from __future__ import annotations

import json
import socket
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from std_msgs.msg import Float64, String

from .core.gesture import GestureConfig, GestureMapper
from .core.kinematics import Arm6
from .ros_utils import T_to_pose


class GestureBridge(Node):
    def __init__(self):
        super().__init__("gesture_bridge")
        self.declare_parameter("port", 5005)
        self.declare_parameter("mirror", True)
        self.declare_parameter("x_range", [0.20, 0.48])
        self.declare_parameter("y_range", [-0.25, 0.25])
        self.declare_parameter("z_range", [0.08, 0.40])
        cfg = GestureConfig(
            x_range=tuple(self.get_parameter("x_range").value),
            y_range=tuple(self.get_parameter("y_range").value),
            z_range=tuple(self.get_parameter("z_range").value),
            mirror=bool(self.get_parameter("mirror").value))
        self.mapper = GestureMapper(cfg)
        self.arm = Arm6()
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", int(self.get_parameter("port").value)))
        self.sock.setblocking(False)
        self.pose_pub = self.create_publisher(PoseStamped, "/arm6/target_pose", 10)
        self.grip_pub = self.create_publisher(Float64, "/arm6/gripper_target", 10)
        self.state_pub = self.create_publisher(String, "/arm6/gesture_state", 10)
        self.n_packets = 0
        self.t_report = time.monotonic()
        self.create_timer(1.0 / 60.0, self._poll)
        self.get_logger().info(f"gesture_bridge listening on UDP {self.get_parameter('port').value}")

    def _poll(self):
        latest = None
        while True:
            try:
                data, _ = self.sock.recvfrom(4096)
            except BlockingIOError:
                break
            except OSError:
                break
            try:
                latest = json.loads(data.decode("utf-8"))
                self.n_packets += 1
            except (ValueError, UnicodeDecodeError):
                continue
        now = time.monotonic()
        if now - self.t_report > 5.0:
            self.get_logger().info(f"gesture packets/s: {self.n_packets / (now - self.t_report):.1f}")
            self.n_packets, self.t_report = 0, now
        if latest is None:
            st = self.mapper.update(None, now)
        else:
            st = self.mapper.update(latest, now)
        self.state_pub.publish(String(data=json.dumps({"mode": st["mode"], "grip_open": st["grip_open"],
                                                       "target": np.round(st["target"], 3).tolist()})))
        if not st["active"]:
            return                                    # clutch / no hand: teleop goes idle and holds
        ps = PoseStamped()
        ps.header.frame_id = "base_link"
        ps.header.stamp = self.get_clock().now().to_msg()
        ps.pose = T_to_pose(self.arm.tool_pose(st["target"], (1, 0, 0), st["roll"]))
        self.pose_pub.publish(ps)
        self.grip_pub.publish(Float64(data=1.0 if st["grip_open"] else 0.0))


def main(args=None):
    rclpy.init(args=args)
    node = GestureBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.sock.close()
        node.destroy_node()
        rclpy.try_shutdown()
