"""Streaming Cartesian teleoperation (RViz interactive marker and/or gesture targets).

sub  /arm6/target_pose      geometry_msgs/PoseStamped  (from gesture_bridge or anything else)
sub  /arm6/gripper_target   std_msgs/Float64           (0 = closed, 1 = open)
sub  /arm6/teleop_enable    std_msgs/Bool
pub  /arm_controller/joint_trajectory, /gripper_controller/joint_trajectory  (streaming)
pub  /arm6/teleop_status    std_msgs/String (JSON)
pub  /arm6/teleop_marker    visualization_msgs/Marker  (green = tracking, orange = clamped, red = held)
Interactive marker "tcp_goal" in RViz: drag/rotate it and the arm follows through the IK.
The node only streams while targets keep arriving (stale > 0.5 s -> idle), so it never
fights the pick-and-place task server.
"""
from __future__ import annotations

import json
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64, String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from visualization_msgs.msg import Marker

from .core.kinematics import Arm6, quat_to_R
from .core.scene import Scene
from .core.teleop import TeleopIK
from .ros_utils import T_to_pose, sec_to_duration

try:   # interactive markers are optional (package ros-humble-interactive-markers)
    from interactive_markers.interactive_marker_server import InteractiveMarkerServer
    from visualization_msgs.msg import InteractiveMarker, InteractiveMarkerControl, InteractiveMarkerFeedback
    HAVE_IM = True
except ImportError:   # pragma: no cover
    HAVE_IM = False


class TeleopNode(Node):
    def __init__(self):
        super().__init__("teleop_node")
        self.declare_parameter("rate_hz", 50.0)
        self.declare_parameter("avoid_scene", True)
        self.declare_parameter("speed_scale", 0.6)
        self.declare_parameter("interactive_marker", True)
        self.declare_parameter("stale_after", 0.5)
        self.arm = Arm6()
        obs = Scene().obstacles(include_boxes=False) if self.get_parameter("avoid_scene").value else []
        self.tele = TeleopIK(self.arm, obs, speed_scale=float(self.get_parameter("speed_scale").value))
        self.rate = float(self.get_parameter("rate_hz").value)
        self.q_meas = None
        self.q_cmd = None
        self.enabled = True
        self.target = None          # (p, R or None, roll)
        self.t_target = -1e9
        self.grip = None
        self.t_grip = -1e9
        self.streaming = False
        self.latched = False        # interactive-marker goals persist until reached

        self.create_subscription(JointState, "/joint_states", self._js, 10)
        self.create_subscription(PoseStamped, "/arm6/target_pose", self._target, 10)
        self.create_subscription(Float64, "/arm6/gripper_target", self._grip, 10)
        self.create_subscription(Bool, "/arm6/teleop_enable", lambda m: setattr(self, "enabled", m.data), 10)
        self.arm_pub = self.create_publisher(JointTrajectory, "/arm_controller/joint_trajectory", 10)
        self.grip_pub = self.create_publisher(JointTrajectory, "/gripper_controller/joint_trajectory", 10)
        self.status_pub = self.create_publisher(String, "/arm6/teleop_status", 10)
        self.mk_pub = self.create_publisher(Marker, "/arm6/teleop_marker", 10)
        self.create_timer(1.0 / self.rate, self._tick)
        self.im = None
        if HAVE_IM and self.get_parameter("interactive_marker").value:
            self.im = InteractiveMarkerServer(self, "tcp_goal")
            self._im_created = False
        self.get_logger().info(f"teleop_node ready (interactive marker: {self.im is not None})")

    # ------------------------------------------------------------- inputs
    def _js(self, msg: JointState):
        idx = {n: i for i, n in enumerate(msg.name)}
        try:
            self.q_meas = np.array([msg.position[idx[n]] for n in self.arm.p.joint_names])
        except KeyError:
            return
        if self.im is not None and not self._im_created:
            self._make_im(self.arm.fk(self.q_meas))

    def _target(self, msg: PoseStamped, latch: bool = False):
        o = msg.pose.orientation
        p = np.array([msg.pose.position.x, msg.pose.position.y, msg.pose.position.z])
        R = quat_to_R([o.x, o.y, o.z, o.w]) if (o.x or o.y or o.z or o.w) else None
        self.target, self.t_target = (p, R, 0.0), time.monotonic()
        self.latched = latch

    def _grip(self, msg: Float64):
        self.grip = float(np.clip(msg.data, 0, 1)) * self.arm.p.finger_travel
        self.t_grip = time.monotonic()

    # ------------------------------------------------------------- interactive marker
    def _make_im(self, T):
        im = InteractiveMarker()
        im.header.frame_id = "base_link"
        im.name, im.description, im.scale = "tcp_goal", "TCP goal (drag me)", 0.12
        im.pose = T_to_pose(T)
        for name, (w, x, y, z) in {"x": (1.0, 1.0, 0.0, 0.0), "y": (1.0, 0.0, 0.0, 1.0),
                                   "z": (1.0, 0.0, 1.0, 0.0)}.items():
            for mode in (InteractiveMarkerControl.MOVE_AXIS, InteractiveMarkerControl.ROTATE_AXIS):
                c = InteractiveMarkerControl()
                c.orientation.w, c.orientation.x, c.orientation.y, c.orientation.z = w, x, y, z
                n = np.sqrt(w * w + x * x + y * y + z * z)
                c.orientation.w, c.orientation.x, c.orientation.y, c.orientation.z = w / n, x / n, y / n, z / n
                c.name = ("move_" if mode == InteractiveMarkerControl.MOVE_AXIS else "rotate_") + name
                c.interaction_mode = mode
                im.controls.append(c)
        self.im.insert(im, feedback_callback=self._im_feedback)
        self.im.applyChanges()
        self._im_created = True

    def _im_feedback(self, fb):
        if fb.event_type == InteractiveMarkerFeedback.POSE_UPDATE:
            ps = PoseStamped()
            ps.pose = fb.pose
            self._target(ps, latch=True)

    # ------------------------------------------------------------- control loop
    def _tick(self):
        now = time.monotonic()
        stale = float(self.get_parameter("stale_after").value)
        active = self.enabled and self.target is not None and (now - self.t_target < stale or self.latched)
        if not active:
            if self.streaming:
                self.streaming = False
                self._status({"mode": "idle"})
            if self.q_meas is not None:
                self.q_cmd = self.q_meas.copy()          # resync to reality while idle
        elif self.q_cmd is not None:
            self.streaming = True
            p, R, roll = self.target
            q_new, st = self.tele.step(self.q_cmd, p, roll, 1.0 / self.rate, R=R)
            if self.latched and (st.get("reason") != "ok" or np.max(np.abs(q_new - self.q_cmd)) < 1e-5):
                self.latched = False                     # reached (or cannot reach): stop streaming
            self.q_cmd = q_new
            jt = JointTrajectory()
            jt.joint_names = list(self.arm.p.joint_names)
            jt.points = [JointTrajectoryPoint(positions=[float(v) for v in q_new],
                                              time_from_start=sec_to_duration(2.0 / self.rate))]
            self.arm_pub.publish(jt)
            self._marker(st)
            self._status({"mode": "tracking", **{k: (v.tolist() if isinstance(v, np.ndarray) else v)
                                                 for k, v in st.items()}})
        if self.enabled and self.grip is not None and now - self.t_grip < stale:
            jt = JointTrajectory()
            jt.joint_names = ["finger_left_joint", "finger_right_joint"]
            jt.points = [JointTrajectoryPoint(positions=[self.grip, self.grip],
                                              time_from_start=sec_to_duration(0.3))]
            self.grip_pub.publish(jt)

    def _status(self, d):
        self.status_pub.publish(String(data=json.dumps(d)))

    def _marker(self, st):
        m = Marker()
        m.header.frame_id = "base_link"
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns, m.id, m.type, m.action = "teleop_target", 0, Marker.SPHERE, Marker.ADD
        p = st["target_used"]
        m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(v) for v in p)
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = m.scale.z = 0.025
        ok = st.get("reason") == "ok"
        m.color.r, m.color.g, m.color.b = ((1.0, 0.55, 0.0) if st["clamped"] else (0.1, 0.9, 0.2)) if ok else (1.0, 0.1, 0.1)
        m.color.a = 0.85
        self.mk_pub.publish(m)


def main(args=None):
    rclpy.init(args=args)
    node = TeleopNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
