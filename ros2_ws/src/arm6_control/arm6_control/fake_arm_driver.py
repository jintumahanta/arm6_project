"""Fake hardware for arm6: a lightweight stand-in for ros2_control + JointTrajectoryController.

It exposes the SAME interfaces as the real controllers in Gazebo / on hardware:
  action  /arm_controller/follow_joint_trajectory       control_msgs/FollowJointTrajectory
  action  /gripper_controller/follow_joint_trajectory   control_msgs/FollowJointTrajectory
  topic   /arm_controller/joint_trajectory               trajectory_msgs/JointTrajectory (streaming)
  topic   /gripper_controller/joint_trajectory           trajectory_msgs/JointTrajectory
  pub     /joint_states                                  sensor_msgs/JointState (100 Hz)
So everything above this node works unchanged with Gazebo (gazebo.launch.py).
Uses ~1-2 % CPU, ideal for a 4.8 GB machine.
"""
from __future__ import annotations

import itertools
import threading
import time

import numpy as np
import rclpy
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from .core.kinematics import Arm6
from .ros_utils import duration_to_sec

_ids = itertools.count(1)


class Segment:
    def __init__(self, idx, times, pos, vel, t0):
        self.id = next(_ids)
        self.idx, self.times, self.pos, self.vel, self.t0 = idx, times, pos, vel, t0

    def sample(self, now):
        t = now - self.t0
        T, P, V = self.times, self.pos, self.vel
        if t >= T[-1]:
            return P[-1], True
        k = int(np.clip(np.searchsorted(T, t) - 1, 0, len(T) - 2))
        h = T[k + 1] - T[k]
        s = (t - T[k]) / h if h > 1e-9 else 1.0
        if V is None:
            return P[k] + s * (P[k + 1] - P[k]), False
        h00, h10 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s           # cubic Hermite
        h01, h11 = -2 * s**3 + 3 * s**2, s**3 - s**2
        return h00 * P[k] + h10 * h * V[k] + h01 * P[k + 1] + h11 * h * V[k + 1], False


class FakeArmDriver(Node):
    def __init__(self):
        super().__init__("fake_arm_driver")
        self.arm = Arm6()
        p = self.arm.p
        self.declare_parameter("rate_hz", 100.0)
        self.declare_parameter("initial_positions", [0.0] * 6)
        self.declare_parameter("start_in_ready_pose", True)
        self.arm_names = list(p.joint_names)
        self.grip_names = ["finger_left_joint", "finger_right_joint"]
        q0 = np.array(self.get_parameter("initial_positions").value, float)
        if self.get_parameter("start_in_ready_pose").value:
            q_ready = self.arm.ik(self.arm.tool_pose([0.22, 0.0, 0.30]), q_ref=np.zeros(6))
            q0 = q_ready if q_ready is not None else q0
        self.state = {"arm": q0.copy(), "gripper": np.array([p.finger_travel] * 2)}
        self.lower = {"arm": p.lower, "gripper": np.zeros(2)}
        self.upper = {"arm": p.upper, "gripper": np.array([p.finger_travel] * 2)}
        self.names = {"arm": self.arm_names, "gripper": self.grip_names}
        self.active: dict[str, Segment | None] = {"arm": None, "gripper": None}
        self.done_ids: set[int] = set()
        self.lock = threading.Lock()

        cb = ReentrantCallbackGroup()
        self.js_pub = self.create_publisher(JointState, "/joint_states", 10)
        self._servers = []
        for g in ("arm", "gripper"):
            self._servers.append(ActionServer(self, FollowJointTrajectory, f"/{g}_controller/follow_joint_trajectory",
                         execute_callback=lambda h, g=g: self._execute(h, g),
                         goal_callback=lambda _g: GoalResponse.ACCEPT,
                         cancel_callback=lambda _h: CancelResponse.ACCEPT, callback_group=cb))
            self.create_subscription(JointTrajectory, f"/{g}_controller/joint_trajectory",
                                     lambda m, g=g: self._start(g, m), 10, callback_group=cb)
        rate = float(self.get_parameter("rate_hz").value)
        self.create_timer(1.0 / rate, self._tick, callback_group=cb)
        self.get_logger().info("fake_arm_driver ready (FollowJointTrajectory + streaming topics)")

    # ------------------------------------------------------------ trajectory handling
    def _start(self, group: str, msg: JointTrajectory) -> int | None:
        names = self.names[group]
        if not msg.points:
            with self.lock:
                self.active[group] = None     # empty trajectory = stop (JTC semantics)
            return None
        try:
            idx = [list(msg.joint_names).index(n) for n in names
                   if not (group == "gripper" and n == "finger_right_joint" and n not in msg.joint_names)]
        except ValueError:
            self.get_logger().error(f"{group}: trajectory joint names {list(msg.joint_names)} do not match {names}")
            return None
        times = np.array([duration_to_sec(pt.time_from_start) for pt in msg.points])
        pos = np.array([[pt.positions[i] for i in idx] for pt in msg.points])
        if group == "gripper" and pos.shape[1] == 1:          # allow commanding only the left finger
            pos = np.hstack([pos, pos])
        have_vel = all(len(pt.velocities) == len(msg.joint_names) for pt in msg.points)
        vel = np.array([[pt.velocities[i] for i in idx] for pt in msg.points]) if have_vel else None
        if vel is not None and vel.shape[1] == 1:
            vel = np.hstack([vel, vel])
        pos = np.clip(pos, self.lower[group], self.upper[group])
        with self.lock:
            cur = self.state[group].copy()
            if times[0] > 1e-6:                                 # prepend the current state (JTC style)
                times = np.concatenate([[0.0], times])
                pos = np.vstack([cur, pos])
                if vel is not None:
                    vel = np.vstack([np.zeros_like(cur), vel])
            if len(times) == 1:
                times = np.array([0.0, 1e-3])
                pos = np.vstack([pos, pos])
                vel = None
            seg = Segment(idx, times, pos, vel, time.monotonic())
            self.active[group] = seg
        return seg.id

    def _tick(self):
        now = time.monotonic()
        with self.lock:
            for g in ("arm", "gripper"):
                seg = self.active[g]
                if seg is None:
                    continue
                q, finished = seg.sample(now)
                self.state[g] = np.clip(q, self.lower[g], self.upper[g])
                if finished:
                    self.done_ids.add(seg.id)
                    self.active[g] = None
            js = JointState()
            js.header.stamp = self.get_clock().now().to_msg()
            js.name = self.arm_names + self.grip_names
            js.position = [float(v) for v in np.concatenate([self.state["arm"], self.state["gripper"]])]
        self.js_pub.publish(js)

    def _execute(self, handle, group):
        res = FollowJointTrajectory.Result()
        sid = self._start(group, handle.request.trajectory)
        if sid is None:
            res.error_code = FollowJointTrajectory.Result.INVALID_JOINTS
            handle.abort()
            return res
        fb = FollowJointTrajectory.Feedback()
        fb.joint_names = self.names[group]
        while rclpy.ok():
            if handle.is_cancel_requested:
                with self.lock:
                    if self.active[group] is not None and self.active[group].id == sid:
                        self.active[group] = None
                handle.canceled()
                return res
            with self.lock:
                if sid in self.done_ids:
                    self.done_ids.discard(sid)
                    break
                preempted = self.active[group] is None or self.active[group].id != sid
                fb.actual = JointTrajectoryPoint(positions=[float(v) for v in self.state[group]])
            if preempted:
                res.error_code = FollowJointTrajectory.Result.PATH_TOLERANCE_VIOLATED
                res.error_string = "preempted by a newer trajectory"
                handle.abort()
                return res
            handle.publish_feedback(fb)
            time.sleep(0.02)
        res.error_code = FollowJointTrajectory.Result.SUCCESSFUL
        handle.succeed()
        return res


def main(args=None):
    rclpy.init(args=args)
    node = FakeArmDriver()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
