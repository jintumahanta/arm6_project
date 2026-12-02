"""Task-level action servers: PickPlace and MoveToPose.

Plans with the ROS-independent core planner, then executes stage by stage through
standard control_msgs/FollowJointTrajectory clients, so it drives either
fake_arm_driver (RViz) or ros2_control's JointTrajectoryController (Gazebo/hardware).

action  /arm6/pick_place     arm6_interfaces/PickPlace
action  /arm6/move_to_pose   arm6_interfaces/MoveToPose
pub     /arm6/attach         std_msgs/String     (magic grasp)
pub     /arm6/planned_path   visualization_msgs/Marker (TCP path preview)
"""
from __future__ import annotations

import time

import numpy as np
import rclpy
from arm6_interfaces.action import MoveToPose, PickPlace
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import Point, PoseStamped
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from visualization_msgs.msg import Marker

from .core.kinematics import Arm6
from .core.pick_place import PickPlacePlanner
from .core.trajectory import PlanningError, cartesian_move, joint_move
from .ros_utils import pose_to_T, sec_to_duration


class TaskServer(Node):
    def __init__(self):
        super().__init__("task_server")
        self.declare_parameter("point_rate_hz", 50.0)
        self.declare_parameter("detection_max_age", 2.0)
        self.arm = Arm6()
        self.planner = PickPlacePlanner(self.arm)
        self.q = None
        self.detections: list[tuple[float, np.ndarray]] = []
        cb = ReentrantCallbackGroup()
        self.create_subscription(JointState, "/joint_states", self._js, 10, callback_group=cb)
        self.create_subscription(PoseStamped, "/arm6/detected_box", self._det, 10, callback_group=cb)
        self.attach_pub = self.create_publisher(String, "/arm6/attach", 10)
        self.path_pub = self.create_publisher(Marker, "/arm6/planned_path", 1)
        self.arm_client = ActionClient(self, FollowJointTrajectory, "/arm_controller/follow_joint_trajectory",
                                       callback_group=cb)
        self.grip_client = ActionClient(self, FollowJointTrajectory, "/gripper_controller/follow_joint_trajectory",
                                        callback_group=cb)
        self._busy = False
        self.pp_srv = ActionServer(self, PickPlace, "/arm6/pick_place", execute_callback=self._exec_pick_place,
                                   goal_callback=self._goal_cb, cancel_callback=lambda _h: CancelResponse.ACCEPT,
                                   callback_group=cb)
        self.mv_srv = ActionServer(self, MoveToPose, "/arm6/move_to_pose", execute_callback=self._exec_move,
                                   goal_callback=self._goal_cb, cancel_callback=lambda _h: CancelResponse.ACCEPT,
                                   callback_group=cb)
        self.get_logger().info("task_server ready: /arm6/pick_place, /arm6/move_to_pose")

    # ------------------------------------------------------------- inputs
    def _js(self, msg: JointState):
        idx = {n: i for i, n in enumerate(msg.name)}
        try:
            self.q = np.array([msg.position[idx[n]] for n in self.arm.p.joint_names])
        except KeyError:
            pass

    def _det(self, msg: PoseStamped):
        p = msg.pose.position
        self.detections = (self.detections + [(time.monotonic(), np.array([p.x, p.y, p.z]))])[-10:]

    def _goal_cb(self, _goal):
        return GoalResponse.REJECT if self._busy else GoalResponse.ACCEPT

    # ------------------------------------------------------------- execution helpers
    def _wait(self, fut, handle=None, timeout=None) -> bool:
        t0 = time.monotonic()
        while rclpy.ok() and not fut.done():
            if handle is not None and handle.is_cancel_requested:
                return False
            if timeout is not None and time.monotonic() - t0 > timeout:
                return False
            time.sleep(0.005)
        return fut.done()

    def _to_msg(self, tr, kind: str, speed: float) -> JointTrajectory:
        msg = JointTrajectory()
        rate = float(self.get_parameter("point_rate_hz").value)
        step = max(1, int(round(1.0 / (rate * (tr.t[1] - tr.t[0])))) if len(tr.t) > 1 else 1)
        idx = list(range(step, len(tr.t), step))
        if not idx or idx[-1] != len(tr.t) - 1:
            idx.append(len(tr.t) - 1)
        if kind == "arm":
            msg.joint_names = list(self.arm.p.joint_names)
            for k in idx:
                msg.points.append(JointTrajectoryPoint(
                    positions=[float(v) for v in tr.q[k]],
                    velocities=[float(v) * speed for v in tr.qd[k]],
                    time_from_start=sec_to_duration(tr.t[k] / speed)))
        else:
            msg.joint_names = ["finger_left_joint", "finger_right_joint"]
            for k in idx:
                g = float(tr.grip[k])
                msg.points.append(JointTrajectoryPoint(positions=[g, g], time_from_start=sec_to_duration(tr.t[k] / speed)))
        return msg

    def _run(self, client: ActionClient, traj: JointTrajectory, handle) -> tuple[bool, str]:
        if not client.wait_for_server(timeout_sec=5.0):
            return False, "controller action server not available (is the driver / controller running?)"
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = traj
        f = client.send_goal_async(goal)
        if not self._wait(f, timeout=5.0):
            return False, "send_goal timed out"
        gh = f.result()
        if not gh.accepted:
            return False, "trajectory rejected by controller"
        rf = gh.get_result_async()
        if not self._wait(rf, handle):
            gh.cancel_goal_async()
            return False, "canceled"
        res = rf.result().result
        if res.error_code != FollowJointTrajectory.Result.SUCCESSFUL:
            return False, f"controller error {res.error_code}: {res.error_string}"
        return True, "ok"

    def _publish_path(self, tr):
        m = Marker()
        m.header.frame_id = "base_link"
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns, m.id, m.type, m.action = "planned_path", 0, Marker.LINE_STRIP, Marker.ADD
        m.scale.x = 0.004
        m.color.r, m.color.g, m.color.b, m.color.a = 0.0, 0.9, 0.3, 0.9
        m.pose.orientation.w = 1.0
        for k in range(0, len(tr.t), 5):
            p = self.arm.fk(tr.q[k])[:3, 3]
            m.points.append(Point(x=float(p[0]), y=float(p[1]), z=float(p[2])))
        self.path_pub.publish(m)

    def _attach(self, name: str):
        self.attach_pub.publish(String(data=name))

    # ------------------------------------------------------------- PickPlace
    def _exec_pick_place(self, handle):
        self._busy = True
        try:
            return self._pick_place(handle)
        finally:
            self._busy = False

    def _pick_place(self, handle):
        g = handle.request
        res = PickPlace.Result()
        speed = float(g.speed_scale) if 0 < g.speed_scale <= 1 else 1.0
        if self.q is None:
            res.message = "no /joint_states yet"
            handle.abort()
            return res
        if g.use_detection:
            now, max_age = time.monotonic(), float(self.get_parameter("detection_max_age").value)
            fresh = [p for t, p in self.detections if now - t < max_age]
            if not fresh:
                res.message = "no fresh box detection on /arm6/detected_box"
                handle.abort()
                return res
            pick = np.median(np.array(fresh), axis=0)       # robust against a single bad frame
        else:
            pick = np.array([g.pick_position.x, g.pick_position.y, g.pick_position.z])
        place = None if g.use_default_place else np.array([g.place_position.x, g.place_position.y,
                                                            g.place_position.z])
        t0 = time.monotonic()
        try:
            plan = self.planner.plan(self.q.copy(), pick, place)
        except PlanningError as e:
            res.message = f"planning failed: {e}"
            handle.abort()
            return res
        res.planning_time = float(time.monotonic() - t0)
        res.picked_from = Point(x=float(pick[0]), y=float(pick[1]), z=float(pick[2]))
        self._publish_path(plan.trajectory)
        self.get_logger().info(f"pick at {np.round(pick, 3)} planned in {res.planning_time:.2f}s, "
                               f"{plan.report['duration_s']:.1f}s motion")
        total = plan.trajectory.duration
        done_t = 0.0
        t_exec = time.monotonic()
        fb = PickPlace.Feedback()
        for name, tr, attached_after, kind in plan.segments:
            fb.stage, fb.progress = name, float(done_t / total)
            handle.publish_feedback(fb)
            client = self.arm_client if kind == "arm" else self.grip_client
            ok, why = self._run(client, self._to_msg(tr, kind, speed), handle)
            if not ok:
                if handle.is_cancel_requested:
                    handle.canceled()
                else:
                    handle.abort()
                res.message = f"stage '{name}' failed: {why}"
                return res
            if name == "grasp":
                self._attach("target_box")
            elif name == "release":
                self._attach("")
            done_t += tr.duration
        fb.stage, fb.progress = "done", 1.0
        handle.publish_feedback(fb)
        res.success, res.message = True, "box delivered"
        res.execution_time = float(time.monotonic() - t_exec)
        handle.succeed()
        return res

    # ------------------------------------------------------------- MoveToPose
    def _exec_move(self, handle):
        self._busy = True
        try:
            g = handle.request
            res = MoveToPose.Result()
            speed = float(g.speed_scale) if 0 < g.speed_scale <= 1 else 1.0
            if self.q is None:
                res.message = "no /joint_states yet"
                handle.abort()
                return res
            T = pose_to_T(g.target)
            grip = self.planner.open
            try:
                if g.cartesian:
                    tr = cartesian_move(self.arm, self.q, T, grip, self.planner.cc.validator())
                else:
                    q_goal = self.arm.ik(T, q_ref=self.q, validator=self.planner.cc.validator())
                    if q_goal is None:
                        raise PlanningError("target unreachable, outside joint limits or in collision")
                    tr = joint_move(self.arm, self.q, q_goal, grip)
            except PlanningError as e:
                res.message = str(e)
                handle.abort()
                return res
            self._publish_path(tr)
            ok, why = self._run(self.arm_client, self._to_msg(tr, "arm", speed), handle)
            res.success, res.message = ok, why
            res.joint_solution = [float(v) for v in tr.q[-1]]
            (handle.succeed if ok else (handle.canceled if handle.is_cancel_requested else handle.abort))()
            return res
        finally:
            self._busy = False


def main(args=None):
    rclpy.init(args=args)
    node = TaskServer()
    ex = MultiThreadedExecutor(num_threads=6)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
