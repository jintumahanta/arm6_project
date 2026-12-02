"""End-to-end run of the real ROS node code on the fake rclpy (no ROS 2 needed).

driver + scene/camera + detector + task_server + teleop_node all run together:
  1. the camera renders, the detector localises the red box
  2. a PickPlace goal (use_detection=true) is executed through FollowJointTrajectory
  3. the box must end up on the tray
  4. MoveToPose and streaming teleop are exercised
Prints a JSON summary on the last line (parsed by test_integration.py).
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from fake_ros.install import install  # noqa: E402

bus = install()
import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from arm6_interfaces.action import MoveToPose, PickPlace  # noqa: E402
from geometry_msgs.msg import PoseStamped  # noqa: E402
from rclpy.action import ActionClient  # noqa: E402

from arm6_control.box_detector import BoxDetector  # noqa: E402
from arm6_control.fake_arm_driver import FakeArmDriver  # noqa: E402
from arm6_control.ros_utils import T_to_pose  # noqa: E402
from arm6_control.scene_publisher import ScenePublisher  # noqa: E402
from arm6_control.task_server import TaskServer  # noqa: E402
from arm6_control.teleop_node import TeleopNode  # noqa: E402

out = {}
rclpy.init()
driver, scene, det, task, tele = FakeArmDriver(), ScenePublisher(), BoxDetector(), TaskServer(), TeleopNode()
arm = task.arm

# ---------------------------------------------------------------- 1. perception
time.sleep(2.0)
out["detections"] = len(task.detections)
d = np.median([p for _, p in task.detections], axis=0)
out["detection_error_mm"] = float(np.linalg.norm(d - scene.scene.box("target_box").centre) * 1000)

# ---------------------------------------------------------------- 2. pick & place
stages = []
cli = ActionClient(None, PickPlace, "/arm6/pick_place")
g = PickPlace.Goal()
g.use_detection, g.use_default_place, g.speed_scale = True, True, 1.0
t0 = time.monotonic()
f = cli.send_goal_async(g, feedback_callback=lambda m: stages.append(m.feedback.stage)
                        if not stages or stages[-1] != m.feedback.stage else None)
rf = f.result().get_result_async()
while not rf.done() and time.monotonic() - t0 < 60:
    time.sleep(0.05)
res = rf.result().result
out["pick_success"] = bool(res.success)
out["pick_message"] = res.message
out["planning_time"] = float(res.planning_time)
out["execution_time"] = float(res.execution_time)
out["stages"] = stages
box = scene.scene.box("target_box").centre
out["box_final"] = np.round(box, 4).tolist()
out["box_on_tray_error_mm"] = float(np.linalg.norm(box - scene.scene.place_position) * 1000)
out["attached_after"] = scene.attached

# ---------------------------------------------------------------- 3. MoveToPose
mcli = ActionClient(None, MoveToPose, "/arm6/move_to_pose")
mg = MoveToPose.Goal()
T_goal = arm.tool_pose([0.32, 0.12, 0.22], approach=(1, 0, 0))
mg.target, mg.cartesian, mg.speed_scale = T_to_pose(T_goal), True, 1.0
mrf = mcli.send_goal_async(mg).result().get_result_async()
t0 = time.monotonic()
while not mrf.done() and time.monotonic() - t0 < 30:
    time.sleep(0.05)
mres = mrf.result().result
time.sleep(0.1)
out["move_success"] = bool(mres.success)
out["move_tcp_error_mm"] = float(np.linalg.norm(arm.fk(driver.state["arm"])[:3, 3] - T_goal[:3, 3]) * 1000)

# ---------------------------------------------------------------- 4. streaming teleop
target = np.array([0.28, -0.10, 0.30])
ps = PoseStamped()
ps.pose = T_to_pose(arm.tool_pose(target, (1, 0, 0), 0.3))
t0 = time.monotonic()
while time.monotonic() - t0 < 3.0:
    bus.publish("/arm6/target_pose", ps)
    time.sleep(1 / 30)
time.sleep(0.3)
out["teleop_tcp_error_mm"] = float(np.linalg.norm(arm.fk(driver.state["arm"])[:3, 3] - target) * 1000)
# unreachable target must be clamped / held, never violate limits
ps.pose = T_to_pose(arm.tool_pose([1.5, 0.0, 0.3], (1, 0, 0)))
t0 = time.monotonic()
while time.monotonic() - t0 < 1.5:
    bus.publish("/arm6/target_pose", ps)
    time.sleep(1 / 30)
q = driver.state["arm"]
out["teleop_unreachable_in_limits"] = bool(arm.in_limits(q))
out["teleop_unreachable_collision_free"] = bool(task.planner.cc.is_free(q))
rclpy.try_shutdown()
print(json.dumps(out))
