"""Register the fake rclpy / message modules in sys.modules (TEST ONLY)."""
import sys
import types

from . import fake_ros_core as F


def _mod(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m


def _action(name, **result_consts):
    return F.msg_class(name, Goal=F.msg_class(name + "_Goal"), Result=F.msg_class(name + "_Result", **result_consts),
                       Feedback=F.msg_class(name + "_Feedback"))


def install():
    rclpy = _mod("rclpy", init=lambda args=None: F.BUS.start(), ok=lambda: F.BUS.running,
                 try_shutdown=lambda: setattr(F.BUS, "running", False),
                 spin=lambda node: None, spin_until_future_complete=lambda n, f, timeout_sec=None: None)
    rclpy.node = _mod("rclpy.node", Node=F.Node)
    rclpy.action = _mod("rclpy.action", ActionServer=F.ActionServer, ActionClient=F.ActionClient,
                        GoalResponse=F.GoalResponse, CancelResponse=F.CancelResponse)
    rclpy.callback_groups = _mod("rclpy.callback_groups", ReentrantCallbackGroup=lambda: None)
    rclpy.executors = _mod("rclpy.executors", MultiThreadedExecutor=lambda num_threads=1: None)
    M = F.msg_class
    _mod("geometry_msgs"); _mod("geometry_msgs.msg", Pose=M("Pose"), PoseStamped=M("PoseStamped"), Point=M("Point"),
                                TransformStamped=M("TransformStamped"))
    _mod("sensor_msgs"); _mod("sensor_msgs.msg", JointState=M("JointState", _lists=("name", "position", "velocity", "effort")),
                                Image=M("Image"), CameraInfo=M("CameraInfo", _lists=("d", "k", "r", "p")))
    _mod("std_msgs"); _mod("std_msgs.msg", String=M("String"), Float64=M("Float64"), Bool=M("Bool"))
    _mod("std_srvs"); _mod("std_srvs.srv", Trigger=M("Trigger", Request=M("TriggerReq")))
    _mod("trajectory_msgs"); _mod("trajectory_msgs.msg", JointTrajectory=M("JointTrajectory"),
                                  JointTrajectoryPoint=M("JointTrajectoryPoint"))
    _mod("builtin_interfaces"); _mod("builtin_interfaces.msg", Duration=M("Duration"))
    _mod("visualization_msgs"); _mod("visualization_msgs.msg", Marker=M("Marker", CUBE=1, SPHERE=2, LINE_STRIP=4, ADD=0),
                                     MarkerArray=M("MarkerArray"))
    _mod("control_msgs"); _mod("control_msgs.action", FollowJointTrajectory=_action(
        "FollowJointTrajectory", SUCCESSFUL=0, INVALID_GOAL=-1, INVALID_JOINTS=-2, PATH_TOLERANCE_VIOLATED=-4))
    _mod("arm6_interfaces"); _mod("arm6_interfaces.action", PickPlace=_action("PickPlace"),
                                  MoveToPose=_action("MoveToPose"))
    _mod("tf2_ros", StaticTransformBroadcaster=lambda node: types.SimpleNamespace(sendTransform=lambda t: None))
    _mod("ament_index_python"); _mod("ament_index_python.packages",
                                     get_package_share_directory=lambda p: (_ for _ in ()).throw(LookupError(p)))
    # Make sure the optional interactive_markers import fails cleanly
    sys.modules["interactive_markers"] = None
    return F.BUS
