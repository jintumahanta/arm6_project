"""Level 3 (stretch): arm6 in Gazebo with ros2_control, driven by the SAME task_server.

ROS 2 Humble + Gazebo Fortress:
  sudo apt install ros-humble-ros-gz ros-humble-ign-ros2-control ros-humble-ros2-controllers
  ros2 launch arm6_control gazebo.launch.py
(For Jazzy + Harmonic regenerate the URDF with: python3 tools/generate_urdf.py --gz-flavour jazzy)

Notes: the grasp is still a "magic grasp" (gripping physics is not simulated);
the box is only drawn in RViz. Gazebo with one arm needs roughly 1.5 GB RAM.
"""
import os
import tempfile

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, RegisterEventHandler, TimerAction
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def generate_launch_description():
    desc = get_package_share_directory("arm6_description")
    ctrl = get_package_share_directory("arm6_control")
    with open(os.path.join(desc, "urdf", "arm6_gazebo.urdf"), "r", encoding="utf-8") as f:
        urdf = f.read().replace("__CONTROLLERS_YAML__", os.path.join(ctrl, "config", "gz_controllers.yaml"))
    urdf_file = os.path.join(tempfile.gettempdir(), "arm6_gazebo_resolved.urdf")
    with open(urdf_file, "w", encoding="utf-8") as f:
        f.write(urdf)

    gz = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(get_package_share_directory("ros_gz_sim"),
                                                   "launch", "gz_sim.launch.py")),
        launch_arguments={"gz_args": "-r empty.sdf"}.items())
    spawn = Node(package="ros_gz_sim", executable="create", output="screen",
                 arguments=["-name", "arm6", "-file", urdf_file, "-z", "0.0"])
    clock = Node(package="ros_gz_bridge", executable="parameter_bridge",
                 arguments=["/clock@rosgraph_msgs/msg/Clock[ignition.msgs.Clock"])
    rsp = Node(package="robot_state_publisher", executable="robot_state_publisher",
               parameters=[{"robot_description": urdf, "use_sim_time": True}])

    def spawner(name):
        return Node(package="controller_manager", executable="spawner", arguments=[name], output="screen")

    jsb = spawner("joint_state_broadcaster")
    return LaunchDescription([
        gz, clock, rsp, spawn,
        RegisterEventHandler(OnProcessExit(target_action=spawn, on_exit=[jsb])),
        RegisterEventHandler(OnProcessExit(target_action=jsb,
                                           on_exit=[spawner("arm_controller"), spawner("gripper_controller")])),
        Node(package="arm6_control", executable="scene_publisher", parameters=[{"use_sim_time": True}]),
        Node(package="arm6_control", executable="box_detector", parameters=[{"use_sim_time": True}]),
        TimerAction(period=8.0, actions=[
            Node(package="arm6_control", executable="task_server", output="screen",
                 parameters=[{"use_sim_time": True}])]),
        Node(package="rviz2", executable="rviz2", arguments=["-d", os.path.join(desc, "rviz", "sim.rviz")],
             parameters=[{"use_sim_time": True}]),
    ])
