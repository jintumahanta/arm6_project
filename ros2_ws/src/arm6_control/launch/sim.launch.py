"""Full lightweight simulation (no Gazebo, ~300 MB RAM):

  robot_state_publisher + fake_arm_driver + scene/camera + box_detector
  + task_server (PickPlace / MoveToPose actions) + teleop_node (+ gesture_bridge) + RViz

  ros2 launch arm6_control sim.launch.py                 # RViz, drag the TCP marker, run pick_demo
  ros2 launch arm6_control sim.launch.py gesture:=true   # + webcam gestures from Windows (UDP 5005)
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    desc = get_package_share_directory("arm6_description")
    with open(os.path.join(desc, "urdf", "arm6.urdf"), "r", encoding="utf-8") as f:
        urdf = f.read()
    rviz = LaunchConfiguration("rviz")
    gesture = LaunchConfiguration("gesture")
    return LaunchDescription([
        DeclareLaunchArgument("rviz", default_value="true"),
        DeclareLaunchArgument("gesture", default_value="false"),
        DeclareLaunchArgument("udp_port", default_value="5005"),
        DeclareLaunchArgument("interactive_marker", default_value="true"),
        DeclareLaunchArgument("box_color", default_value="red"),
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             parameters=[{"robot_description": urdf}]),
        Node(package="arm6_control", executable="fake_arm_driver", output="screen"),
        Node(package="arm6_control", executable="scene_publisher", output="screen"),
        Node(package="arm6_control", executable="box_detector", output="screen",
             parameters=[{"color": LaunchConfiguration("box_color")}]),
        Node(package="arm6_control", executable="task_server", output="screen"),
        Node(package="arm6_control", executable="teleop_node", output="screen",
             parameters=[{"interactive_marker": LaunchConfiguration("interactive_marker")}]),
        Node(package="arm6_control", executable="gesture_bridge", output="screen", condition=IfCondition(gesture),
             parameters=[{"port": LaunchConfiguration("udp_port")}]),
        Node(package="rviz2", executable="rviz2", condition=IfCondition(rviz),
             arguments=["-d", os.path.join(desc, "rviz", "sim.rviz")]),
    ])
