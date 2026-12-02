from glob import glob

from setuptools import find_packages, setup

package_name = "arm6_control"

setup(
    name=package_name,
    version="1.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Rahul Kumar",
    maintainer_email="rahul@example.com",
    description="Kinematics, planning, teleoperation and pick-and-place for the arm6 6-DOF arm.",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "fake_arm_driver = arm6_control.fake_arm_driver:main",
            "task_server = arm6_control.task_server:main",
            "teleop_node = arm6_control.teleop_node:main",
            "gesture_bridge = arm6_control.gesture_bridge:main",
            "scene_publisher = arm6_control.scene_publisher:main",
            "box_detector = arm6_control.box_detector:main",
            "pick_demo = arm6_control.pick_demo:main",
        ],
    },
)
