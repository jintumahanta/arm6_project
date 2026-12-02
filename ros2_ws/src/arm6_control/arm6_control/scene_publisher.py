"""Shelf scene: RViz markers, 'magic grasp' attach/detach, and the simulated camera.

pub  /arm6/scene_markers          visualization_msgs/MarkerArray  (10 Hz)
pub  /arm6/camera/image_raw       sensor_msgs/Image               (camera_rate Hz)
pub  /arm6/camera/camera_info     sensor_msgs/CameraInfo
pub  /arm6/box_ground_truth       geometry_msgs/PoseStamped        (target box, for evaluation)
sub  /joint_states, /arm6/attach  (std_msgs/String: box name to attach, "" to detach)
srv  /arm6/reset_scene, /arm6/randomize_box   (std_srvs/Trigger)

Magic grasp: when attached, the box is rigidly carried with the TCP. Gripping physics
(friction, slip) is NOT simulated; this is stated plainly in the README.
"""
from __future__ import annotations

import copy

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, TransformStamped
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import StaticTransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

from .core.kinematics import Arm6, R_to_quat
from .core.pick_place import GraspConfig
from .core.scene import Scene
from .core.vision import render
from .ros_utils import bgr_to_msg


class ScenePublisher(Node):
    def __init__(self):
        super().__init__("scene_publisher")
        self.declare_parameter("camera_rate", 5.0)
        self.declare_parameter("seed", 0)
        self.arm = Arm6()
        self.scene = Scene()
        self.initial = {b.name: b.centre.copy() for b in self.scene.boxes}
        self.rng = np.random.default_rng(int(self.get_parameter("seed").value))
        self.q = None
        self.attached = ""
        self.grasp = GraspConfig()

        self.mk_pub = self.create_publisher(MarkerArray, "/arm6/scene_markers", 1)
        self.img_pub = self.create_publisher(Image, "/arm6/camera/image_raw", 1)
        self.info_pub = self.create_publisher(CameraInfo, "/arm6/camera/camera_info", 1)
        self.gt_pub = self.create_publisher(PoseStamped, "/arm6/box_ground_truth", 1)
        self.create_subscription(JointState, "/joint_states", self._js, 10)
        self.create_subscription(String, "/arm6/attach", self._attach, 10)
        self.create_service(Trigger, "/arm6/reset_scene", self._reset)
        self.create_service(Trigger, "/arm6/randomize_box", self._randomize)
        self.create_timer(0.1, self._markers)
        self.create_timer(1.0 / float(self.get_parameter("camera_rate").value), self._camera)
        self._static_tf()
        self.get_logger().info("scene_publisher ready")

    # ------------------------------------------------------------- state
    def _js(self, msg: JointState):
        idx = {n: i for i, n in enumerate(msg.name)}
        try:
            self.q = np.array([msg.position[idx[n]] for n in self.arm.p.joint_names])
        except KeyError:
            return
        if self.attached:
            T = self.arm.fk(self.q)
            rel = np.array([self.grasp.back_off, 0.0, -self.grasp.dz])  # box centre in TCP frame
            self.scene.box(self.attached).centre = T[:3, :3] @ rel + T[:3, 3]

    def _attach(self, msg: String):
        name = msg.data.strip()
        if name and name not in [b.name for b in self.scene.boxes]:
            self.get_logger().warn(f"attach: unknown box '{name}'")
            return
        if not name and self.attached:   # detach: drop onto the surface below (gravity snap)
            b = self.scene.box(self.attached)
            b.centre[2] = self._support_height(b.centre) + b.size / 2
        self.attached = name
        self.get_logger().info(f"attach -> '{name or 'none'}'")

    def _support_height(self, c):
        s = self.scene
        best = 0.0
        tray_lo = s.tray_centre - s.tray_size / 2 * np.array([1, 1, 0])
        tray_hi = tray_lo + s.tray_size
        if tray_lo[0] <= c[0] <= tray_hi[0] and tray_lo[1] <= c[1] <= tray_hi[1]:
            best = max(best, tray_hi[2])
        if s.shelf_front_x <= c[0] <= s.shelf_front_x + s.shelf_depth and abs(c[1]) <= s.shelf_half_width:
            best = max(best, max((z for z in s.level_tops if z <= c[2]), default=0.0))
        return best

    def _reset(self, _req, res):
        for b in self.scene.boxes:
            b.centre = self.initial[b.name].copy()
        self.attached = ""
        res.success, res.message = True, "scene reset"
        return res

    def _randomize(self, _req, res):
        b = self.scene.box("target_box")
        other = self.scene.box("distractor")
        for _ in range(100):
            c = np.array([self.rng.uniform(0.44, 0.50), self.rng.uniform(-0.22, 0.22), b.centre[2]])  # inside reach envelope
            if np.linalg.norm(c[:2] - other.centre[:2]) > 0.10:
                b.centre = c
                break
        self.attached = ""
        res.success, res.message = True, f"target_box at {np.round(b.centre, 3).tolist()}"
        return res

    # ------------------------------------------------------------- outputs
    def _static_tf(self):
        cam = self.scene.camera
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = "base_link"
        t.child_frame_id = "camera_optical_frame"
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = \
            (float(v) for v in cam.position)
        q = R_to_quat(cam.R_world_cam)
        t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w = \
            (float(v) for v in q)
        self.tf_static = StaticTransformBroadcaster(self)
        self.tf_static.sendTransform(t)

    def _cube(self, mid, ns, centre, size, rgba):
        m = Marker()
        m.header.frame_id = "base_link"
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns, m.id, m.type, m.action = ns, mid, Marker.CUBE, Marker.ADD
        m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(v) for v in centre)
        m.pose.orientation.w = 1.0
        m.scale.x, m.scale.y, m.scale.z = (float(v) for v in size)
        m.color.r, m.color.g, m.color.b, m.color.a = rgba
        return m

    def _markers(self):
        arr = MarkerArray()
        for i, ob in enumerate(self.scene.obstacles()):
            rgba = (0.3, 0.3, 0.3, 1.0) if ob.name == "tray" else (0.55, 0.38, 0.22, 1.0)
            arr.markers.append(self._cube(i, "shelf", ob.centre, ob.size, rgba))
        for i, b in enumerate(self.scene.boxes):
            arr.markers.append(self._cube(i, "boxes", b.centre, [b.size] * 3, (*b.rgb, 1.0)))
        cam = Marker()
        cam.header.frame_id = "camera_optical_frame"
        cam.ns, cam.id, cam.type = "camera", 0, Marker.CUBE
        cam.scale.x, cam.scale.y, cam.scale.z = 0.06, 0.03, 0.03
        cam.pose.orientation.w = 1.0
        cam.color.r = cam.color.g = cam.color.b = 0.1
        cam.color.a = 1.0
        arr.markers.append(cam)
        self.mk_pub.publish(arr)
        gt = PoseStamped()
        gt.header.frame_id = "base_link"
        gt.header.stamp = self.get_clock().now().to_msg()
        c = self.scene.box("target_box").centre
        gt.pose.position.x, gt.pose.position.y, gt.pose.position.z = (float(v) for v in c)
        gt.pose.orientation.w = 1.0
        self.gt_pub.publish(gt)

    def _camera(self):
        sc = copy.deepcopy(self.scene)
        img = render(sc, self.rng)
        stamp = self.get_clock().now().to_msg()
        self.img_pub.publish(bgr_to_msg(img, stamp, "camera_optical_frame"))
        info = CameraInfo()
        info.header.stamp, info.header.frame_id = stamp, "camera_optical_frame"
        info.width, info.height = sc.camera.width, sc.camera.height
        info.distortion_model = "plumb_bob"
        info.d = [0.0] * 5
        info.k = [float(v) for v in sc.camera.K.flatten()]
        info.r = [1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0]
        P = np.hstack([sc.camera.K, np.zeros((3, 1))])
        info.p = [float(v) for v in P.flatten()]
        self.info_pub.publish(info)


def main(args=None):
    rclpy.init(args=args)
    node = ScenePublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
