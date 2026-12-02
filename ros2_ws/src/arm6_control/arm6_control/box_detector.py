"""OpenCV colour-box detector on the (simulated) camera stream.

sub  /arm6/camera/image_raw
pub  /arm6/detected_box        geometry_msgs/PoseStamped  (box centre, base_link)
pub  /arm6/camera/debug_image  sensor_msgs/Image          (mask outline, bbox, 3-D estimate)
Logs the detection error against /arm6/box_ground_truth when that topic exists.
"""
from __future__ import annotations

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import Image

from .core.scene import Scene
from .core.vision import detect
from .ros_utils import bgr_to_msg, msg_to_bgr


class BoxDetector(Node):
    def __init__(self):
        super().__init__("box_detector")
        self.declare_parameter("color", "red")
        self.scene = Scene()       # camera intrinsics/extrinsics and shelf planes
        self.gt = None
        self.pub = self.create_publisher(PoseStamped, "/arm6/detected_box", 1)
        self.dbg = self.create_publisher(Image, "/arm6/camera/debug_image", 1)
        self.create_subscription(Image, "/arm6/camera/image_raw", self._img, 1)
        self.create_subscription(PoseStamped, "/arm6/box_ground_truth", self._gt, 1)
        self.errors = []
        self.get_logger().info("box_detector ready")

    def _gt(self, m: PoseStamped):
        self.gt = np.array([m.pose.position.x, m.pose.position.y, m.pose.position.z])

    def _img(self, msg: Image):
        img = msg_to_bgr(msg)
        color = str(self.get_parameter("color").value)
        d = detect(img, self.scene, color)
        vis = img.copy()
        if d is None:
            cv2.putText(vis, f"no {color} box", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        else:
            x, y, w, h = d.bbox
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.circle(vis, (int(d.pixel[0]), int(d.pixel[1])), 4, (0, 255, 0), -1)
            txt = f"{color}: x={d.centre[0]:.3f} y={d.centre[1]:.3f} z={d.centre[2]:.3f}"
            if self.gt is not None:
                err = float(np.linalg.norm(d.centre - self.gt) * 1000)
                self.errors = (self.errors + [err])[-100:]
                txt += f"  err={err:.1f}mm"
            cv2.putText(vis, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 90, 0), 2)
            ps = PoseStamped()
            ps.header.stamp = msg.header.stamp
            ps.header.frame_id = "base_link"
            ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = (float(v) for v in d.centre)
            ps.pose.orientation.w = 1.0
            self.pub.publish(ps)
        self.dbg.publish(bgr_to_msg(vis, msg.header.stamp, msg.header.frame_id))


def main(args=None):
    rclpy.init(args=args)
    node = BoxDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
