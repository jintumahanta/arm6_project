"""Run autonomous pick-and-place trials and print a results table.

  ros2 run arm6_control pick_demo                    # 1 trial, box where it is
  ros2 run arm6_control pick_demo --trials 10 --randomize
  ros2 run arm6_control pick_demo --no-detection --x 0.47 --y 0.06 --z 0.13
"""
from __future__ import annotations

import argparse
import time

import rclpy
from arm6_interfaces.action import PickPlace
from rclpy.action import ActionClient
from rclpy.node import Node
from std_srvs.srv import Trigger


class PickDemo(Node):
    def __init__(self):
        super().__init__("pick_demo")
        self.client = ActionClient(self, PickPlace, "/arm6/pick_place")
        self.reset = self.create_client(Trigger, "/arm6/reset_scene")
        self.rand = self.create_client(Trigger, "/arm6/randomize_box")
        self._last_stage = ""

    def call(self, cli, timeout=5.0):
        if not cli.wait_for_service(timeout_sec=timeout):
            self.get_logger().warn(f"service {cli.srv_name} not available")
            return None
        f = cli.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(self, f, timeout_sec=timeout)
        return f.result()

    def _fb(self, msg):
        fb = msg.feedback
        if fb.stage != self._last_stage:
            self._last_stage = fb.stage
            print(f"   [{fb.progress * 100:5.1f}%] {fb.stage}")

    def run(self, goal: PickPlace.Goal):
        if not self.client.wait_for_server(timeout_sec=10.0):
            raise RuntimeError("/arm6/pick_place not available - is sim.launch.py running?")
        f = self.client.send_goal_async(goal, feedback_callback=self._fb)
        rclpy.spin_until_future_complete(self, f)
        gh = f.result()
        if not gh.accepted:
            return None
        rf = gh.get_result_async()
        rclpy.spin_until_future_complete(self, rf)
        return rf.result().result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--randomize", action="store_true", help="move the box randomly before each trial")
    ap.add_argument("--no-detection", action="store_true")
    ap.add_argument("--x", type=float, default=0.47)
    ap.add_argument("--y", type=float, default=0.06)
    ap.add_argument("--z", type=float, default=0.13)
    ap.add_argument("--speed", type=float, default=1.0)
    a, ros_args = ap.parse_known_args()
    rclpy.init(args=ros_args)
    node = PickDemo()
    rows = []
    try:
        for i in range(a.trials):
            node.call(node.reset)
            if a.randomize:
                r = node.call(node.rand)
                print(f"trial {i + 1}: {r.message if r else 'randomize failed'}")
            else:
                print(f"trial {i + 1}")
            time.sleep(1.5)                     # let the camera/detector see the new scene
            g = PickPlace.Goal()
            g.use_detection = not a.no_detection
            g.pick_position.x, g.pick_position.y, g.pick_position.z = a.x, a.y, a.z
            g.use_default_place = True
            g.speed_scale = a.speed
            node._last_stage = ""
            res = node.run(g)
            ok = bool(res and res.success)
            rows.append((i + 1, ok, res.planning_time if res else 0, res.execution_time if res else 0,
                         res.message if res else "rejected"))
            print(f"   -> {'SUCCESS' if ok else 'FAIL'}: {rows[-1][4]}")
    finally:
        print("\n trial | ok | plan [s] | exec [s] | message")
        for r in rows:
            print(f" {r[0]:5d} | {'Y' if r[1] else 'N':2s} | {r[2]:8.2f} | {r[3]:8.2f} | {r[4]}")
        if rows:
            print(f"\nsuccess rate: {sum(r[1] for r in rows)}/{len(rows)}")
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
