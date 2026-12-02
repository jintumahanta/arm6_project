"""arm6 standalone demo - no ROS needed (runs on plain Windows/Linux/macOS Python).

    python windows\\standalone_demo.py                      # webcam gestures drive the arm
    python windows\\standalone_demo.py --input mouse        # no webcam: mouse/keyboard pad
    python windows\\standalone_demo.py --task pick          # autonomous camera-guided pick & place
    python windows\\standalone_demo.py --input synthetic --record gesture.mp4 --seconds 20

Same core code as the ROS 2 package: closed-form IK, collision checks, One-Euro filter,
gesture mapping, quintic/Cartesian planning and the simulated camera + OpenCV detector.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ros2_ws" / "src" / "arm6_control"))

from arm6_control.core.gesture import GestureMapper, hand_features  # noqa: E402
from arm6_control.core.kinematics import Arm6  # noqa: E402
from arm6_control.core.pick_place import GraspConfig, PickPlacePlanner  # noqa: E402
from arm6_control.core.scene import Scene  # noqa: E402
from arm6_control.core.teleop import TeleopIK  # noqa: E402


# ============================================================================ 3-D view
class ArmView:
    LINK_COLOR = "#1a2fb8"

    def __init__(self, arm: Arm6, scene: Scene, headless: bool = False, title: str = "arm6"):
        import matplotlib
        if headless:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
        self.plt, self.P3 = plt, Poly3DCollection
        self.arm, self.scene = arm, scene
        self.fig = plt.figure(figsize=(8, 6.4), dpi=100)
        self.ax = self.fig.add_subplot(111, projection="3d")
        self.ax.set_title(title)
        self.ax.set_xlim(-0.15, 0.65); self.ax.set_ylim(-0.4, 0.4); self.ax.set_zlim(0, 0.6)
        self.ax.set_box_aspect((0.8, 0.8, 0.6))
        self.ax.set_xlabel("x [m]"); self.ax.set_ylabel("y [m]"); self.ax.set_zlabel("z [m]")
        self.ax.view_init(elev=24, azim=-62)
        for ob in scene.obstacles():
            col = "#555555" if ob.name == "tray" else "#8c6239"
            self.ax.add_collection3d(self._cuboid(ob.lo, ob.hi, col, 0.18))
        self.box_art = {}
        self.dyn = []
        self.text = self.fig.text(0.02, 0.02, "", family="monospace", fontsize=9)
        if not headless:
            plt.ion()
            plt.show(block=False)

    def _cuboid(self, lo, hi, color, alpha):
        x0, y0, z0 = lo
        x1, y1, z1 = hi
        V = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                      [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]])
        F = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [1, 2, 6, 5], [0, 3, 7, 4]]
        return self.P3([V[f] for f in F], facecolor=color, edgecolor="k", linewidths=0.3, alpha=alpha)

    def update(self, q, grip, boxes, target=None, status=""):
        for a in self.dyn:
            a.remove()
        self.dyn = []
        F = self.arm.fk_all(q)
        p = self.arm.p
        R3 = F[2][:3, :3]
        elbow_back = F[2][:3, 3] + R3 @ np.array([-0.07, 0, p.a3])
        pts = np.array([[0, 0, 0], [0, 0, p.j1_height], F[1][:3, 3], F[2][:3, 3], elbow_back,
                        F[2][:3, 3] + R3 @ np.array([0, 0, p.a3]), F[3][:3, 3], F[4][:3, 3], F[5][:3, 3]])
        widths = [14, 10, 9, 9, 12, 9, 6, 6]
        for i in range(len(pts) - 1):
            seg = pts[i:i + 2]
            self.dyn += self.ax.plot(seg[:, 0], seg[:, 1], seg[:, 2], color=self.LINK_COLOR, lw=widths[i],
                                     solid_capstyle="round")
        self.dyn.append(self.ax.scatter(*pts[2:8].T, color="#c8c8cc", s=30, depthshade=False))
        T6 = F[5]
        palm = T6[:3, 3] + T6[:3, :3] @ np.array([0.05, 0, 0])
        for s in (1, -1):
            a = palm + T6[:3, :3] @ np.array([0, s * (grip + 0.005), 0])
            b = a + T6[:3, :3] @ np.array([p.finger_length, 0, 0])
            self.dyn += self.ax.plot(*np.array([palm, a, b]).T, color="#111111", lw=4)
        for b in boxes:
            h = b.size / 2
            c = self._cuboid(b.centre - h, b.centre + h, b.rgb, 0.95)
            self.ax.add_collection3d(c)
            self.dyn.append(c)
        if target is not None:
            self.dyn.append(self.ax.scatter(*target, color="#22cc44", s=60, depthshade=False))
        self.text.set_text(status)
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def frame_rgb(self):
        self.fig.canvas.draw()
        return np.asarray(self.fig.canvas.buffer_rgba())[:, :, :3].copy()


class Recorder:
    def __init__(self, path: str | None, fps: int = 20):
        self.path, self.fps, self.w = path, fps, None

    def add(self, rgb):
        if not self.path:
            return
        import cv2
        if self.w is None:
            h, w = rgb.shape[:2]
            ext = Path(self.path).suffix.lower()
            if ext == ".gif":
                self.frames = []
                self.w = "gif"
            else:
                self.w = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
        if self.w == "gif":
            self.frames.append(rgb[::2, ::2])
        else:
            self.w.write(rgb[:, :, ::-1])

    def close(self):
        if self.w == "gif":
            from PIL import Image
            ims = [Image.fromarray(f) for f in self.frames]
            ims[0].save(self.path, save_all=True, append_images=ims[1:], duration=int(1000 / self.fps), loop=0,
                        optimize=True)
        elif self.w is not None:
            self.w.release()
        if self.path:
            print(f"saved {self.path}")


# ============================================================================ inputs
class SyntheticHand:
    """Scripted hand motion: reach the red box, pinch, lift, retreat, rise to the upper shelf,
    place it there, release and go home (used for recordings and automated tests)."""

    def __init__(self):
        self.t0 = None

    def features(self, t):
        keys = np.array([  # t,   img x,  img y,  palm,   pinch   (-> TCP target via GestureMapper)
            [0.0, 0.500, 0.450, 0.100, 1.0],    # start
            [3.0, 0.409, 0.749, 0.164, 1.0],    # pre-grasp in front of the red box
            [5.0, 0.409, 0.749, 0.2114, 1.0],   # slide forward around the box
            [6.5, 0.409, 0.749, 0.2114, 1.0],
            [7.0, 0.409, 0.749, 0.2114, 0.1],   # pinch -> close gripper
            [8.5, 0.409, 0.700, 0.2114, 0.1],   # lift 2 cm
            [10.5, 0.409, 0.700, 0.140, 0.1],   # pull out of the shelf
            [12.5, 0.409, 0.1675, 0.140, 0.1],  # rise above the upper board
            [14.5, 0.728, 0.1675, 0.140, 0.1],  # move to y = -0.15
            [16.5, 0.728, 0.1675, 0.2114, 0.1], # reach in over the upper shelf
            [17.5, 0.728, 0.215, 0.2114, 0.1],  # lower
            [18.0, 0.728, 0.215, 0.2114, 1.0],  # release
            [19.5, 0.728, 0.215, 0.140, 1.0],   # retreat
            [22.0, 0.500, 0.450, 0.100, 1.0],   # home
            [24.0, 0.500, 0.450, 0.100, 1.0]])
        t = t % keys[-1, 0]
        v = np.array([np.interp(t, keys[:, 0], keys[:, i]) for i in range(1, 5)])
        return {"valid": True, "x": v[0], "y": v[1], "palm": v[2], "pinch": v[3], "roll": 0.0, "fist": False}


class MousePad:
    """No-webcam fallback: an OpenCV pad. Mouse = left/right + up/down, W/S = reach in/out,
    A/D = roll, SPACE = toggle gripper, F = clutch (hold)."""

    def __init__(self):
        import cv2
        self.cv2 = cv2
        self.x, self.y, self.palm, self.roll, self.pinch, self.fist = 0.5, 0.5, 0.15, 0.0, 1.0, False
        cv2.namedWindow("arm6 pad")
        cv2.setMouseCallback("arm6 pad", self._mouse)

    def _mouse(self, ev, x, y, flags, _):
        self.x, self.y = x / 480, y / 360

    def features(self, t):
        cv2 = self.cv2
        img = np.full((360, 480, 3), 245, np.uint8)
        cv2.circle(img, (int(self.x * 480), int(self.y * 360)), 10, (40, 160, 40), -1)
        for i, s in enumerate(["mouse: left/right/up/down", "W/S: reach in/out", "A/D: roll",
                               "SPACE: gripper   F: clutch", f"reach={self.palm:.2f} grip={'OPEN' if self.pinch > 0.5 else 'CLOSED'}"]):
            cv2.putText(img, s, (10, 25 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1)
        cv2.imshow("arm6 pad", img)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("w"): self.palm = min(self.palm + 0.01, 0.25)
        if k == ord("s"): self.palm = max(self.palm - 0.01, 0.08)
        if k == ord("a"): self.roll -= 0.1
        if k == ord("d"): self.roll += 0.1
        if k == ord(" "): self.pinch = 0.1 if self.pinch > 0.5 else 1.0
        if k == ord("f"): self.fist = not self.fist
        if k == ord("q"): raise KeyboardInterrupt
        return {"valid": True, "x": 1 - self.x, "y": self.y, "palm": self.palm, "pinch": self.pinch,
                "roll": self.roll, "fist": self.fist}


class WebcamHand:
    def __init__(self, camera):
        import cv2
        from hand_tracker import HandTracker
        self.cv2, self.HT = cv2, HandTracker
        self.tr = HandTracker(camera)
        self.state = {}

    def features(self, t):
        frame, lm, f = self.tr.read()
        if frame is not None:
            st = self.state
            lines = [f"mode: {st.get('mode', '-')}  grip: {'OPEN' if st.get('grip_open', True) else 'CLOSED'}",
                     "open hand = move | pinch = grip | fist = clutch | q = quit"]
            self.cv2.imshow("arm6 webcam", self.HT.draw(frame, lm, lines))
            if self.cv2.waitKey(1) & 0xFF == ord("q"):
                raise KeyboardInterrupt
        return f


# ============================================================================ modes
def run_teleop(args):
    arm, scene = Arm6(), Scene()
    tele = TeleopIK(arm, scene.obstacles(include_boxes=False))
    mapper = GestureMapper()
    view = ArmView(arm, scene, headless=args.headless, title="arm6 - gesture teleoperation")
    rec = Recorder(args.record, fps=20)
    src = {"synthetic": SyntheticHand, "mouse": MousePad}.get(args.input)
    src = src() if src else WebcamHand(args.camera)
    q = arm.ik(arm.tool_pose([0.30, 0.0, 0.25]), np.zeros(6))
    grip, attached = arm.p.finger_travel, None
    g = GraspConfig()
    dt, t, t_wall = 0.05, 0.0, time.monotonic()
    try:
        while args.seconds <= 0 or t < args.seconds:
            f = src.features(t)
            st = mapper.update(f, t)
            if isinstance(src, WebcamHand):
                src.state = st
            if st["active"]:
                q, ts = tele.step(q, st["target"], st["roll"], dt)
            else:
                ts = {"reason": st["mode"]}
            goal = arm.p.finger_travel if st["grip_open"] else scene.box_size / 2 - 0.002
            grip += np.clip(goal - grip, -arm.p.finger_vmax * dt, arm.p.finger_vmax * dt)
            T = arm.fk(q)
            rel = np.array([g.back_off, 0, -g.dz])
            if attached is None and not st["grip_open"] and grip <= scene.box_size / 2:
                for b in scene.boxes:                      # magic grasp if the box is between the fingers
                    if np.linalg.norm(T[:3, :3].T @ (b.centre - T[:3, 3]) - rel) < 0.025:
                        attached = b
            if attached is not None:
                attached.centre = T[:3, :3] @ rel + T[:3, 3]
                if st["grip_open"]:
                    attached.centre[2] = max(_support(scene, attached.centre), 0) + attached.size / 2
                    attached = None
            status = (f"t={t:5.1f}s  mode={st['mode']:8s}  ik={ts.get('reason', ''):22s}\n"
                      f"TCP=({T[0, 3]:.3f}, {T[1, 3]:.3f}, {T[2, 3]:.3f})  grip={'OPEN' if st['grip_open'] else 'CLOSED'}"
                      f"  carrying={'yes' if attached is not None else 'no'}")
            view.update(q, grip, scene.boxes, st["target"], status)
            rec.add(view.frame_rgb()) if args.record else None
            t += dt
            if not args.headless:
                time.sleep(max(0.0, t_wall + t - time.monotonic()))
    except KeyboardInterrupt:
        pass
    finally:
        rec.close()


def _support(scene, c):
    s = scene
    lo = s.tray_centre - s.tray_size / 2 * np.array([1, 1, 0])
    if lo[0] <= c[0] <= lo[0] + s.tray_size[0] and lo[1] <= c[1] <= lo[1] + s.tray_size[1]:
        return s.tray_size[2]
    if s.shelf_front_x <= c[0] <= s.shelf_front_x + s.shelf_depth:
        return max((z for z in s.level_tops if z <= c[2]), default=0.0)
    return 0.0


def run_pick(args):
    import cv2
    from arm6_control.core.vision import detect, render
    arm, scene = Arm6(), Scene()
    rng = np.random.default_rng(args.seed)
    if args.randomize:
        scene.box("target_box").centre[:2] = [rng.uniform(0.44, 0.50), rng.uniform(-0.22, 0.22)]
    planner = PickPlacePlanner(arm, scene)
    img = render(scene, rng)
    det = detect(img, scene, "red")
    if det is None:
        print("no red box detected")
        return
    x, y, w, h = det.bbox
    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
    err = np.linalg.norm(det.centre - scene.box("target_box").centre) * 1000
    cv2.putText(img, f"detected {np.round(det.centre, 3)}  err {err:.1f} mm", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 90, 0), 2)
    if args.headless:
        cv2.imwrite(str(Path(args.record or "pick").with_suffix(".camera.png")), img)
    else:
        cv2.imshow("simulated camera + detection", img)
        cv2.waitKey(1)
    t0 = time.monotonic()
    plan = planner.plan(planner.q_ready, det.centre)
    print(f"detected box at {np.round(det.centre, 3)} (error {err:.1f} mm); planned in {time.monotonic() - t0:.2f}s,"
          f" motion {plan.trajectory.duration:.1f}s")
    tr = plan.trajectory
    view = ArmView(arm, scene, headless=args.headless, title="arm6 - camera-guided pick & place")
    rec = Recorder(args.record, fps=20)
    box = scene.box("target_box")
    rel = np.array([planner.g.back_off, 0, -planner.g.dz])
    t_wall = time.monotonic()
    for k in range(0, len(tr.t), 5):                      # 20 fps playback of the 100 Hz plan
        q, grip, att = tr.q[k], tr.grip[k], bool(tr.attached[k])
        if att:
            T = arm.fk(q)
            box.centre = T[:3, :3] @ rel + T[:3, 3]
        view.update(q, grip, scene.boxes, None, f"t={tr.t[k]:5.2f}s  stage: {tr.stage_at(tr.t[k])}")
        rec.add(view.frame_rgb()) if args.record else None
        if not args.headless:
            time.sleep(max(0.0, t_wall + tr.t[k] - time.monotonic()))
    rec.close()
    if not args.headless:
        view.plt.ioff()
        view.plt.show()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=["teleop", "pick"], default="teleop")
    ap.add_argument("--input", choices=["webcam", "mouse", "synthetic"], default="webcam")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--record", default=None, help="save a video (.mp4) or .gif of the 3-D view")
    ap.add_argument("--seconds", type=float, default=0, help="stop after N seconds (0 = run until q/Ctrl+C)")
    ap.add_argument("--randomize", action="store_true", help="pick task: random box position")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--headless", action="store_true", help="no windows (for recording on a server)")
    a = ap.parse_args()
    (run_pick if a.task == "pick" else run_teleop)(a)


if __name__ == "__main__":
    main()
