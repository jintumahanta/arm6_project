"""Stream webcam hand gestures to the ROS 2 gesture_bridge over UDP (run this on Windows).

    python windows\\gesture_sender.py --host <IP of the Linux/WSL machine>     (default 127.0.0.1)

In WSL2 get the IP with:  hostname -I   (first address).
With WSL "mirrored" networking (Windows 11), 127.0.0.1 works.
Keys:  q = quit
"""
from __future__ import annotations

import argparse
import json
import socket
import time

import cv2

from hand_tracker import HandTracker  # also puts ros2_ws/src/arm6_control on sys.path
from arm6_control.core.gesture import GestureMapper  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5005)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--no-window", action="store_true")
    a = ap.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    tracker = HandTracker(a.camera)
    preview = GestureMapper()                 # local copy, only for the on-screen state text
    n, t_fps, fps = 0, time.monotonic(), 0.0
    print(f"streaming to udp://{a.host}:{a.port}  (q to quit)")
    try:
        while True:
            frame, lm, f = tracker.read()
            if frame is None:
                break
            now = time.monotonic()
            pkt = {"t": now, "valid": f is not None}
            if f:
                pkt.update(f)
            sock.sendto(json.dumps(pkt).encode("utf-8"), (a.host, a.port))
            st = preview.update(f, now)
            n += 1
            if now - t_fps > 1.0:
                fps, n, t_fps = n / (now - t_fps), 0, now
            if not a.no_window:
                tx, ty, tz = st["target"]
                lines = [f"{fps:4.1f} FPS  ->  {a.host}:{a.port}",
                         f"mode: {st['mode']}   gripper: {'OPEN' if st['grip_open'] else 'CLOSED'}",
                         f"target x={tx:.2f} y={ty:.2f} z={tz:.2f}  roll={st['roll']:+.2f}",
                         "open hand = move | pinch = grip | fist = clutch"]
                cv2.imshow("arm6 gesture sender", HandTracker.draw(frame, lm, lines))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
