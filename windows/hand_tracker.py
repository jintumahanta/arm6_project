"""Webcam hand tracking with MediaPipe (Tasks API, works with mediapipe >= 0.10.14).

The hand model (~7.5 MB) is downloaded automatically on first run to windows/models/.
"""
from __future__ import annotations

import os
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ros2_ws" / "src" / "arm6_control"))
from arm6_control.core.gesture import hand_features  # noqa: E402

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
MODEL_PATH = HERE / "models" / "hand_landmarker.task"
CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
               (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def ensure_model(path: Path = MODEL_PATH) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading MediaPipe hand model to {path} ...")
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


class HandTracker:
    def __init__(self, camera: int = 0, width: int = 640, height: int = 480):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self.mp = mp
        opts = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(ensure_model())),
            running_mode=vision.RunningMode.VIDEO, num_hands=1,
            min_hand_detection_confidence=0.6, min_hand_presence_confidence=0.6, min_tracking_confidence=0.5)
        self.detector = vision.HandLandmarker.create_from_options(opts)
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY   # DirectShow opens fast on Windows
        self.cap = cv2.VideoCapture(camera, backend)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open camera {camera} (try --camera 1)")
        self.t0 = time.monotonic()
        self._last_ts = -1

    def read(self):
        """Returns (bgr_frame, landmarks (21,3) or None, features dict or None)."""
        ok, frame = self.cap.read()
        if not ok:
            return None, None, None
        frame = cv2.flip(frame, 1)                                   # selfie view
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        ts = int((time.monotonic() - self.t0) * 1000)
        ts = max(ts, self._last_ts + 1)                              # must be strictly increasing
        self._last_ts = ts
        res = self.detector.detect_for_video(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), ts)
        if not res.hand_landmarks:
            return frame, None, None
        lm = np.array([[p.x, p.y, p.z] for p in res.hand_landmarks[0]])
        # The frame is mirrored (selfie view), so x grows when your hand moves to YOUR right.
        # With GestureConfig.mirror=True that moves the TCP to the ROBOT's right (-y): drive the
        # arm as if you were standing behind it, facing the shelf.
        return frame, lm, hand_features(lm)

    @staticmethod
    def draw(frame, lm, text_lines=()):
        h, w = frame.shape[:2]
        if lm is not None:
            pts = (lm[:, :2] * [w, h]).astype(int)
            for a, b in CONNECTIONS:
                cv2.line(frame, tuple(pts[a]), tuple(pts[b]), (80, 220, 80), 2)
            for p in pts:
                cv2.circle(frame, tuple(p), 3, (20, 20, 220), -1)
        for i, t in enumerate(text_lines):
            cv2.putText(frame, t, (10, 25 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
            cv2.putText(frame, t, (10, 25 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        return frame

    def close(self):
        self.cap.release()
        self.detector.close()
