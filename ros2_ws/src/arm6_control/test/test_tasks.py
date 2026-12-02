"""Planner, vision, gesture and full ROS-node integration tests."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from arm6_control.core.collision import CollisionChecker
from arm6_control.core.filters import OneEuroFilter
from arm6_control.core.gesture import GestureMapper
from arm6_control.core.pick_place import PickPlacePlanner
from arm6_control.core.scene import Scene
from arm6_control.core.trajectory import PlanningError
from arm6_control.core.vision import detect, render


@pytest.fixture(scope="module")
def plan(arm):
    pl = PickPlacePlanner(arm)
    return pl, pl.plan(pl.q_ready, pl.scene.box("target_box").centre)


def test_pick_plan_valid(arm, plan):
    pl, res = plan
    tr = res.trajectory
    assert res.report["pos_ok"] and res.report["vel_ok"] and res.report["acc_util"] <= 1.02
    assert res.report["grasp_error_mm"] < 1e-6 and res.report["place_error_mm"] < 1e-6
    names = [s[0] for s in res.segments]
    assert names == ["move_to_pregrasp", "approach", "grasp", "lift", "retreat", "transit", "lower", "release",
                     "depart", "return_home"]
    assert np.max(np.abs(np.diff(tr.q, axis=0))) < 0.05          # continuous, no jumps


def test_pick_plan_collision_free_dense(arm, plan):
    pl, res = plan
    cc = CollisionChecker(arm)
    obs_all = pl.scene.obstacles(include_boxes=True, ignore="target_box")
    for name, tr, _att, _kind in res.segments:
        # while the box rests on a surface it legitimately touches that surface
        obs = [o for o in obs_all if not (name in ("lower",) and o.name == "tray")]
        for q in tr.q:
            assert not cc.self_collision(q) and not cc.ground_collision(q), name
            if name not in ("grasp", "lift", "release"):
                assert not cc.scene_collision(q, obs), (name, cc.scene_collision(q, obs))


def test_unreachable_box_is_rejected_with_hint(arm):
    pl = PickPlacePlanner(arm)
    with pytest.raises(PlanningError, match="reach envelope.*closer"):
        pl.plan(pl.q_ready, [0.62, 0.20, 0.13])


def test_vision_accuracy_and_occlusion():
    rng = np.random.default_rng(0)
    errs = []
    for _ in range(25):
        sc = Scene()
        b, o = sc.box("target_box"), sc.box("distractor")
        b.centre[:2] = [rng.uniform(0.43, 0.6), rng.uniform(-0.28, 0.28)]
        o.centre[:2] = b.centre[:2] + [-0.09, rng.uniform(-0.03, 0.03)]   # distractor in FRONT (occluder)
        d = detect(render(sc, rng), sc, "red")
        assert d is not None
        errs.append(np.linalg.norm(d.centre - b.centre))
    assert max(errs) < 0.012, max(errs)
    assert detect(render(Scene(), rng), Scene(), "green") is None    # nothing green -> no false positive


def test_one_euro_reduces_jitter():
    rng = np.random.default_rng(1)
    t = np.arange(0, 3, 1 / 30)
    x = rng.normal(0, 0.004, len(t))
    f = OneEuroFilter(0.8, 4.0)
    y = np.array([f(np.array([v]), ti)[0] for v, ti in zip(x, t)])
    assert y[30:].std() < 0.5 * x[30:].std()


def _feat(x, y, palm=0.15, pinch=1.0, fist=False, roll=0.0):
    return {"valid": True, "x": x, "y": y, "palm": palm, "pinch": pinch, "roll": roll, "fist": fist}


def test_gesture_clutch_and_pinch_hysteresis():
    m = GestureMapper()
    for k in range(30):
        st = m.update(_feat(0.5, 0.5), k / 30)
    p0 = st["target"].copy()
    m.update(_feat(0.5, 0.5, fist=True), 1.05)                 # clutch
    for k in range(30):                                         # re-engage far away: must NOT jump
        st = m.update(_feat(0.2, 0.2), 1.1 + k / 30)
    assert np.linalg.norm(st["target"] - p0) < 1e-6
    assert m.update(_feat(0.2, 0.2, pinch=0.30), 2.2)["grip_open"] is False
    assert m.update(_feat(0.2, 0.2, pinch=0.45), 2.25)["grip_open"] is False   # inside hysteresis band
    assert m.update(_feat(0.2, 0.2, pinch=0.60), 2.3)["grip_open"] is True


def test_gesture_target_speed_is_bounded():
    m = GestureMapper()
    m.update(_feat(0.2, 0.2), 0.0)
    prev = m.update(_feat(0.2, 0.2), 1 / 30)["target"].copy()
    st = m.update(_feat(0.9, 0.9, palm=0.25), 2 / 30)          # hand teleports across the image
    assert np.linalg.norm(st["target"] - prev) <= m.cfg.max_speed / 30 + 1e-9


def test_ros_nodes_end_to_end():
    """Runs the real node code (driver, scene, camera, detector, task server, teleop) on a fake rclpy."""
    script = Path(__file__).resolve().parent / "run_fake_ros_integration.py"
    out = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=180)
    assert out.returncode == 0, out.stderr[-2000:]
    r = json.loads(out.stdout.strip().splitlines()[-1])
    assert r["detections"] > 0 and r["detection_error_mm"] < 10
    assert r["pick_success"], r["pick_message"]
    assert r["stages"][-1] == "done" and "grasp" in r["stages"] and "release" in r["stages"]
    assert r["box_on_tray_error_mm"] < 10 and r["attached_after"] == ""
    assert r["move_success"] and r["move_tcp_error_mm"] < 1
    assert r["teleop_tcp_error_mm"] < 2
    assert r["teleop_unreachable_in_limits"] and r["teleop_unreachable_collision_free"]
