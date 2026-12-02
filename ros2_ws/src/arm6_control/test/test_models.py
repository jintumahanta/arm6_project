"""URDF consistency, dynamics, collision and trajectory tests."""
import subprocess
import sys
from pathlib import Path

import numpy as np
from lxml import etree

from arm6_control.core.collision import CollisionChecker, seg_seg_dist
from arm6_control.core.dynamics import Dynamics
from arm6_control.core.kinematics import make_T
from arm6_control.core.trajectory import PEAK_A, PEAK_V, cartesian_move, check_limits, joint_move

ROOT = Path(__file__).resolve().parents[4]
URDF = ROOT / "ros2_ws" / "src" / "arm6_description" / "urdf"


def _axis_rot(ax, q):
    ax = np.asarray(ax, float) / np.linalg.norm(ax)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + np.sin(q) * K + (1 - np.cos(q)) * K @ K


def _urdf_fk(path, link, qmap):
    root = etree.parse(str(path)).getroot()
    c2j = {j.find("child").get("link"): j for j in root.findall("joint")}
    chain = []
    while link in c2j:
        j = c2j[link]
        chain.append(j)
        link = j.find("parent").get("link")
    T = np.eye(4)
    for j in reversed(chain):
        T = T @ make_T(p=[float(v) for v in j.find("origin").get("xyz").split()])
        if j.get("type") == "revolute":
            T = T @ make_T(_axis_rot([float(v) for v in j.find("axis").get("xyz").split()], qmap[j.get("name")]))
    return T


def test_urdf_matches_core_kinematics(arm):
    rng = np.random.default_rng(0)
    for fn in ("arm6.urdf", "arm6_gazebo.urdf"):
        for _ in range(200):
            q = rng.uniform(arm.lower, arm.upper)
            assert np.allclose(_urdf_fk(URDF / fn, "tcp", dict(zip(arm.p.joint_names, q))), arm.fk(q), atol=1e-9)


def test_urdf_is_up_to_date(tmp_path):
    """The committed URDF must equal what the generator produces from arm_params.yaml."""
    before = (URDF / "arm6.urdf").read_text()
    subprocess.run([sys.executable, str(ROOT / "tools" / "generate_urdf.py")], check=True, capture_output=True)
    assert (URDF / "arm6.urdf").read_text() == before, "run tools/generate_urdf.py and commit the result"


def test_urdf_limits_match_params(arm):
    root = etree.parse(str(URDF / "arm6.urdf")).getroot()
    for i, n in enumerate(arm.p.joint_names):
        lim = root.find(f"joint[@name='{n}']/limit")
        assert np.isclose(float(lim.get("lower")), arm.lower[i], atol=1e-6)
        assert np.isclose(float(lim.get("upper")), arm.upper[i], atol=1e-6)


def test_gravity_torque_is_energy_gradient(arm):
    d = Dynamics(arm)
    rng = np.random.default_rng(1)
    for _ in range(5):
        q = rng.uniform(arm.lower, arm.upper)
        num = np.array([(d.potential_energy(q + e) - d.potential_energy(q - e)) / 2e-6 for e in np.eye(6) * 1e-6])
        assert np.allclose(d.gravity_torque(q), num, atol=1e-6)


def test_mass_matrix_and_power_balance(arm):
    d = Dynamics(arm)
    rng = np.random.default_rng(2)
    q, qd, qdd = rng.uniform(arm.lower, arm.upper), rng.normal(size=6), rng.normal(size=6)
    M = d.mass_matrix(q)
    assert np.allclose(M, M.T, atol=1e-12) and np.all(np.linalg.eigvalsh(M) > 0)
    h = 1e-6
    KE = lambda q_, qd_: 0.5 * qd_ @ d.mass_matrix(q_) @ qd_  # noqa: E731
    dKE = (KE(q + qd * h, qd + qdd * h) - KE(q - qd * h, qd - qdd * h)) / (2 * h)
    assert np.isclose(dKE, qd @ d.rnea(q, qd, qdd, gravity=False), rtol=1e-4)


def test_payload_increases_shoulder_torque(arm):
    q = np.array([0, np.pi / 2, -arm.beta, 0, 0, 0])
    t0 = abs(Dynamics(arm, payload=0).gravity_torque(q)[1])
    t1 = abs(Dynamics(arm, payload=0.5).gravity_torque(q)[1])
    lever = arm.fk(q)[0, 3] - arm.fk_all(q)[1][0, 3]
    assert np.isclose(t1 - t0, 0.5 * 9.81 * lever, rtol=1e-6)


def test_segment_distance():
    z = np.zeros(3)
    assert np.isclose(seg_seg_dist(z, np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([1.0, 1, 0])), 1.0)
    assert np.isclose(seg_seg_dist(np.array([-1.0, 0, 0]), np.array([1.0, 0, 0]),
                                   np.array([0, -1.0, 0.5]), np.array([0, 1.0, 0.5])), 0.5)


def test_collision_detects_folded_arm(arm):
    cc = CollisionChecker(arm)
    assert cc.is_free(np.zeros(6))
    q_floor = np.array([0, np.radians(105), np.radians(60), 0, 0, 0])     # forearm driven into the floor
    assert cc.ground_collision(q_floor)


def test_joint_move_respects_limits(arm):
    rng = np.random.default_rng(3)
    for _ in range(20):
        q0, q1 = rng.uniform(arm.lower, arm.upper, size=(2, 6))
        tr = joint_move(arm, q0, q1, 0.0)
        r = check_limits(arm, tr)
        assert r["vel_util"] <= 1.0 + 1e-6 and r["acc_util"] <= 1.0 + 1e-6
        assert np.allclose(tr.q[0], q0) and np.allclose(tr.q[-1], q1)
        assert np.allclose(tr.qd[[0, -1]], 0) and np.allclose(tr.qdd[[0, -1]], 0)
    assert np.isclose(PEAK_V, 1.875) and np.isclose(PEAK_A, 5.7735, atol=1e-4)


def test_cartesian_move_is_straight(arm):
    q0 = arm.ik(arm.tool_pose([0.30, -0.05, 0.20]), q_ref=np.zeros(6))
    T1 = arm.tool_pose([0.40, 0.08, 0.25])
    tr = cartesian_move(arm, q0, T1, 0.0)
    P = np.array([arm.fk(q)[:3, 3] for q in tr.q])
    a, b = P[0], P[-1]
    dev = np.linalg.norm(np.cross(P - a, (b - a) / np.linalg.norm(b - a)), axis=1)
    assert dev.max() < 1e-6 and np.allclose(b, T1[:3, 3], atol=1e-9)
    assert check_limits(arm, tr)["vel_util"] <= 1.0
