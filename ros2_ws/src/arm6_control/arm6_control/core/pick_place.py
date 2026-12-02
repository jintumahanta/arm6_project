"""Pick-and-place task planner (ROS-independent so it can be tested anywhere).

Sequence (each stage collision-checked against the shelf, tray, floor and itself):
  move_to_pregrasp (joint)  -> approach (Cartesian)  -> grasp (close gripper, attach)
  -> lift (Cartesian, +z)   -> retreat (Cartesian)   -> transit (joint, via 'ready' if needed)
  -> lower (Cartesian)      -> release (open, detach) -> depart (Cartesian) -> return_home (joint)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .collision import CollisionChecker
from .kinematics import Arm6
from .scene import Scene
from .trajectory import (PlanningError, Trajectory, cartesian_move, check_limits, concat,
                         gripper_move, joint_move)


@dataclass
class GraspConfig:
    back_off: float = 0.010        # TCP sits this far in front of the box centre (palm clearance)
    dz: float = 0.005              # grasp slightly above the centre
    pregrasp_dist: float = 0.10    # stand-off before the straight approach
    lift: float = 0.030
    retreat: float = 0.15
    place_hover: float = 0.08
    squeeze: float = 0.002         # finger command below half box width -> grip force (sim)
    shelf_clearance: float = 0.07  # staging TCP stays this far in front of the shelf edge


@dataclass
class PlanResult:
    trajectory: Trajectory
    report: dict = field(default_factory=dict)
    segments: list = field(default_factory=list)   # [(stage, Trajectory, attached_after, kind)]


class PickPlacePlanner:
    def __init__(self, arm: Arm6 | None = None, scene: Scene | None = None, grasp: GraspConfig | None = None):
        self.arm = arm or Arm6()
        self.scene = scene or Scene()
        self.g = grasp or GraspConfig()
        self.cc = CollisionChecker(self.arm)
        self.open = self.arm.p.finger_travel
        T_ready = self.arm.tool_pose([0.22, 0.0, 0.30], approach=(1, 0, 0))
        self.q_ready = self.arm.ik(T_ready, q_ref=np.zeros(6))
        assert self.q_ready is not None, "ready pose unreachable - check arm_params.yaml"

    # ------------------------------------------------------------- helpers
    def _validator(self, carrying: bool, target: str | None, ignore_all_boxes=False):
        self.cc.set_carrying(self.scene.box_size if carrying else None, self.g.back_off)
        obs = self.scene.obstacles(include_boxes=not ignore_all_boxes, ignore=target)
        return obs, (lambda q: self.cc.is_free(q, obs))

    def _check_traj(self, tr: Trajectory, obs, every: int = 3) -> list[str]:
        for k in range(0, len(tr.t), every):
            hits = self.cc.self_collision(tr.q[k]) + self.cc.ground_collision(tr.q[k]) + \
                self.cc.scene_collision(tr.q[k], obs)
            if hits:
                return hits
        return []

    def _joint_checked(self, q0, q1, grip, obs) -> Trajectory:
        direct = joint_move(self.arm, q0, q1, grip)
        if not self._check_traj(direct, obs):
            return direct
        a = joint_move(self.arm, q0, self.q_ready, grip)
        b = joint_move(self.arm, self.q_ready, q1, grip)
        for seg in (a, b):
            hits = self._check_traj(seg, obs)
            if hits:
                raise PlanningError(f"joint move collides even via 'ready': {hits[:3]}")
        return concat([("a", a, False), ("b", b, False)])

    def grasp_pose(self, box_centre, approach=(1, 0, 0)):
        a = np.asarray(approach, float)
        a /= np.linalg.norm(a)
        p = np.asarray(box_centre) - self.g.back_off * a + np.array([0, 0, self.g.dz])
        return self.arm.tool_pose(p, approach=a)

    # ------------------------------------------------------------- feasibility
    def reachable(self, box_centre, target: str = "target_box") -> bool:
        """Can the grasp pose itself be reached collision-free (straight-in approach)?"""
        _, v = self._validator(False, target)
        return self.arm.ik(self.grasp_pose(box_centre), q_ref=self.q_ready, validator=v) is not None

    def base_shift_needed(self, box_centre, max_shift: float = 0.30, step: float = 0.01):
        """How far the (mobile) base would have to move towards the shelf (+x) so the box
        becomes reachable. None if not even max_shift helps."""
        c = np.asarray(box_centre, float)
        for d in np.arange(step, max_shift + 1e-9, step):
            if self.reachable(c - np.array([d, 0, 0])):
                return float(d)
        return None

    # ------------------------------------------------------------- main
    def plan(self, q_start, box_centre, place_centre=None, target: str = "target_box") -> PlanResult:
        arm, g = self.arm, self.g
        place_centre = self.scene.place_position if place_centre is None else np.asarray(place_centre)
        box_centre = np.asarray(box_centre, float)
        grip_closed = self.scene.box_size / 2 - g.squeeze

        # --- key poses
        T_grasp = self.grasp_pose(box_centre, (1, 0, 0))
        # Stage OUTSIDE the shelf, then enter/leave with straight lines, so joint-space
        # moves never sweep the gripper through a shelf board (matters for deep boxes).
        outside_x = self.scene.shelf_front_x - g.shelf_clearance
        d_in = max(g.pregrasp_dist, T_grasp[0, 3] - outside_x)
        T_pre = T_grasp.copy(); T_pre[:3, 3] -= d_in * T_grasp[:3, 0]
        T_lift = T_grasp.copy(); T_lift[2, 3] += g.lift
        T_retreat = T_lift.copy(); T_retreat[:3, 3] -= max(g.retreat, T_lift[0, 3] - outside_x) * T_grasp[:3, 0]
        a_place = np.array([place_centre[0], place_centre[1], 0.0])
        a_place /= np.linalg.norm(a_place)
        T_place = self.grasp_pose(place_centre, a_place)
        T_hover = T_place.copy(); T_hover[2, 3] += g.place_hover

        if not self.reachable(box_centre, target):
            d = self.base_shift_needed(box_centre)
            hint = f"; base must move {d * 100:.0f} cm closer" if d else ""
            raise PlanningError(f"box at {np.round(box_centre, 3).tolist()} is outside the arm's "
                                f"straight-approach reach envelope{hint}")
        obs_free, v_free = self._validator(False, target)
        obs_carry, v_carry = self._validator(True, target)
        obs_lift, v_lift = self._validator(False, target)      # box still touching the board

        segs = []
        self.cc.set_carrying(None)
        q_pre = arm.ik(T_pre, q_ref=q_start, validator=v_free)
        if q_pre is None:
            raise PlanningError("pre-grasp pose unreachable or in collision")
        segs.append(("move_to_pregrasp", self._joint_checked(q_start, q_pre, self.open, obs_free), False))
        approach = cartesian_move(arm, q_pre, T_grasp, self.open, v_free)
        segs.append(("approach", approach, False))
        q_g = approach.q[-1]
        segs.append(("grasp", gripper_move(arm, q_g, self.open, grip_closed), False))
        lift = cartesian_move(arm, q_g, T_lift, grip_closed, v_lift, v_lin=0.04)
        segs.append(("lift", lift, True))

        self.cc.set_carrying(self.scene.box_size, g.back_off)
        retreat = cartesian_move(arm, lift.q[-1], T_retreat, grip_closed, v_carry)
        segs.append(("retreat", retreat, True))
        q_hover = arm.ik(T_hover, q_ref=retreat.q[-1], validator=v_carry)
        if q_hover is None:
            raise PlanningError("place hover pose unreachable or in collision")
        segs.append(("transit", self._joint_checked(retreat.q[-1], q_hover, grip_closed, obs_carry), True))
        obs_place = [o for o in obs_carry if o.name != "tray"]   # box will touch the tray
        v_place = lambda q: self.cc.is_free(q, obs_place)
        lower = cartesian_move(arm, q_hover, T_place, grip_closed, v_place, v_lin=0.05)
        segs.append(("lower", lower, True))

        self.cc.set_carrying(None)
        segs.append(("release", gripper_move(arm, lower.q[-1], grip_closed, self.open), False))
        depart = cartesian_move(arm, lower.q[-1], T_hover, self.open, v_free)
        segs.append(("depart", depart, False))
        segs.append(("return_home", self._joint_checked(depart.q[-1], self.q_ready, self.open, obs_free), False))

        tr = concat(segs)
        kinds = {"grasp": "gripper", "release": "gripper"}
        attach_after = {"grasp": True, "release": False}
        seg_list = [(n, t, attach_after.get(n, a), kinds.get(n, "arm")) for n, t, a in segs]
        rep = check_limits(arm, tr)
        rep.update({
            "duration_s": tr.duration,
            "stages": [(round(float(t), 2), n) for t, n in tr.stages],
            "grasp_error_mm": float(np.linalg.norm(arm.fk(q_g)[:3, 3] - T_grasp[:3, 3]) * 1e3),
            "place_error_mm": float(np.linalg.norm(arm.fk(lower.q[-1])[:3, 3] - T_place[:3, 3]) * 1e3),
        })
        return PlanResult(tr, rep, seg_list)
