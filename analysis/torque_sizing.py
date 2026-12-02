"""Static + dynamic joint torque analysis and motor sizing (iterated with motor masses).

Worst case static : maximum |gravity torque| over 40k collision-free configurations, 0.5 kg payload.
Worst case dynamic: inverse dynamics (RNEA) along the full-speed pick & place trajectory and along
                    aggressive full-speed joint moves between random configurations.
Required          : safety_factor x max(static worst case, dynamic peak).
"""
import numpy as np
from common import BLUE, GREEN, GREY, ORANGE, RED, plt, save_results, savefig

from arm6_control.core.collision import CollisionChecker
from arm6_control.core.dynamics import Dynamics, size_joint
from arm6_control.core.kinematics import Arm6
from arm6_control.core.pick_place import PickPlacePlanner
from arm6_control.core.trajectory import joint_move


def motor_mounts(arm):
    """Where each joint's actuator sits (carrying link index, position in that link's joint frame).
    J1/J2 motors sit in the base/turret and do not load J2. As in the render, the J3 motor lives in
    the elbow housing BEHIND the elbow axis (acts as a counterweight for J3)."""
    p = arm.p
    return {2: (2, [-0.045, 0.0, p.a3]),                    # J3 motor -> link_3 (elbow housing)
            3: (2, [0.035, 0.0, p.a3]),                     # J4 servo -> link_3, front of housing
            4: (3, [p.d4 - p.j4_offset - 0.035, 0, 0]),     # J5 servo -> link_4, near the wrist
            5: (4, [0.02, 0.0, 0.0])}                       # J6 servo -> link_5


def build_dyn(arm, motor_mass, payload=None, compensate=None):
    d = Dynamics(arm, payload=payload)
    for j, (link, com) in motor_mounts(arm).items():
        if motor_mass[j] > 0:
            d.add_point_mass(link, motor_mass[j], com)
    return d


def requirements(arm, dyn, cc, rng, traj, comp=None):
    """Peak |torque| per joint: static sampling, pick-place trajectory, aggressive moves.
    comp: optional function q -> torque subtracted (ideal counterbalance)."""
    c = comp or (lambda q: np.zeros(6))
    Q = rng.uniform(arm.lower, arm.upper, size=(15000, 6))
    st = np.abs(np.array([dyn.gravity_torque(q) - c(q) for q in Q if not cc.ground_collision(q)])).max(0)
    tau_pp = np.array([dyn.rnea(traj.q[k], traj.qd[k], traj.qdd[k]) - c(traj.q[k]) for k in range(len(traj.t))])
    agg = np.zeros(6)
    for _ in range(25):
        q0, q1 = rng.uniform(arm.lower * 0.8, arm.upper * 0.8, size=(2, 6))
        mv = joint_move(arm, q0, q1, 0.0, dt=0.02)
        agg = np.maximum(agg, np.abs([dyn.rnea(mv.q[k], mv.qd[k], mv.qdd[k]) - c(mv.q[k])
                                      for k in range(len(mv.t))]).max(0))
    return st, np.abs(tau_pp).max(0), agg, tau_pp


def main():
    arm = Arm6()
    p = arm.p
    cc = CollisionChecker(arm)
    pl = PickPlacePlanner(arm)
    tr = pl.plan(pl.q_ready, [0.47, 0.06, 0.13]).trajectory

    # ---- iterate: motor masses change the torques that size the motors
    motor_mass = np.zeros(6)
    history = []
    for it in range(6):
        dyn = build_dyn(arm, motor_mass)
        st, dp, agg, tau_pp = requirements(arm, dyn, cc, np.random.default_rng(7), tr)
        peak = np.maximum.reduce([st, dp, agg])
        req = p.safety_factor * peak
        sel = [size_joint(req[i], p.vmax[i]) for i in range(6)]
        new_mass = np.array([s.get("mass", 0.0) for s in sel])
        history.append({"iteration": it, "J2_required_Nm": float(req[1]), "J3_required_Nm": float(req[2]),
                        "moving_motor_mass_kg": float(new_mass[2:].sum())})
        print(f"  iter {it}: J2 req {req[1]:.2f} N m, J3 req {req[2]:.2f} N m, "
              f"motor masses on the arm {new_mass[2:].sum():.2f} kg")
        if np.allclose(new_mass, motor_mass):
            break
        motor_mass = new_mass
    for i in range(6):
        sp_ = sel[i].get("output_speed_deg_s", 0)
        sel[i]["speed_note"] = (f"**{sp_:.0f}°/s (below the {np.degrees(p.vmax[i]):.0f}°/s spec)**"
                                if sel[i].get("speed_limited") else f"{sp_:.0f}°/s")
    sizing = [{"joint": p.joint_names[i], "static_max_Nm": st[i], "pickplace_peak_Nm": dp[i],
               "aggressive_peak_Nm": agg[i], "required_with_SF_Nm": req[i],
               "required_speed_deg_s": np.degrees(p.vmax[i]), **sel[i]} for i in range(6)]

    # ---- design fix for J2: ideal counterbalance spring cancelling the ARM's own gravity torque
    dyn_arm_only = build_dyn(arm, motor_mass, payload=0.0)
    comp = lambda q: np.array([0, dyn_arm_only.gravity_torque(q)[1], 0, 0, 0, 0])  # noqa: E731
    st_c, dp_c, agg_c, _ = requirements(arm, dyn, cc, np.random.default_rng(7), tr, comp)
    req_c = p.safety_factor * max(st_c[1], dp_c[1], agg_c[1])
    sel_c = size_joint(req_c, p.vmax[1])

    # ---- figures
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.4), gridspec_kw={"width_ratios": [1.1, 1.6]})
    x = np.arange(6)
    w = 0.2
    ax = axs[0]
    ax.bar(x - 1.5 * w, st, w, label="static worst case", color=BLUE)
    ax.bar(x - 0.5 * w, dp, w, label="pick & place peak", color=GREY)
    ax.bar(x + 0.5 * w, agg, w, label="full-speed moves peak", color=ORANGE)
    ax.bar(x + 1.5 * w, req, w, label=f"required (SF {p.safety_factor:g})", color=RED)
    ax.bar(1 + 2.5 * w, req_c, w, label="J2 with counterbalance", color=GREEN)
    ax.set_xticks(x, [f"J{i + 1}" for i in range(6)])
    ax.set_ylabel("torque [N m]")
    ax.set_title("Joint torque requirements (0.5 kg payload, incl. motor masses)")
    ax.legend(fontsize=8)
    ax = axs[1]
    for i in range(6):
        ax.plot(tr.t, tau_pp[:, i], label=f"J{i + 1}")
    for t0, name in tr.stages:
        ax.axvline(t0, color=GREY, lw=0.6, ls=":")
        ax.text(t0 + 0.05, 0.02, name, rotation=90, fontsize=6.5, va="bottom", color=GREY,
                transform=ax.get_xaxis_transform())
    ax.set_xlabel("time [s]")
    ax.set_ylabel("joint torque [N m]")
    ax.set_title("Inverse dynamics (RNEA) along the pick & place trajectory")
    ax.legend(ncol=6, fontsize=8, loc="upper right")
    savefig(fig, "torque_analysis.png")

    q_stretch = np.array([0, np.pi / 2, -arm.beta, 0, 0, 0])   # upper arm horizontal, forearm collinear
    d_bare, d_pay = Dynamics(arm, payload=0.0), Dynamics(arm)
    res = {
        "quick_check_0p5kg_at_0p3m_Nm": 0.5 * 9.81 * 0.3,
        "stretched_horizontal_tcp_radius_from_J2_m": float(arm.fk(q_stretch)[0, 3] - arm.fk_all(q_stretch)[1][0, 3]),
        "stretched_J2_gravity_Nm": {
            "links_only": float(abs(d_bare.gravity_torque(q_stretch)[1])),
            "links_plus_payload": float(abs(d_pay.gravity_torque(q_stretch)[1])),
            "links_payload_motors": float(abs(dyn.gravity_torque(q_stretch)[1]))},
        "iterations": history,
        "joints": sizing,
        "counterbalance_J2": {"required_with_SF_Nm": float(req_c), **sel_c},
        "moving_motor_mass_kg": float(motor_mass[2:].sum()),
    }
    sp = res["stretched_J2_gravity_Nm"]
    sp["payload_share_pct"] = 100 * (sp["links_plus_payload"] - sp["links_only"]) / sp["links_payload_motors"]
    res["safety_factor"] = p.safety_factor
    res["quick_check_underestimate_factor"] = sp["links_payload_motors"] / res["quick_check_0p5kg_at_0p3m_Nm"]
    res["motor_mass_increase_J2_pct"] = 100 * (history[-1]["J2_required_Nm"] / history[0]["J2_required_Nm"] - 1)
    save_results("torque", res)
    for s_ in sizing:
        print(f"{s_['joint']}: req {s_['required_with_SF_Nm']:.2f} N m -> {s_['actuator']} x{s_.get('ratio', '-')}"
              f" -> {s_.get('output_speed_deg_s', 0):.0f} deg/s{' (SPEED-LIMITED)' if s_.get('speed_limited') else ''}")
    print("counterbalanced J2:", res["counterbalance_J2"])
    print("stretched:", sp)

if __name__ == "__main__":
    main()
