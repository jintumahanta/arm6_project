"""Kinematic design drawing: side view at the zero pose with every dimension annotated."""
import numpy as np
from common import BLUE, GREY, ORANGE, plt, save_results, savefig

from arm6_control.core.kinematics import Arm6


def main():
    arm = Arm6()
    p = arm.p
    F = arm.fk_all(np.zeros(6))
    J = {f"J{i + 1}": F[i][:3, 3] for i in range(6)}
    tcp = F[6][:3, 3]
    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    ax.set_aspect("equal")
    ax.grid(False)
    # links (x-z plane)
    ax.fill_between([-0.11, 0.11], 0, 0.025, color=BLUE, alpha=0.9)
    ax.fill_between([-0.085, 0.085], 0.025, p.j1_height, color=BLUE, alpha=0.75)
    pts = [(0, p.j1_height), (J["J2"][0], J["J2"][2]), (J["J3"][0], J["J3"][2]),
           (J["J3"][0], J["J3"][2] + p.a3), (J["J5"][0], J["J5"][2]), (tcp[0], tcp[2])]
    lw = [16, 12, 10, 8, 6]
    for i in range(len(pts) - 1):
        ax.plot(*zip(pts[i], pts[i + 1]), color=BLUE, lw=lw[i], solid_capstyle="round", alpha=0.85)
    ax.add_patch(plt.Rectangle((J["J3"][0] - 0.07, J["J3"][2] + p.a3 - 0.0375), 0.10, 0.075, color=BLUE, alpha=0.6))
    for name, pos in J.items():
        ax.plot(pos[0], pos[2], "o", ms=9, mfc="white", mec="k", zorder=5)
        ax.annotate(name, (pos[0], pos[2]), xytext=(6, 8), textcoords="offset points", fontsize=9, weight="bold")
    ax.plot(tcp[0], tcp[2], "x", color=ORANGE, ms=10, mew=3, zorder=6)
    ax.annotate("TCP", (tcp[0], tcp[2]), xytext=(6, -14), textcoords="offset points", color=ORANGE, weight="bold")

    def dim(a, b, label, off, horiz):
        a, b = np.array(a, float), np.array(b, float)
        if horiz:
            y = max(a[1], b[1]) + off
            ax.annotate("", (a[0], y), (b[0], y), arrowprops=dict(arrowstyle="<->", color=GREY))
            ax.text((a[0] + b[0]) / 2, y + 0.008, label, ha="center", fontsize=9)
        else:
            x = max(a[0], b[0]) + off
            ax.annotate("", (x, a[1]), (x, b[1]), arrowprops=dict(arrowstyle="<->", color=GREY))
            ax.text(x + 0.008, (a[1] + b[1]) / 2, label, va="center", fontsize=9)

    dim((0, 0), (0, p.d1), f"d1 = {p.d1 * 1e3:.0f} mm", -0.17, False)
    dim((0, p.d1), (p.a1, p.d1), f"a1 = {p.a1 * 1e3:.0f}", -0.045, True)
    dim(J["J2"][[0, 2]], J["J3"][[0, 2]], f"a2 = {p.a2 * 1e3:.0f} mm", -0.12, False)
    dim(J["J3"][[0, 2]], (J["J3"][0], J["J3"][2] + p.a3), f"a3 = {p.a3 * 1e3:.0f}", 0.03, False)
    dim((J["J3"][0], J["J5"][2]), J["J5"][[0, 2]], f"d4 = {p.d4 * 1e3:.0f} mm", 0.065, True)
    dim(J["J5"][[0, 2]], tcp[[0, 2]], f"d6 = {p.d6 * 1e3:.0f} mm", 0.025, True)
    ax.axhline(0, color="k", lw=1)
    ax.set_xlim(-0.25, 0.48)
    ax.set_ylim(-0.02, 0.52)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("z [m]")
    src = "ESTIMATED from render" if "estimated" in p.source else "from STEP files"
    ax.set_title(f"arm6 kinematic layout at q = 0  (dimensions {src})")
    txt = ("J1 yaw (Z)   J2 shoulder pitch (Y)   J3 elbow pitch (Y)\n"
           "J4 forearm roll (X)   J5 wrist pitch (Y)   J6 tool roll (X)\n"
           "J4/J5/J6 axes intersect at J5 -> spherical wrist -> closed-form IK")
    ax.text(0.98, 0.04, txt, transform=ax.transAxes, va="bottom", ha="right", fontsize=8.5,
            bbox=dict(boxstyle="round", fc="white", ec=GREY))
    savefig(fig, "arm_layout.png")
    lim = [(n, round(np.degrees(lo)), round(np.degrees(hi)), round(np.degrees(v))) for n, lo, hi, v in
           zip(p.joint_names, p.lower, p.upper, p.vmax)]
    save_results("design", {
        "dimension_source": p.source,
        "dims_mm": {k: round(getattr(p, k) * 1e3, 1) for k in ("d1", "a1", "a2", "a3", "d4", "d6")},
        "max_wrist_reach_from_J2_mm": round(arm.max_wc_reach * 1e3, 1),
        "max_tcp_reach_from_J2_mm": round((arm.max_wc_reach + p.d6) * 1e3, 1),
        "joint_limits_deg": lim,
        "total_moving_mass_kg": round(sum(l.mass for l in p.links), 2),
    })


if __name__ == "__main__":
    main()
