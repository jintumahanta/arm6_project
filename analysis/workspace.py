"""Workspace analysis.

1. Reachable workspace: Monte-Carlo over joint space (limits + self/floor collision).
2. Shelf-task workspace: where the TCP can reach with the tool HORIZONTAL (+x approach),
   which is what shelf picking needs - with manipulability as colour.
"""
import numpy as np
from common import BLUE, GREY, ORANGE, RED, plt, save_results, savefig

from arm6_control.core.collision import CollisionChecker
from arm6_control.core.kinematics import Arm6
from arm6_control.core.scene import Scene


def main(n_samples=60000, grid=0.01):
    arm, sc = Arm6(), Scene()
    cc = CollisionChecker(arm)
    rng = np.random.default_rng(0)
    Q = rng.uniform(arm.lower, arm.upper, size=(n_samples, 6))
    pts, free = [], 0
    for q in Q:
        if not (cc.self_collision(q) or cc.ground_collision(q)):
            pts.append(arm.fk(q)[:3, 3])
            free += 1
    P = np.array(pts)
    r = np.hypot(P[:, 0], P[:, 1])

    # --- shelf-task (horizontal approach) map in the x-z plane at y = 0
    xs = np.arange(0.0, 0.66, grid)
    zs = np.arange(0.0, 0.62, grid)
    M = np.full((len(zs), len(xs)), np.nan)
    for i, z in enumerate(zs):
        for j, x in enumerate(xs):
            q = arm.ik(arm.tool_pose([x, 0.0, z], (1, 0, 0)), q_ref=np.array([0, 0.3, 0.3, 0, -0.6, 0]),
                       validator=lambda qq: not (cc.self_collision(qq) or cc.ground_collision(qq)))
            if q is not None:
                M[i, j] = arm.manipulability(q)
    reach_x = {}
    for lvl, ztop in enumerate(sc.level_tops):
        zg = ztop + sc.box_size / 2 + 0.005
        i = int(np.argmin(np.abs(zs - zg)))
        ok = xs[~np.isnan(M[i])]
        reach_x[("lower_shelf", "upper_shelf")[lvl] if lvl < 2 else f"level_{lvl}"] = float(ok.max()) if len(ok) else None

    fig, axs = plt.subplots(1, 3, figsize=(16, 5.2))
    ax = axs[0]
    ax.hexbin(r, P[:, 2], gridsize=70, cmap="Blues", mincnt=1)
    ax.set_title("Reachable TCP workspace (side section)")
    ax.set_xlabel("radial distance from J1 axis [m]")
    ax.set_ylabel("z [m]")
    ax.set_aspect("equal")
    ax = axs[1]
    ax.hexbin(P[:, 0], P[:, 1], gridsize=70, cmap="Blues", mincnt=1)
    ax.add_patch(plt.Rectangle((sc.shelf_front_x, -sc.shelf_half_width), sc.shelf_depth, 2 * sc.shelf_half_width,
                               fill=False, ec=ORANGE, lw=2, label="shelf"))
    t = sc.tray_centre
    ax.add_patch(plt.Rectangle((t[0] - sc.tray_size[0] / 2, t[1] - sc.tray_size[1] / 2), sc.tray_size[0],
                               sc.tray_size[1], fill=False, ec=GREY, lw=2, label="drop tray"))
    ax.set_title("Reachable TCP workspace (top view)")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal")
    ax.legend(loc="lower left")
    ax = axs[2]
    im = ax.imshow(M, origin="lower", extent=[xs[0], xs[-1], zs[0], zs[-1]], cmap="viridis", aspect="equal")
    fig.colorbar(im, ax=ax, label="manipulability  sqrt(det(J J^T))")
    x0, x1 = sc.shelf_front_x, sc.shelf_front_x + sc.shelf_depth
    for ztop in sc.level_tops:
        ax.add_patch(plt.Rectangle((x0, ztop - sc.board_thickness), x1 - x0, sc.board_thickness, color=ORANGE))
    b = sc.box("target_box")
    ax.add_patch(plt.Rectangle((b.centre[0] - 0.03, b.centre[2] - 0.03), 0.06, 0.06, color=RED, label="target box"))
    ax.set_title("Horizontal-approach reach (y = 0) + shelf")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("z [m]")
    ax.legend(loc="upper right")
    savefig(fig, "workspace.png")

    res = {
        "samples": n_samples, "collision_free_fraction": free / n_samples,
        "max_radial_reach_m": float(r.max()), "z_range_m": [float(P[:, 2].min()), float(P[:, 2].max())],
        "horizontal_approach_max_x_at_shelf_levels_m": reach_x,
        "shelf_depth_reachable_lower_level_m": (reach_x[next(iter(reach_x))] or 0) - sc.shelf_front_x,
    }
    save_results("workspace", res)
    print(res)


if __name__ == "__main__":
    main()
