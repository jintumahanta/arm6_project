"""Task-level evaluation.

trajectory : joint position/velocity/acceleration profiles of the pick & place, vs limits
vision     : detection error over random box positions (simulated camera, sensor noise)
pick       : end-to-end success rate over random box positions (detect -> plan -> verify)
gesture    : One-Euro filter vs raw hand signal (jitter at rest, lag on a step)
"""
import time

import numpy as np
from common import BLUE, GREEN, GREY, ORANGE, RED, plt, save_results, savefig

from arm6_control.core.filters import OneEuroFilter
from arm6_control.core.kinematics import Arm6
from arm6_control.core.pick_place import PickPlacePlanner
from arm6_control.core.scene import Scene
from arm6_control.core.trajectory import PlanningError, check_limits
from arm6_control.core.vision import detect, render


def trajectory_eval(arm):
    pl = PickPlacePlanner(arm)
    plan = pl.plan(pl.q_ready, pl.scene.box("target_box").centre)
    tr = plan.trajectory
    fig, axs = plt.subplots(3, 1, figsize=(12, 8.5), sharex=True)
    for i in range(6):
        axs[0].plot(tr.t, np.degrees(tr.q[:, i]), label=f"J{i + 1}")
        axs[1].plot(tr.t, tr.qd[:, i] / arm.p.vmax[i] * 100)
        axs[2].plot(tr.t, tr.qdd[:, i] / arm.p.amax[i] * 100)
    axs[0].set_ylabel("position [deg]")
    axs[1].set_ylabel("velocity [% of limit]")
    axs[2].set_ylabel("acceleration [% of limit]")
    for ax in axs[1:]:
        ax.axhline(100, color=RED, ls="--", lw=1)
        ax.axhline(-100, color=RED, ls="--", lw=1)
    for ax in axs:
        for t0, name in tr.stages:
            ax.axvline(t0, color=GREY, lw=0.6, ls=":")
    for t0, name in tr.stages:
        axs[0].text(t0 + 0.05, 0.98, name, rotation=90, fontsize=7, va="top", color=GREY,
                    transform=axs[0].get_xaxis_transform())
    axs[0].legend(ncol=6, fontsize=8, loc="lower right")
    axs[0].set_title("Pick & place trajectory: quintic joint moves + straight-line Cartesian segments")
    axs[2].set_xlabel("time [s]")
    savefig(fig, "trajectory.png")
    tcp = np.array([arm.fk(q)[:3, 3] for q in tr.q[::4]])
    rep = check_limits(arm, tr)
    jerk = np.abs(np.gradient(tr.qdd, tr.t, axis=0)).max()
    return {**rep, "duration_s": tr.duration, "stages": tr.stages, "tcp_path_length_m":
            float(np.sum(np.linalg.norm(np.diff(tcp, axis=0), axis=1))), "max_joint_jerk_rad_s3": float(jerk)}


def vision_eval(n=150):
    rng = np.random.default_rng(3)
    errs, miss, lat = [], 0, []
    for _ in range(n):
        sc = Scene()
        b, o = sc.box("target_box"), sc.box("distractor")
        while True:
            b.centre[:2] = [rng.uniform(0.43, 0.60), rng.uniform(-0.30, 0.30)]
            o.centre[:2] = [rng.uniform(0.43, 0.60), rng.uniform(-0.30, 0.30)]
            if np.linalg.norm(b.centre[:2] - o.centre[:2]) > 0.09:
                break
        img = render(sc, rng, noise=rng.uniform(2, 8))
        t0 = time.perf_counter()
        d = detect(img, sc, "red")
        lat.append((time.perf_counter() - t0) * 1e3)
        if d is None:
            miss += 1
            continue
        errs.append(d.centre - b.centre)
    E = np.array(errs) * 1000
    En = np.linalg.norm(E, axis=1)
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    axs[0].hist(En, bins=30, color=BLUE)
    axs[0].axvline(np.percentile(En, 95), color=RED, ls="--", label=f"95th pct {np.percentile(En, 95):.1f} mm")
    axs[0].set_xlabel("3-D position error [mm]")
    axs[0].set_title(f"Box localisation error ({n} random scenes, noise 2-8 DN)")
    axs[0].legend()
    axs[1].boxplot([E[:, 0], E[:, 1], E[:, 2]])
    axs[1].set_xticks([1, 2, 3], ["x (depth)", "y", "z"])
    axs[1].set_ylabel("error [mm]")
    axs[1].set_title("Error per axis")
    savefig(fig, "vision_eval.png")
    return {"scenes": n, "detected_pct": 100 * (n - miss) / n, "mean_error_mm": float(En.mean()),
            "p95_error_mm": float(np.percentile(En, 95)), "max_error_mm": float(En.max()),
            "mean_abs_axis_error_mm": np.abs(E).mean(0).round(2).tolist(), "detect_time_ms": float(np.mean(lat))}


def pick_eval(arm, n=60):
    rng = np.random.default_rng(11)
    ok, times, plan_t, fails, pos = 0, [], [], [], []
    for _ in range(n):
        sc = Scene()
        b = sc.box("target_box")
        b.centre[:2] = [rng.uniform(0.43, 0.62), rng.uniform(-0.28, 0.28)]
        o = sc.box("distractor")
        if np.linalg.norm(b.centre[:2] - o.centre[:2]) < 0.10:
            o.centre[1] = b.centre[1] + (0.14 if b.centre[1] < 0 else -0.14)
        d = detect(render(sc, rng), sc, "red")
        pl = PickPlacePlanner(arm, sc)
        try:
            if d is None:
                raise PlanningError("not detected")
            t0 = time.perf_counter()
            plan = pl.plan(pl.q_ready, d.centre)
            plan_t.append(time.perf_counter() - t0)
            # verify: the executed grasp pose holds the TRUE box (detection error within finger clearance)
            T = arm.fk(plan.segments[2][1].q[-1])
            rel = T[:3, :3].T @ (b.centre - T[:3, 3])
            lateral = abs(rel[1])
            clearance = (arm.p.finger_travel - sc.box_size / 2)
            if lateral > clearance or abs(rel[2]) > 0.02:
                raise PlanningError(f"grasp misaligned by {lateral * 1000:.1f} mm")
            ok += 1
            times.append(plan.trajectory.duration)
            pos.append((b.centre[0], b.centre[1], 1))
        except PlanningError as e:
            fails.append(str(e))
            pos.append((b.centre[0], b.centre[1], 0))
    P = np.array(pos)
    # reach envelope (grasp pose reachable + collision-free) on a grid
    sc0 = Scene()
    sc0.boxes = [sc0.box("target_box")]              # envelope of the arm + shelf only
    pl0 = PickPlacePlanner(arm, sc0)
    gx, gy = np.arange(0.42, 0.635, 0.01), np.arange(-0.30, 0.305, 0.01)
    R = np.array([[pl0.reachable([x, y, 0.13]) for y in gy] for x in gx], float)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.contourf(gy, gx, R, levels=[0.5, 1.5], colors=[BLUE], alpha=0.12)
    ax.contour(gy, gx, R, levels=[0.5], colors=[BLUE], linewidths=1.5)
    ax.scatter(P[P[:, 2] == 1, 1], P[P[:, 2] == 1, 0], color=GREEN, label="picked & placed")
    rej = np.array(["envelope" in f for f in fails])
    Pf = P[P[:, 2] == 0]
    if len(Pf):
        ax.scatter(Pf[rej, 1], Pf[rej, 0], color=ORANGE, marker="x", s=55, label="rejected: out of reach")
        ax.scatter(Pf[~rej, 1], Pf[~rej, 0], color=RED, marker="X", s=70, label="failed")
    ax.set_xlabel("box y [m]")
    ax.set_ylabel("box x [m]  (depth into shelf, front edge at 0.40)")
    ax.legend(loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.32))
    n_rej = int(rej.sum()) if len(Pf) else 0
    ax.set_title(f"{ok} picked, {n_rej} rejected as out of reach, {n - ok - n_rej} failed\n"
                 f"(shaded = straight-approach reach envelope)", fontsize=10)
    savefig(fig, "pick_success.png")
    return {"trials": n, "success": ok, "success_pct": 100 * ok / n,
            "rejected_out_of_reach": n_rej, "failed_other": n - ok - n_rej,
            "success_of_attempted_pct": 100 * ok / max(n - n_rej, 1),
            "cycle_time_s_mean": float(np.mean(times)) if times else None,
            "cycle_time_s_range": [float(np.min(times)), float(np.max(times))] if times else None,
            "planning_time_s_mean": float(np.mean(plan_t)) if plan_t else None, "failures": fails}


def gesture_eval():
    rng = np.random.default_rng(5)
    fs = 30.0
    t = np.arange(0, 6, 1 / fs)
    truth = np.where(t < 3, 0.0, 0.10)                         # hand still, then a 10 cm step
    meas = truth + rng.normal(0, 0.004, len(t))                 # ~4 mm landmark jitter (typical webcam)
    f = OneEuroFilter(0.8, 4.0)
    filt = np.array([f(np.array([m]), ti)[0] for m, ti in zip(meas, t)])
    ema = np.zeros_like(meas)
    for k in range(len(meas)):
        ema[k] = meas[k] if k == 0 else 0.15 * meas[k] + 0.85 * ema[k - 1]
    rest = (t > 1) & (t < 3)

    def lag(x):
        k = np.argmax((t >= 3) & (x > 0.09))
        return (t[k] - 3.0) * 1000

    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(t, meas * 1000, color=GREY, lw=0.8, label="raw hand signal")
    ax.plot(t, ema * 1000, color=ORANGE, label="EMA (alpha 0.15)")
    ax.plot(t, filt * 1000, color=BLUE, lw=2, label="One-Euro (ours)")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("target [mm]")
    ax.set_title("Gesture smoothing: steady when still, fast when moving")
    ax.legend()
    savefig(fig, "gesture_filter.png")
    return {"jitter_raw_mm": float(meas[rest].std() * 1000), "jitter_one_euro_mm": float(filt[rest].std() * 1000),
            "jitter_ema_mm": float(ema[rest].std() * 1000), "lag_90pct_one_euro_ms": lag(filt),
            "lag_90pct_ema_ms": lag(ema)}


def main():
    arm = Arm6()
    for name, fn in [("trajectory", lambda: trajectory_eval(arm)), ("vision", vision_eval),
                     ("pick", lambda: pick_eval(arm)), ("gesture", gesture_eval)]:
        r = fn()
        save_results(name, r)
        print(name, {k: v for k, v in r.items() if k not in ("stages", "failures")})
        if r.get("failures"):
            print("   failures:", r["failures"])


if __name__ == "__main__":
    main()
