"""Closed-form IK benchmark: accuracy, number of branches, speed; compared with numerical DLS IK."""
import time

import numpy as np
from common import BLUE, ORANGE, plt, save_results, savefig

from arm6_control.core.kinematics import Arm6, rot_error


def main(n=20000, n_num=500):
    arm = Arm6()
    rng = np.random.default_rng(42)
    Q = rng.uniform(arm.lower, arm.upper, size=(n, 6))
    Ts = [arm.fk(q) for q in Q]
    pos_err, ang_err, branches, recovered = [], [], [], 0
    t0 = time.perf_counter()
    for T in Ts:
        arm.ik_all(T)
    t_all = (time.perf_counter() - t0) / n
    t0 = time.perf_counter()
    for q, T in zip(Q, Ts):
        qs = arm.ik(T, q_ref=q)
        recovered += int(qs is not None and np.max(np.abs(qs - q)) < 1e-6)
    t_best = (time.perf_counter() - t0) / n
    for T in Ts:
        sols = arm.ik_all(T)
        branches.append(sum(s.in_limits for s in sols))
        for s in sols:
            F = arm.fk(s.q)
            pos_err.append(np.linalg.norm(F[:3, 3] - T[:3, 3]))
            ang_err.append(np.linalg.norm(rot_error(T[:3, :3], F[:3, :3])))
    pos_err, ang_err = np.array(pos_err), np.array(ang_err)

    # numerical DLS from a fixed seed (what a generic solver would do)
    num_ok, num_t, num_err = 0, 0.0, []
    for k in range(n_num):
        T = Ts[k]
        t0 = time.perf_counter()
        qn = arm.ik_numeric(T, np.zeros(6), iters=300)
        num_t += time.perf_counter() - t0
        F = arm.fk(qn)
        e = np.linalg.norm(F[:3, 3] - T[:3, 3])
        num_err.append(e)
        num_ok += int(e < 1e-5 and np.linalg.norm(rot_error(T[:3, :3], F[:3, :3])) < 1e-4)
    res = {
        "poses": n,
        "closed_form_position_error_max_m": float(pos_err.max()),
        "closed_form_orientation_error_max_rad": float(ang_err.max()),
        "mean_solutions_within_limits": float(np.mean(branches)),
        "original_configuration_recovered_pct": 100 * recovered / n,
        "time_all_branches_us": t_all * 1e6,
        "time_best_solution_us": t_best * 1e6,
        "numerical_dls_success_pct": 100 * num_ok / n_num,
        "numerical_dls_time_us": num_t / n_num * 1e6,
        "speedup_vs_numerical": (num_t / n_num) / t_best,
    }
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
    axs[0].hist(np.log10(pos_err + 1e-18), bins=60, color=BLUE)
    axs[0].set_title("Closed-form IK position error")
    axs[0].set_xlabel("log10 error [m]")
    axs[1].hist(branches, bins=np.arange(0.5, 9.5, 1), color=BLUE, rwidth=0.85)
    axs[1].set_title("Solutions per pose (within joint limits)")
    axs[1].set_xlabel("number of IK branches")
    axs[2].bar(["closed-form\n(this work)", "numerical DLS\n(generic)"], [t_best * 1e6, num_t / n_num * 1e6],
               color=[BLUE, ORANGE])
    axs[2].set_ylabel("time per solve [us]")
    axs[2].set_title(f"Speed (DLS success {res['numerical_dls_success_pct']:.0f}% from zero seed)")
    savefig(fig, "ik_benchmark.png")
    save_results("ik", res)
    print(res)


if __name__ == "__main__":
    main()
