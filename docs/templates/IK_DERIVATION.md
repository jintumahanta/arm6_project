# Closed-form inverse kinematics of arm6 (own derivation)

Implementation: `ros2_ws/src/arm6_control/arm6_control/core/kinematics.py` → `Arm6.ik_all()`.
Verified by `test_kinematics.py` (2,000 random poses, every branch, error < 1e-9) and the
benchmark in `analysis/ik_benchmark.py` (20,000 poses).

## 1. Frames and parameters

All joint frames are aligned with the base frame at the zero pose (upper arm vertical, forearm
and tool pointing along +X). Each joint is therefore a pure translation followed by a rotation
about one principal axis, the same convention the URDF uses, so FK and URDF agree exactly
(`test_urdf_matches_core_kinematics`).

| joint | axis | origin (in parent joint frame) | meaning |
|---|---|---|---|
| J1 | Z | (0, 0, j1_height) | base yaw |
| J2 | Y | (a1, 0, d1 − j1_height) | shoulder pitch |
| J3 | Y | (0, 0, a2) | elbow pitch |
| J4 | X | (j4_offset, 0, a3) | forearm roll |
| J5 | Y | (d4 − j4_offset, 0, 0) | wrist pitch → **wrist centre** |
| J6 | X | (j6_offset, 0, 0) | tool roll |
| TCP | – | (d6 − j6_offset, 0, 0) | between the finger pads |

Forward kinematics:

$$T_{0,TCP}(q)=\prod_{i=1}^{6}\Big(\mathrm{Trans}(o_i)\,\mathrm{Rot}(\hat a_i,q_i)\Big)\,\mathrm{Trans}(o_{tcp})$$

The axes of J4, J5 and J6 all pass through the J5 origin. That makes this a **spherical wrist**, so
the problem decouples (Pieper): position depends only on q1..q3, orientation is then solved by q4..q6.

## 2. Wrist centre

The tool approach direction is the TCP x-axis, $\hat x_7 = R_{target}\,e_x$, so

$$p_{wc}=p_{target}-d_6\,R_{target}\,e_x .$$

## 3. q1: base yaw (two branches)

The arm is planar after J1 because there is no lateral (Y) offset:

$$q_1=\operatorname{atan2}(p_{wc,y},p_{wc,x}) \qquad\text{or}\qquad q_1+\pi \;\;(\text{"back" branch}).$$

If $p_{wc}$ is on the J1 axis ($\rho = \sqrt{x^2+y^2}\approx 0$), q1 is arbitrary
(**shoulder singularity**); the solver keeps the current q1.

## 4. q2, q3: planar 2-link problem with an elbow offset

Rotate the wrist centre into the arm plane and subtract the shoulder:

$$r=\cos q_1\,p_{wc,x}+\sin q_1\,p_{wc,y}-a_1,\qquad s=p_{wc,z}-d_1 .$$

The forearm vector from J3 to the wrist centre is $(d_4,\,a_3)$ in the J3 frame. Replace it by
an equivalent straight link

$$L_3=\sqrt{d_4^2+a_3^2},\qquad \beta=\operatorname{atan2}(d_4,a_3).$$

Measure angles **from the vertical** (that is how +q rotates about Y here). With
$\gamma = q_3+\beta$ the angle between the upper arm and the equivalent forearm:

$$\begin{pmatrix}r\\s\end{pmatrix}=a_2\begin{pmatrix}\sin q_2\\ \cos q_2\end{pmatrix}+L_3\begin{pmatrix}\sin(q_2+\gamma)\\ \cos(q_2+\gamma)\end{pmatrix}$$

Law of cosines:

$$\cos\gamma=\frac{r^2+s^2-a_2^2-L_3^2}{2a_2L_3},\qquad \gamma=\pm\arccos(\cdot)\;\;(\text{elbow up / down})$$

If $|\cos\gamma|>1$ the target is out of reach for that branch. Then

$$q_2=\operatorname{atan2}(r,s)-\operatorname{atan2}(L_3\sin\gamma,\;a_2+L_3\cos\gamma),\qquad q_3=\gamma-\beta .$$

Check: at q = 0, γ = β, and the wrist centre is $(a_1+d_4,\,0,\,d_1+a_2+a_3)$ ✔.
**Elbow singularity:** $\sin\gamma = 0$ (arm fully stretched or folded).

## 5. q4, q5, q6: spherical wrist (X–Y–X Euler angles)

$$R_{0,3}=R_z(q_1)\,R_y(q_2+q_3),\qquad M=R_{0,3}^{\top}R_{target}=R_x(q_4)\,R_y(q_5)\,R_x(q_6)$$

Expanding the product:

$$M=\begin{pmatrix}c_5 & s_5s_6 & s_5c_6\\ s_4s_5 & \cdot & \cdot\\ -c_4s_5 & \cdot & \cdot\end{pmatrix}$$

so, with $\sigma=\pm1$ (wrist "no-flip" / "flip"):

$$q_5=\operatorname{atan2}\!\big(\sigma\sqrt{M_{01}^2+M_{02}^2},\;M_{00}\big),\quad
q_4=\operatorname{atan2}(\sigma M_{10},\,-\sigma M_{20}),\quad
q_6=\operatorname{atan2}(\sigma M_{01},\,\sigma M_{02}).$$

**Wrist singularity:** $s_5=0$, so J4 and J6 are collinear and only $q_4\pm q_6$ is defined. The solver
keeps the current q4 and puts the whole rotation into q6 (`test_wrist_singularity_handled`), so the
wrist never spins during teleoperation.

## 6. Choosing one of up to 8 solutions

2 (shoulder) × 2 (elbow) × 2 (wrist) = 8 candidates. Each is wrapped into the joint limits
(±2π shifts). Candidates are sorted by a weighted distance to the current configuration,
$\sum_i w_i|q_i-q_{ref,i}|$ with $w=(2,2,1.5,1,1,0.7)$ (big joints cost more to move). The first
one that passes the collision check (self, floor, shelf) is returned. Choosing the nearest branch
every control tick is what keeps streaming teleop and Cartesian lines free of elbow or wrist flips. The
Cartesian planner also rejects any step larger than 0.25 rad as a branch jump.

## 7. Results (auto-filled from `docs/results.json`)

* Position error ≤ {{ik.closed_form_position_error_max_m|.0e}} m, orientation error ≤ {{ik.closed_form_orientation_error_max_rad|.0e}} rad over {{ik.poses}} random poses
* On average {{ik.mean_solutions_within_limits|.1f}} of the 8 branches lie inside the joint limits
* {{ik.time_best_solution_us|.0f}} µs per solve in pure Python, {{ik.speedup_vs_numerical|.0f}}× faster than a generic damped-least-squares
  solver, which converged on only {{ik.numerical_dls_success_pct|.0f}} % of poses from a zero seed.
