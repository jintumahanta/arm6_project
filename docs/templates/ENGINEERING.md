# arm6: engineering analysis

> Auto-generated from `docs/results.json` by `tools/build_docs.py`; regenerate with
> `python3 tools/regenerate_all.py`. Dimension source: **{{design.dimension_source}}**.

## 1. Arm design

![layout](figures/arm_layout.png)

| parameter | value | how it was chosen |
|---|---|---|
| d1 (floor → shoulder) | {{design.dims_mm.d1|.0f}} mm | turntable + shoulder bracket height |
| a1 (shoulder forward offset) | {{design.dims_mm.a1|.0f}} mm | offset bracket visible in the CAD render |
| a2 (upper arm) | {{design.dims_mm.a2|.0f}} mm | scale anchor for the render; puts the lower shelf in the high-manipulability zone |
| a3 (elbow offset) | {{design.dims_mm.a3|.0f}} mm | elbow housing above the J3 axis |
| d4 (elbow → wrist centre) | {{design.dims_mm.d4|.0f}} mm | forearm |
| d6 (wrist centre → TCP) | {{design.dims_mm.d6|.0f}} mm | wrist + flange + gripper to the pad centre |
| reach (J2 → wrist centre / TCP) | {{design.max_wrist_reach_from_J2_mm|.0f}} / {{design.max_tcp_reach_from_J2_mm|.0f}} mm | |
| moving link mass (no motors) | {{design.total_moving_mass_kg|.2f}} kg | aluminium links (estimate) |
| design payload | 0.5 kg | from the project brief |

Joint limits (deg) and speed limits (deg/s):

| joint | lower | upper | v max |
|---|---|---|---|
| J1 | {{design.joint_limits_deg.0.1}} | {{design.joint_limits_deg.0.2}} | {{design.joint_limits_deg.0.3}} |
| J2 | {{design.joint_limits_deg.1.1}} | {{design.joint_limits_deg.1.2}} | {{design.joint_limits_deg.1.3}} |
| J3 | {{design.joint_limits_deg.2.1}} | {{design.joint_limits_deg.2.2}} | {{design.joint_limits_deg.2.3}} |
| J4 | {{design.joint_limits_deg.3.1}} | {{design.joint_limits_deg.3.2}} | {{design.joint_limits_deg.3.3}} |
| J5 | {{design.joint_limits_deg.4.1}} | {{design.joint_limits_deg.4.2}} | {{design.joint_limits_deg.4.3}} |
| J6 | {{design.joint_limits_deg.5.1}} | {{design.joint_limits_deg.5.2}} | {{design.joint_limits_deg.5.3}} |

## 2. Workspace

![workspace](figures/workspace.png)

* {{workspace.samples}} random joint configurations, {{workspace.collision_free_fraction|.0%}} free of self/floor collision.
* Maximum radial TCP reach {{workspace.max_radial_reach_m|.3f}} m.
* With the tool **horizontal** (what shelf picking needs), the TCP reaches x = {{workspace.horizontal_approach_max_x_at_shelf_levels_m.lower_shelf|.2f}} m on the
  lower shelf: only **{{workspace.shelf_depth_reachable_lower_level_m|.2f}} m into a 0.30 m deep shelf**. Boxes further back need the base to move
  closer; the planner says by how much (section 6).
* The target box sits in the brightest (highest-manipulability) part of the map: the link
  lengths were chosen so the main task happens far from singularities.

## 3. Inverse kinematics

Own closed-form derivation: [IK_DERIVATION.md](IK_DERIVATION.md).

![ik](figures/ik_benchmark.png)

| metric | value |
|---|---|
| poses tested | {{ik.poses}} |
| max position / orientation error | {{ik.closed_form_position_error_max_m|.1e}} m / {{ik.closed_form_orientation_error_max_rad|.1e}} rad |
| original configuration recovered | {{ik.original_configuration_recovered_pct|.1f}} % |
| solutions per pose inside limits (mean) | {{ik.mean_solutions_within_limits|.1f}} of 8 |
| time per best-solution solve (Python) | {{ik.time_best_solution_us|.0f}} µs |
| generic numerical DLS: success / time | {{ik.numerical_dls_success_pct|.0f}} % / {{ik.numerical_dls_time_us|.0f}} µs |
| speed-up vs numerical | {{ik.speedup_vs_numerical|.0f}}× |

## 4. Torque analysis and motor sizing (the mechanical part)

Method:
1. **Static worst case:** gravity torque over 15,000 random collision-free configurations, 0.5 kg payload.
2. **Dynamic:** recursive Newton–Euler inverse dynamics along the full pick & place trajectory, plus 25
   full-speed joint moves between random configurations. RNEA is checked three ways in the tests:
   gravity = gradient of potential energy, mass matrix symmetric positive-definite, power balance
   dE/dt = q̇ᵀτ.
3. **Required** = safety factor {{torque.safety_factor|.1f}} (set in `arm_params.yaml`) × max(static, dynamic).
4. **Motor masses feed back into the link masses** and the sizing is repeated until the selection stops
   changing. The J3 motor (inside the elbow housing, behind the axis, as in the render) is a
   large load for J2.

![torque](figures/torque_analysis.png)

| iteration | J2 required [N m] | J3 required [N m] | motor mass this selection puts on the arm [kg] |
|---|---|---|---|
| 0 (no motors) | {{torque.iterations.0.J2_required_Nm|.2f}} | {{torque.iterations.0.J3_required_Nm|.2f}} | {{torque.iterations.0.moving_motor_mass_kg|.2f}} |
| 1 (with motors) | {{torque.iterations.1.J2_required_Nm|.2f}} | {{torque.iterations.1.J3_required_Nm|.2f}} | {{torque.iterations.1.moving_motor_mass_kg|.2f}} → converged |

| joint | static max | pick&place peak | full-speed peak | **required (×SF)** | selected actuator | ratio | output speed |
|---|---|---|---|---|---|---|---|
| J1 | {{torque.joints.0.static_max_Nm|.2f}} | {{torque.joints.0.pickplace_peak_Nm|.2f}} | {{torque.joints.0.aggressive_peak_Nm|.2f}} | **{{torque.joints.0.required_with_SF_Nm|.2f}}** | {{torque.joints.0.actuator}} | {{torque.joints.0.ratio}} | {{torque.joints.0.speed_note}} |
| J2 | {{torque.joints.1.static_max_Nm|.2f}} | {{torque.joints.1.pickplace_peak_Nm|.2f}} | {{torque.joints.1.aggressive_peak_Nm|.2f}} | **{{torque.joints.1.required_with_SF_Nm|.2f}}** | {{torque.joints.1.actuator}} | {{torque.joints.1.ratio}} | {{torque.joints.1.speed_note}} |
| J3 | {{torque.joints.2.static_max_Nm|.2f}} | {{torque.joints.2.pickplace_peak_Nm|.2f}} | {{torque.joints.2.aggressive_peak_Nm|.2f}} | **{{torque.joints.2.required_with_SF_Nm|.2f}}** | {{torque.joints.2.actuator}} | {{torque.joints.2.ratio}} | {{torque.joints.2.speed_note}} |
| J4 | {{torque.joints.3.static_max_Nm|.2f}} | {{torque.joints.3.pickplace_peak_Nm|.2f}} | {{torque.joints.3.aggressive_peak_Nm|.2f}} | **{{torque.joints.3.required_with_SF_Nm|.2f}}** | {{torque.joints.3.actuator}} | {{torque.joints.3.ratio}} | {{torque.joints.3.speed_note}} |
| J5 | {{torque.joints.4.static_max_Nm|.2f}} | {{torque.joints.4.pickplace_peak_Nm|.2f}} | {{torque.joints.4.aggressive_peak_Nm|.2f}} | **{{torque.joints.4.required_with_SF_Nm|.2f}}** | {{torque.joints.4.actuator}} | {{torque.joints.4.ratio}} | {{torque.joints.4.speed_note}} |
| J6 | {{torque.joints.5.static_max_Nm|.2f}} | {{torque.joints.5.pickplace_peak_Nm|.2f}} | {{torque.joints.5.aggressive_peak_Nm|.2f}} | **{{torque.joints.5.required_with_SF_Nm|.2f}}** | {{torque.joints.5.actuator}} | {{torque.joints.5.ratio}} | {{torque.joints.5.speed_note}} |

All torques in N m. Actuator classes are generic, derated datasheet-typical values (stepper usable
torque ≈ 50% of holding torque, gearbox efficiency 0.70–0.75), not vendor claims.

### Findings (for the current parameters; they regenerate with the numbers)

1. **The "0.5 kg at 0.3 m = {{torque.quick_check_0p5kg_at_0p3m_Nm|.2f}} N m" estimate is far too low.** With the arm
   stretched horizontally, the shoulder holds **{{torque.stretched_J2_gravity_Nm.links_payload_motors|.1f}} N m**
   (links {{torque.stretched_J2_gravity_Nm.links_only|.1f}} + payload + motors). The payload is only
   **{{torque.stretched_J2_gravity_Nm.payload_share_pct|.0f}} %** of it; the arm's own weight dominates.
2. **J2 sets the whole design.** After the motor-mass iteration it needs {{torque.joints.1.required_with_SF_Nm|.1f}} N m. The only option
   in the list that delivers that is a NEMA23 with a {{torque.joints.1.ratio}}:1 reduction, which caps J2 at
   {{torque.joints.1.output_speed_deg_s|.0f}}°/s, below the 90°/s spec.
3. **Fix: a counterbalance spring at J2** cancelling the arm's own gravity torque. The requirement drops to
   **{{torque.counterbalance_J2.required_with_SF_Nm|.1f}} N m**, and a NEMA23 with {{torque.counterbalance_J2.ratio}}:1 then reaches
   {{torque.counterbalance_J2.output_speed_deg_s|.0f}}°/s, inside spec. This is why industrial arms of this shape carry a
   spring or counterweight on the shoulder.
4. The J3 motor sitting **behind** the elbow axis (as in the CAD render) partly counterbalances J3.
5. J1 sees almost no torque (vertical axis), but it carries the arm's tipping moment: use a
   slewing/turntable bearing so the J1 actuator only provides rotation torque.
6. J3's margin is thin (~1.0 after SF 2). If real link masses from CAD come out higher, J3 moves to the
   next ratio; the tool flags that automatically.

## 5. Trajectories

![trajectory](figures/trajectory.png)

* Joint moves: synchronised quintic (minimum-jerk) profiles. The duration is the smallest T for which
  every joint respects v_max (peak 15/8·Δq/T) and a_max (peak 5.77·Δq/T²).
* Cartesian approach, lift, retreat and lower: straight TCP lines + SLERP, solved point by point with the
  closed-form IK and branch-continuity, then time-stretched until all joint limits hold.
* Whole task: {{trajectory.duration_s|.1f}} s, TCP path {{trajectory.tcp_path_length_m|.2f}} m, peak use of velocity limits
  {{trajectory.vel_util|.0%}} and acceleration limits {{trajectory.acc_util|.0%}}, positions always inside limits.
* Every sample is collision-checked (self, floor, shelf boards, side posts, tray, other boxes, and the
  carried box as an extra sphere).

## 6. Camera-guided picking

![camera](media/pick_place.camera.png)

![vision](figures/vision_eval.png)

* Simulated 640×480 pinhole camera on a mast (z-buffered rendering, shading, blur, sensor noise).
* Detector: HSV threshold, then the largest contour, then **two geometric cues**: the front-bottom edge
  lies on the shelf plane, and the back-top edge lies on the box-top plane. Back-projecting each onto
  each shelf level gives four hypotheses; the one whose implied edge length matches the known box
  size wins. That makes it robust when another box hides one edge.
* {{vision.scenes}} random scenes (random target and distractor positions, noise 2–8):
  **{{vision.detected_pct|.0f}} % detected, mean error {{vision.mean_error_mm|.1f}} mm, 95th percentile {{vision.p95_error_mm|.1f}} mm,
  max {{vision.max_error_mm|.1f}} mm**, {{vision.detect_time_ms|.1f}} ms per frame.
* Bug found by this evaluation: the first renderer (painter's algorithm) drew the shelf board over boxes
  sitting deep on it, which produced errors up to 364 mm. It was replaced by a per-pixel z-buffer. The
  occlusion case is now a regression test.

![pick](figures/pick_success.png)

Over {{pick.trials}} random box positions across the whole shelf front: **{{pick.success}} picked and placed,
{{pick.rejected_out_of_reach}} rejected before moving as out of reach, {{pick.failed_other}} failures**
({{pick.success_of_attempted_pct|.0f}} % of attempted picks succeed). The shaded region is the computed
straight-approach reach envelope. A rejection gives the exact reason and how far the base would need to
move closer (e.g. *"{{pick.failures.0}}"*). Cycle time {{pick.cycle_time_s_mean|.1f}} s on average; planning
{{pick.planning_time_s_mean|.1f}} s.

## 7. Gesture teleoperation

![gesture](figures/gesture_filter.png)

| signal | jitter at rest | lag to 90 % of a 10 cm step |
|---|---|---|
| raw MediaPipe-like hand signal | {{gesture.jitter_raw_mm|.1f}} mm | 0 |
| simple EMA (α = 0.15) | {{gesture.jitter_ema_mm|.1f}} mm | {{gesture.lag_90pct_ema_ms|.0f}} ms |
| **One-Euro filter (used)** | **{{gesture.jitter_one_euro_mm|.1f}} mm** | **{{gesture.lag_90pct_one_euro_ms|.0f}} ms** |

The One-Euro filter matches the EMA's smoothing at rest with about a third of the lag, because its cutoff
rises with hand speed. Safety layers between the hand and the motors, in order: workspace box and
reach sphere, target speed cap, closed-form IK with nearest branch, collision check, singularity
slow-down/hold, per-joint velocity limit, fist = clutch, and hold on hand loss.

## 8. Honest limitations

* **Dimensions are estimated from the render** until the STEP values are entered (see the README). All
  numbers above regenerate automatically.
* Link masses and inertias are estimates (simple shapes); CAD mass properties would replace them.
* **Magic grasp:** the box is rigidly attached when the gripper closes. Friction, slip and contact forces
  are not simulated.
* The detector assumes axis-aligned boxes (no yaw estimate) on known shelf planes and a calibrated camera.
* Collision geometry is capsules/spheres (conservative, fast); no swept-volume check between samples
  (the samples are 10 ms apart).
* Gazebo (Level 3) bring-up files are provided but could not be run in the build environment; the
  lightweight simulator is the verified path.

## 9. Interview talking points

* "I derived the IK myself: spherical wrist, Pieper decoupling, 8 branches, singularity handling. It's
  {{ik.speedup_vs_numerical|.0f}}× faster than a numerical solver and exact to {{ik.closed_form_position_error_max_m|.0e}} m."
* "My first torque estimate was wrong by {{torque.quick_check_underestimate_factor|.0f}}×. The full RNEA analysis showed the arm's own weight
  dominates, and including the motor masses raised the shoulder requirement by another
  {{torque.motor_mass_increase_J2_pct|.0f}} %. A counterbalance spring brings it back into spec."
* "My vision evaluation caught a rendering bug with 364 mm errors; I fixed the root cause (z-buffer) and
  made the detector robust to occlusion with a second geometric cue."
* "The task server only talks to standard FollowJointTrajectory, so the same code drives my
  lightweight simulator, Gazebo/ros2_control or real hardware."
* "Every number in the README is regenerated from one YAML file by a script, and 29 automated tests
  include an end-to-end run of the actual ROS nodes."
