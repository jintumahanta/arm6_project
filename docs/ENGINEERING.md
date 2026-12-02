# arm6: engineering analysis

> Auto-generated from `docs/results.json` by `tools/build_docs.py`; regenerate with
> `python3 tools/regenerate_all.py`. Dimension source: **estimated_from_render**.

## 1. Arm design

![layout](figures/arm_layout.png)

| parameter | value | how it was chosen |
|---|---|---|
| d1 (floor → shoulder) | 155 mm | turntable + shoulder bracket height |
| a1 (shoulder forward offset) | 30 mm | offset bracket visible in the CAD render |
| a2 (upper arm) | 220 mm | scale anchor for the render; puts the lower shelf in the high-manipulability zone |
| a3 (elbow offset) | 35 mm | elbow housing above the J3 axis |
| d4 (elbow → wrist centre) | 200 mm | forearm |
| d6 (wrist centre → TCP) | 120 mm | wrist + flange + gripper to the pad centre |
| reach (J2 → wrist centre / TCP) | 423 / 543 mm | |
| moving link mass (no motors) | 2.65 kg | aluminium links (estimate) |
| design payload | 0.5 kg | from the project brief |

Joint limits (deg) and speed limits (deg/s):

| joint | lower | upper | v max |
|---|---|---|---|
| J1 | -170 | 170 | 90 |
| J2 | -90 | 110 | 90 |
| J3 | -170 | 80 | 120 |
| J4 | -180 | 180 | 180 |
| J5 | -120 | 120 | 180 |
| J6 | -180 | 180 | 240 |

## 2. Workspace

![workspace](figures/workspace.png)

* 60000 random joint configurations, 83% free of self/floor collision.
* Maximum radial TCP reach 0.572 m.
* With the tool **horizontal** (what shelf picking needs), the TCP reaches x = 0.57 m on the
  lower shelf: only **0.17 m into a 0.30 m deep shelf**. Boxes further back need the base to move
  closer; the planner says by how much (section 6).
* The target box sits in the brightest (highest-manipulability) part of the map: the link
  lengths were chosen so the main task happens far from singularities.

## 3. Inverse kinematics

Own closed-form derivation: [IK_DERIVATION.md](IK_DERIVATION.md).

![ik](figures/ik_benchmark.png)

| metric | value |
|---|---|
| poses tested | 20000 |
| max position / orientation error | 7.1e-16 m / 1.6e-13 rad |
| original configuration recovered | 100.0 % |
| solutions per pose inside limits (mean) | 4.6 of 8 |
| time per best-solution solve (Python) | 128 µs |
| generic numerical DLS: success / time | 91 % / 7408 µs |
| speed-up vs numerical | 58× |

## 4. Torque analysis and motor sizing (the mechanical part)

Method:
1. **Static worst case:** gravity torque over 15,000 random collision-free configurations, 0.5 kg payload.
2. **Dynamic:** recursive Newton–Euler inverse dynamics along the full pick & place trajectory, plus 25
   full-speed joint moves between random configurations. RNEA is checked three ways in the tests:
   gravity = gradient of potential energy, mass matrix symmetric positive-definite, power balance
   dE/dt = q̇ᵀτ.
3. **Required** = safety factor 2.0 (set in `arm_params.yaml`) × max(static, dynamic).
4. **Motor masses feed back into the link masses** and the sizing is repeated until the selection stops
   changing. The J3 motor (inside the elbow housing, behind the axis, as in the render) is a
   large load for J2.

![torque](figures/torque_analysis.png)

| iteration | J2 required [N m] | J3 required [N m] | motor mass this selection puts on the arm [kg] |
|---|---|---|---|
| 0 (no motors) | 15.28 | 6.74 | 1.51 |
| 1 (with motors) | 21.02 | 6.55 | 1.51 → converged |

| joint | static max | pick&place peak | full-speed peak | **required (×SF)** | selected actuator | ratio | output speed |
|---|---|---|---|---|---|---|---|
| J1 | 0.00 | 0.39 | 0.83 | **1.66** | Hobby/smart serial servo, 20-35 kg cm class (geared) | 1 | 300°/s |
| J2 | 10.43 | 8.86 | 10.51 | **21.02** | NEMA23 stepper (1.26 N m hold, ~50% usable) + planetary | 50 | **60°/s (below the 90°/s spec)** |
| J3 | 2.95 | 2.91 | 3.27 | **6.55** | NEMA23 stepper (1.26 N m hold, ~50% usable) + planetary | 15 | 200°/s |
| J4 | 0.80 | 0.09 | 0.74 | **1.61** | Hobby/smart serial servo, 20-35 kg cm class (geared) | 1 | 300°/s |
| J5 | 0.81 | 0.85 | 0.86 | **1.73** | Hobby/smart serial servo, 20-35 kg cm class (geared) | 1 | 300°/s |
| J6 | 0.00 | 0.00 | 0.00 | **0.00** | Hobby/smart serial servo, 20-35 kg cm class (geared) | 1 | 300°/s |

All torques in N m. Actuator classes are generic, derated datasheet-typical values (stepper usable
torque ≈ 50% of holding torque, gearbox efficiency 0.70–0.75), not vendor claims.

### Findings (for the current parameters; they regenerate with the numbers)

1. **The "0.5 kg at 0.3 m = 1.47 N m" estimate is far too low.** With the arm
   stretched horizontally, the shoulder holds **10.3 N m**
   (links 4.6 + payload + motors). The payload is only
   **26 %** of it; the arm's own weight dominates.
2. **J2 sets the whole design.** After the motor-mass iteration it needs 21.0 N m. The only option
   in the list that delivers that is a NEMA23 with a 50:1 reduction, which caps J2 at
   60°/s, below the 90°/s spec.
3. **Fix: a counterbalance spring at J2** cancelling the arm's own gravity torque. The requirement drops to
   **6.8 N m**, and a NEMA23 with 15:1 then reaches
   200°/s, inside spec. This is why industrial arms of this shape carry a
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
* Whole task: 19.3 s, TCP path 1.72 m, peak use of velocity limits
  100% and acceleration limits 99%, positions always inside limits.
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
* 150 random scenes (random target and distractor positions, noise 2–8):
  **100 % detected, mean error 2.0 mm, 95th percentile 5.8 mm,
  max 7.1 mm**, 1.5 ms per frame.
* Bug found by this evaluation: the first renderer (painter's algorithm) drew the shelf board over boxes
  sitting deep on it, which produced errors up to 364 mm. It was replaced by a per-pixel z-buffer. The
  occlusion case is now a regression test.

![pick](figures/pick_success.png)

Over 60 random box positions across the whole shelf front: **34 picked and placed,
26 rejected before moving as out of reach, 0 failures**
(100 % of attempted picks succeed). The shaded region is the computed
straight-approach reach envelope. A rejection gives the exact reason and how far the base would need to
move closer (e.g. *"box at [0.595, -0.047, 0.13] is outside the arm's straight-approach reach envelope; base must move 2 cm closer"*). Cycle time 20.0 s on average; planning
1.3 s.

## 7. Gesture teleoperation

![gesture](figures/gesture_filter.png)

| signal | jitter at rest | lag to 90 % of a 10 cm step |
|---|---|---|
| raw MediaPipe-like hand signal | 3.6 mm | 0 |
| simple EMA (α = 0.15) | 1.3 mm | 467 ms |
| **One-Euro filter (used)** | **1.5 mm** | **167 ms** |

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
  58× faster than a numerical solver and exact to 7e-16 m."
* "My first torque estimate was wrong by 7×. The full RNEA analysis showed the arm's own weight
  dominates, and including the motor masses raised the shoulder requirement by another
  38 %. A counterbalance spring brings it back into spec."
* "My vision evaluation caught a rendering bug with 364 mm errors; I fixed the root cause (z-buffer) and
  made the detector robust to occlusion with a second geometric cue."
* "The task server only talks to standard FollowJointTrajectory, so the same code drives my
  lightweight simulator, Gazebo/ros2_control or real hardware."
* "Every number in the README is regenerated from one YAML file by a script, and 29 automated tests
  include an end-to-end run of the actual ROS nodes."
