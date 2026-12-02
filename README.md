# 6-DOF Robotic Arm: Closed-Form IK, Gesture Teleoperation and Camera-Guided Picking (ROS 2)

I designed and built the software stack for a 6-DOF arm with a spherical wrist and a parallel gripper,
starting from my own CAD model. The goal was a manipulator that picks a box off a shelf. I wrote the
kinematics, dynamics, motion planning, vision and control myself rather than relying on MoveIt or an
IK library, so that I understood each layer end to end.

The arm can be driven three ways:
- **Hand gestures** from a laptop webcam (MediaPipe hand tracking).
- **Interactive control** by dragging a 6-DOF marker in RViz.
- **Fully autonomous**: a simulated camera finds the box and the arm plans and executes the pick.

| Camera-guided pick & place | Gesture teleoperation (pinch = grip, fist = clutch) |
|---|---|
| ![pick](docs/media/pick_place.gif) | ![gesture](docs/media/gesture_teleop.gif) |

## Results

Every number below is measured by the analysis scripts and written into this README automatically, so it
always matches the code.

| What | Result |
|---|---|
| **Closed-form inverse kinematics** (derived by hand, 8 solution branches) | error ≤ 7e-16 m over 20000 poses, 128 µs per solve, 58× faster than a numerical solver |
| **Shoulder torque**: full dynamics vs back-of-envelope | 10.3 N·m vs 1.47 N·m (7× higher); the payload is only 26 % of the load |
| **Motor sizing** (Newton-Euler dynamics, safety factor 2) | J2 needs 21.0 N·m; adding a counterbalance spring brings it down to 6.8 N·m |
| **Box localisation** (simulated camera + OpenCV) | 100 % detected, mean error 2.0 mm, max 7.1 mm over 150 random scenes |
| **Autonomous pick & place** | 34/60 random boxes picked; 26 correctly rejected as out of reach; **0 failed attempts** |
| **Trajectories** | 19.3 s pick cycle, stays within joint velocity limits, every sample collision-checked |
| **Gesture smoothing** (One-Euro filter) | hand jitter cut from 3.6 to 1.5 mm with 167 ms lag (a plain moving average lags 467 ms) |
| **Testing** | 29 automated tests, including an end-to-end run of the real ROS nodes |

Full engineering write-up with plots: **[docs/ENGINEERING.md](docs/ENGINEERING.md)** · IK derivation: **[docs/IK_DERIVATION.md](docs/IK_DERIVATION.md)**

## What I built

**Kinematics.** Because the last three joint axes meet at one point, I split the problem into
positioning the wrist centre (joints 1–3) and orienting the tool (joints 4–6). That gives an exact,
closed-form solution with up to 8 configurations. I pick the one closest to the current pose and handle
the wrist and shoulder singularities explicitly.

**Dynamics and motor sizing.** I implemented recursive Newton-Euler dynamics to get the torque each
joint actually needs along real trajectories, not just static holding torque. Motor mass feeds back into
the load, so the sizing iterates until it converges. One finding: the quick "payload × reach" estimate
under-predicts shoulder torque by about 7×, because the
arm's own links and motors dominate. A counterbalance spring was the most effective fix.

**Motion planning.** Smooth minimum-jerk joint moves, straight-line Cartesian approaches into the shelf,
and a capsule-based collision checker that tests every trajectory sample against the shelf and the arm itself.

**Vision.** A simulated pinhole camera renders the scene, and an OpenCV detector finds the box using
colour plus two geometric cues, then converts it to a 3-D grasp pose.

**Gesture control.** MediaPipe tracks my hand on Windows and streams features over UDP to ROS. A
One-Euro filter removes jitter without adding noticeable lag, a fist acts as a clutch (like lifting a
mouse), and the pinch gripper uses hysteresis so it doesn't chatter.

**ROS 2 integration.** Custom `PickPlace` and `MoveToPose` actions, a task server that speaks the
standard `FollowJointTrajectory` interface (so it works with a fake driver, Gazebo or real hardware
unchanged), and RViz interactive markers.

## Architecture

```mermaid
flowchart LR
  subgraph WIN[Windows laptop]
    CAM[Webcam] --> MP[MediaPipe hand landmarks<br/>gesture_sender.py]
  end
  MP -- UDP JSON features --> GB[gesture_bridge<br/>GestureMapper + One-Euro]
  RVIZ[RViz interactive marker] --> TEL
  GB -- /arm6/target_pose<br/>/arm6/gripper_target --> TEL[teleop_node<br/>workspace limit · IK · collision<br/>singularity guard · vel limit]
  SC[scene_publisher<br/>shelf · boxes · simulated camera] -- image --> DET[box_detector<br/>HSV + 2 geometric cues]
  DET -- /arm6/detected_box --> TS[task_server<br/>PickPlace / MoveToPose actions<br/>planner: quintic + Cartesian + collision]
  TS -- FollowJointTrajectory --> DRV
  TEL -- joint_trajectory stream --> DRV[fake_arm_driver<br/>or ros2_control JTC in Gazebo]
  DRV -- /joint_states --> RSP[robot_state_publisher] --> RVIZ2[RViz]
  TS -- /arm6/attach --> SC
```

The core algorithms (`arm6_control/core`) are plain NumPy with no ROS dependency, so the same code runs
inside the ROS nodes, in a standalone Windows demo, and in the tests.

**Single source of truth.** All dimensions, limits and masses live in one file,
`arm6_description/config/arm_params.yaml`. The URDF, analysis plots, motor sizing, demo GIFs and the
numbers in this README are all regenerated from it with `python3 tools/regenerate_all.py`.

## Running it

Tested on Ubuntu 22.04 (WSL2) with ROS 2 Humble. Full setup steps: **[docs/SETUP.md](docs/SETUP.md)**.

```bash
# Linux / WSL2, after colcon build
ros2 launch arm6_control sim.launch.py                        # RViz: drag the TCP marker, the arm follows
ros2 run arm6_control pick_demo --trials 5 --randomize        # autonomous camera-guided pick & place
ros2 launch arm6_control sim.launch.py gesture:=true          # + webcam gestures from Windows
ros2 launch arm6_description display.launch.py                # URDF with joint sliders
```
```powershell
# Windows (no ROS needed)
python windows\standalone_demo.py                  # webcam gestures drive a 3-D arm
python windows\standalone_demo.py --task pick      # autonomous pick & place
python windows\gesture_sender.py --host <WSL-IP>   # stream gestures into ROS
```

### Gestures

| Gesture | Action |
|---|---|
| Open hand, move left/right/up/down | Tool follows |
| Hand closer to / further from camera | Reach in / out |
| Pinch thumb + index | Close gripper (release to open) |
| Rotate hand | Tool roll |
| Make a fist | **Clutch**: arm freezes so I can reposition my hand |
| Hand lost for 0.5 s | Arm holds position |

## Repository layout

```
ros2_ws/src/
  arm6_description/   URDF (generated), arm_params.yaml (single source of truth), RViz configs
  arm6_interfaces/    PickPlace.action, MoveToPose.action
  arm6_control/
    arm6_control/core/  kinematics · dynamics · trajectory · collision · pick_place · vision · gesture · teleop
    arm6_control/*.py   ROS 2 nodes: fake_arm_driver, task_server, teleop_node, gesture_bridge,
                        scene_publisher, box_detector, pick_demo
    launch/             sim.launch.py (lightweight), gazebo.launch.py
    test/               29 tests, including an end-to-end run of the real nodes
windows/              gesture_sender.py, standalone_demo.py, hand_tracker.py
analysis/             workspace, IK benchmark, torque sizing, task evaluation -> docs/figures
tools/                generate_urdf.py, regenerate_all.py, build_docs.py
docs/                 ENGINEERING.md, IK_DERIVATION.md, SETUP.md, figures/, media/
```

## Current limitations and next steps

- Link dimensions and masses are taken from my CAD model as approximations; exact measured values will be
  dropped into `arm_params.yaml` and everything regenerates.
- Grasping is simulated as a rigid attach ("magic grasp"), without contact physics.
- The detector assumes boxes are axis-aligned on the shelf.
- Gazebo + ros2_control launch files are included but still being brought up.
- Next: Gazebo validation, then hardware with the sized motors, and integrating the arm onto my
  holonomic mobile base.

More detail: [ENGINEERING.md §8](docs/ENGINEERING.md#8-honest-limitations).

## Author

**Jintumoni Mahanta**, MIT License.