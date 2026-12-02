# Setup on your laptop

Target: **Windows + WSL2 Ubuntu 22.04 + ROS 2 Humble** (the same stack as project 1).
The ROS simulation uses about 300 MB of RAM (no Gazebo needed), which suits a 4.8 GB WSL.

Two copies of the folder are simplest:
* **WSL copy** (`~/arm6_project`): builds and runs ROS 2.
* **Windows copy** (`C:\Users\<you>\arm6_project`): runs the webcam scripts (WSL cannot see the webcam).

---

## 1. Put the project in place (2 min)

Extract `arm6_project.zip` to `C:\Users\<you>\arm6_project`, then in the **Ubuntu (WSL)** terminal:

```bash
cp -r /mnt/c/Users/<you>/arm6_project ~/arm6_project
```

## 2. Install the ROS dependencies in WSL (5 min)

```bash
sudo apt update
sudo apt install -y python3-colcon-common-extensions python3-opencv python3-yaml python3-lxml python3-pytest \
  ros-humble-robot-state-publisher ros-humble-joint-state-publisher-gui ros-humble-rviz2 \
  ros-humble-control-msgs ros-humble-interactive-markers ros-humble-tf2-ros
```

## 3. Build and test (3 min)

```bash
cd ~/arm6_project/ros2_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash
python3 -m pytest src/arm6_control/test -q        # expect: 29 passed
```

Tip: add `source ~/arm6_project/ros2_ws/install/setup.bash` to `~/.bashrc`.

## 4. Run the demos

**Terminal 1: simulation + RViz**
```bash
ros2 launch arm6_control sim.launch.py
```
RViz shows the arm, the shelf with a red and a blue box, the drop tray and the camera image with the
detection box. **Drag the arrows/rings of the "TCP goal" marker** and the arm follows through the IK
(the green sphere turns orange when clamped and red when unreachable).

**Terminal 2: autonomous pick & place**
```bash
ros2 run arm6_control pick_demo                       # one pick of the red box
ros2 run arm6_control pick_demo --trials 5 --randomize  # 5 random positions + results table
```

Other useful commands:
```bash
ros2 launch arm6_description display.launch.py       # URDF only, joint sliders
ros2 service call /arm6/randomize_box std_srvs/srv/Trigger
ros2 service call /arm6/reset_scene std_srvs/srv/Trigger
ros2 action send_goal /arm6/move_to_pose arm6_interfaces/action/MoveToPose \
  "{target: {position: {x: 0.32, y: 0.1, z: 0.25}, orientation: {w: 1.0}}, cartesian: true}"
```

## 5. Webcam gestures

**Windows, once:** install Python **3.11 or 3.12** from python.org (MediaPipe has no wheels for some
newer versions), then in PowerShell:

```powershell
cd C:\Users\<you>\arm6_project
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r windows\requirements.txt
python windows\standalone_demo.py          # test: webcam + 3-D arm, no ROS. Press q to quit.
```
The first run downloads the MediaPipe hand model (7.5 MB) into `windows\models\`.
No webcam? Use `python windows\standalone_demo.py --input mouse`.

**Gestures into ROS:**
1. WSL: `hostname -I` and note the first IP (for example `172.25.112.5`).
2. WSL: `ros2 launch arm6_control sim.launch.py gesture:=true`
3. Windows: `python windows\gesture_sender.py --host 172.25.112.5`

The `gesture_bridge` log prints `gesture packets/s: ~30` once data arrives. Open hand = move,
pinch = grip, fist = clutch.
(On Windows 11 with WSL *mirrored networking* you can use `--host 127.0.0.1`.)

## 6. Record your demo video

* The standalone demo can record itself: `python windows\standalone_demo.py --record demo.mp4`
* For RViz use **OBS Studio** (Window Capture of the RViz window). Windows Game Bar often cannot
  capture WSLg windows.

## 7. Put it on GitHub

The folder is already a git repository with one commit:
```bash
cd ~/arm6_project
git remote add origin https://github.com/<you>/arm6.git
git push -u origin main
```

## 8. When you have the STEP dimensions

Edit `ros2_ws/src/arm6_description/config/arm_params.yaml` (the README lists what to measure), then:
```bash
cd ~/arm6_project
pip install matplotlib pillow      # only needed for regenerating plots/GIFs (or: sudo apt install python3-matplotlib python3-pil)
python3 tools/regenerate_all.py    # URDF, plots, torque sizing, GIFs, README numbers, tests
cd ros2_ws && colcon build --symlink-install
```
Or attach the STEP files in the chat and I'll do it.

## Optional: Gazebo (Level 3)

```bash
sudo apt install -y ros-humble-ros-gz ros-humble-ign-ros2-control ros-humble-ros2-controllers
ros2 launch arm6_control gazebo.launch.py
ros2 run arm6_control pick_demo --no-detection
```
Needs about 1.5 GB more RAM. Close other programs first.

## Troubleshooting

| symptom | fix |
|---|---|
| RViz window black or very slow | `export LIBGL_ALWAYS_SOFTWARE=1` before launching |
| no "TCP goal" marker | `sudo apt install ros-humble-interactive-markers`, then relaunch |
| `pick_demo`: "no fresh box detection" | wait ~2 s after launch; check that the camera panel shows the red box |
| `pip install mediapipe` fails | use Python 3.11 or 3.12 |
| gesture packets/s = 0 | wrong IP: re-check `hostname -I`; allow Python through the Windows firewall if asked |
| "box ... outside the reach envelope" | expected for boxes too deep in the shelf; the message says how far the base must move |
