# VIO test: full run guide (OpenVINS + Gazebo)

You launch everything yourself. Two containers are used, each from its own terminal:

| Container | What runs in it | How you get in |
|---|---|---|
| **ROS sandbox** (existing, `ros_jazzy_sandbox`) | Gazebo, `rl_nav_controller`, floor spawn, `ros2 topic` checks | `apptainer shell --nv --bind /tmp/.X11-unix:/tmp/.X11-unix --bind $HOME:$HOME $ROS_SANDBOX`, then `source /opt/ros/jazzy/setup.bash && source ~/sru_ws/install/setup.bash` |
| **OpenVINS** (new, `openvins_jazzy_sandbox`) | OpenVINS only | not entered by hand: run `scripts/run_openvins.sh` from a **plain host terminal** |

Both share the host network, so they see each other's ROS topics.

## What to know before starting

- **Check for stray Gazebo servers before every session.** A leftover server on 2026-10-27 silently received all my `create` and `gz model` commands, because both servers used the same world name:
  ```bash
  ps -eo pid,ppid,etime,%cpu,cmd | grep -E "gz sim server|gz sim gui" | grep -v grep
  ```
  Expect exactly one `server` and one `gui`, started within a second of each other. An extra server with PPID 1 is an orphan; stop it (`kill <pid>`) before going on.

## Step by step

**Terminal 1: Gazebo (sandbox)**
```bash
ros2 launch scout_description scout_gazebo.launch.py
```
Wait for the window and the robot.

**Terminal 2: sanity checks (sandbox)**
```bash
gz model --list                        # must show ISAACLAB_TRAIN and scout_mini
ros2 topic echo --once /zed/left/camera_info --field k   # expect fx = 235.235
```

**Terminal 2: spawn the textured floor (sandbox)**
```bash
ros2 run ros_gz_sim create -file deployment/vio_openvins/world/vio_floor.sdf -name vio_floor
gz model --list                        # now also shows vio_floor
```
Check that the cameras see the pattern: `ros2 run rqt_image_view rqt_image_view /zed/left/image_raw` (frames are slow on CPU rendering; wait a few seconds). You should see the patterned floor in the lower half of the image. If the floor is still plain grey, stop and send me a screenshot; the likely cause is the floor height (2 mm above the real floor) or the texture path.

**Terminal 3: OpenVINS (host, not the sandbox)**
```bash
bash deployment/vio_openvins/scripts/run_openvins.sh
```
Expected: it subscribes to `/zed/imu`, `/zed/left/image_raw`, `/zed/right/image_raw`. While the robot stands still it prints `[init]: not enough feats ...` or `no accel jerk detected`; that's normal. If `not enough feats` persists while the robot is **moving** on the textured floor, the world still lacks visible features.

**Terminal 4: move the robot (sandbox).** OpenVINS only initialises once the robot moves. Simplest is keyboard teleop (remapped onto the topic Gazebo listens to):
```bash
ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -r cmd_vel:=/path_manager/path_manager_ros/nav_vel
```
Drive gently forward and turn a little, inside the textured area (y below 5 m; near the spawn is fine). Do not run `rl_nav_controller` at the same time; both write to the same command topic.

**Terminal 5: record and compare VIO with ground truth (sandbox).** Start it just before you drive; it records both on simulation time and prints the error when it finishes (or when you press Ctrl+C):
```bash
bash deployment/vio_openvins/scripts/sb.sh 'python3 deployment/vio_openvins/scripts/compare_vio_gt.py --sim-seconds 40'
```
It reports ATE RMSE, final error, error as a percent of distance travelled, fitted scale, and yaw drift, and saves the raw data to `results/run_<time>/`.

**Clean controlled run (do this after any divergence):**
1. Ctrl+C OpenVINS (terminal 4).
2. Put the robot back at the start: `bash deployment/vio_openvins/scripts/reset_robot.sh`
3. Start OpenVINS again (terminal 4) and leave the robot still until it says it initialised.
4. Start the compare script (terminal 5).
5. Drive slowly forward about 3 m and back, **staying in the textured area: y below 4 m**, then stop. Don't go north.

## Known open items
- IMU noise is off in the simulation, and OpenVINS uses placeholder noise values. Replace both with the real ZED2 numbers (run the ZED SDK snippet on the robot).
- `init_imu_thresh` (0.5) may need tuning; ground robots accelerate gently.
- Texture only covers y < 5 m. The world has depressions beyond that.

## Files
`config/sim_zed2/` (OpenVINS config), `world/` (floor generator and model), `scripts/run_openvins.sh`, `container/` (recipe + build logs), `README.md` (checklist).
