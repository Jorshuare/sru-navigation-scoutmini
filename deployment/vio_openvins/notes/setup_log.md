# VIO test with OpenVINS (paper revision, REVISION_TODO.md item 4.3)

**STATUS 2026-11-03: RESUMED, WORKING in the warehouse.** Closed loop (controller driving on VIO) over a 66 m, 6-goal tour: VIO final error 0.61 m (0.9 %), heading 2.8 deg max; wheel odometry 18 m. Details: `../deployment_adaptation/logs/vio_warehouse_2026-11-03/README.md`. One-terminal session from the HOST: `bash ../deployment_adaptation/gz_vio_session.sh --world warehouse --log`. The 2026-10-28 failure was the featureless grey world plus OpenVINS publishing nothing until the robot moves (handled by `deployment_adaptation/vio_to_odom.py`).

(2026-10-28, kept for history) **STATUS: PAUSED 2026-10-28.** Everything is kept and works up to the point where the VIO diverged in the first real run (it had drifted 80 m while the robot sat still, probably after leaving the textured floor). Resume with `RUN_GUIDE.md`, starting with its clean controlled run. While paused, remove or switch off the stereo cameras and IMU for Gazebo benchmarks: they slow the simulator to about 0.2x real time.

Goal: replace Gazebo ground-truth pose with visual-inertial odometry (stereo + IMU) as the pose source for `rl_nav_controller`, and measure how navigation changes. This is a dry run for the real robot, which uses the ZED2's own VIO. The ZED SDK can't run in Gazebo, so OpenVINS stands in for it.

Ground rules: the ROS workspace (`~/sru_ws`) and the existing `ros_jazzy_sandbox` container are not modified. OpenVINS runs in its own Apptainer container. Robot-description changes are staged in `../gazebo_scout_mini_adaptation/` first, with backups in its `original_backup/`.

## Layout

| Folder | Contents |
|---|---|
| `container/` | `openvins_jazzy.def` (container recipe) and build logs |
| `config/` | OpenVINS config for the simulated ZED2 (estimator, IMU, camera–IMU) |
| `world/` | Texture generation and the textured-floor model (VIO needs visual features; the world is plain grey) |
| `scripts/` | Launch helpers and evaluation (`evo` ATE/RPE against `/ground_truth_odom`) |
| `results/` | One subfolder per run: config used, logs, trajectories, metrics |

Container (large, not in this folder): built from `container/openvins_jazzy.def` (Apptainer sandbox; set `OPENVINS_SANDBOX` to its path). Source is rpng/open_vins at PR #500 (Jazzy / Ubuntu 24.04 support); the exact commit is in `/opt/ov_ws/OPENVINS_COMMIT` inside the container.

## Simulated sensors (added 2026-10-26 to `gazebo_real.xacro`)

| Sensor | ROS 2 topic | Spec |
|---|---|---|
| Left camera | `/zed/left/image_raw`, `/zed/left/camera_info` | 672×376, 30 Hz, y = +0.06 m on `zed_x_camera` |
| Right camera | `/zed/right/image_raw`, `/zed/right/camera_info` | 672×376, 30 Hz, y = −0.06 m |
| IMU | `/zed/imu` | 400 Hz, at the camera link origin; noise off for now |

## Steps

1. [x] Build the container: done 2026-10-26, 3 packages (`ov_core`, `ov_init`, `ov_msckf`) in 4 min 18 s, no errors, OpenVINS commit `0bd027a997f3ca911b3df504d20b00b60f371b31` (PR #500). Container is 7.6 GB. Run with `scripts/run_openvins.sh`; it publishes `/ov_msckf/odomimu` (`nav_msgs/Odometry`). The base is a copy of the existing ROS container; the first attempt, pulling from Docker Hub at ~0.6 MB/s, was stopped (`*_attempt1_docker_pull_stopped.log`).
2. [x] Textured floor for a first pipeline test: `world/make_vio_floor.py` → `world/vio_floor.sdf` and 15 unique textures (10 × 10 m tiles, visual only, 2 mm above the floor). Only y < 5 m is tiled, because the world has depressions down to −0.24 m in y = 5–15 m that a plane would hide from the depth camera. Passes `gz sdf -k`. Not yet seen in Gazebo.
3. [x] OpenVINS config `config/sim_zed2/`, based on the official stereo example (`config/reference_euroc_mav/`); every change is marked `CHANGED` with its reason. Camera–IMU rotation checked geometrically. Still to verify: intrinsics against `/zed/left/camera_info`. IMU noise values are placeholders.
4. [ ] VIO alone: drive the robot, compare the VIO trajectory with ground truth (ATE/RPE)
5. [ ] Real ZED2 IMU noise and calibration from the robot into the simulation and config
6. [ ] Full-world textures (Python script adding texture coordinates; no Blender)
7. [ ] Closed loop: VIO pose to `rl_nav_controller`, goal set run with ground truth vs VIO
