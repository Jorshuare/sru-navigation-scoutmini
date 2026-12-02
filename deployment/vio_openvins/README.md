# Visual-inertial odometry in Gazebo (OpenVINS)

The paper's VIO runs replace the simulator pose with visual-inertial odometry from
[OpenVINS](https://github.com/rpng/open_vins) running on a simulated ZED 2 (stereo pair + IMU). This stands in for the
ZED's own tracking, which cannot run in Gazebo.

| Folder | Contents |
|---|---|
| `container/openvins_jazzy.def` | Apptainer recipe: OpenVINS (PR #500, ROS 2 Jazzy) on top of a ROS 2 Jazzy + Gazebo image |
| `config/sim_zed2/` | OpenVINS configuration for the simulated ZED 2; changes from the official stereo example are marked `CHANGED` |
| `world/` | Textured floor (VIO needs visual features) and the script that makes it |
| `scripts/` | `run_openvins.sh` (starts OpenVINS), `compare_vio_gt.py` (trajectory against ground truth), helpers |
| `notes/` | Setup log and run guide written during the experiments |

Simulated sensors (enable with `vio_sensors:=true` on the Gazebo launch):

| Sensor | ROS 2 topic | Spec |
|---|---|---|
| Left camera | `/zed/left/image_raw`, `/zed/left/camera_info` | 672 x 376, 30 Hz, y = +0.06 m on the camera link |
| Right camera | `/zed/right/image_raw`, `/zed/right/camera_info` | 672 x 376, 30 Hz, y = -0.06 m |
| IMU | `/zed/imu` | 400 Hz, at the camera link |

`deployment/gazebo/scripts/vio_to_odom.py` converts OpenVINS' IMU pose to the `base_link` odometry the controller
expects. The closed-loop runs of the paper are `deployment/gazebo/scripts/run_warehouse_vio.sh` and
`run_office12_vio_compare.sh`; set `ROS_SANDBOX` and `OPENVINS_SANDBOX` to the two Apptainer images first.
Expect Gazebo to run at about 0.2x real time with the stereo cameras on.
