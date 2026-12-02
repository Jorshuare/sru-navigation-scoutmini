#!/bin/bash
# Start OpenVINS (stereo + IMU) in its own Apptainer container, reading the simulated ZED2
# topics from Gazebo (/zed/left/image_raw, /zed/right/image_raw, /zed/imu).
# Output: /ov_msckf/odomimu (nav_msgs/Odometry), /ov_msckf/poseimu, /ov_msckf/pathimu.
#
# Usage:  bash run_openvins.sh [config_dir]      (default: config/sim_zed2)
# Run on the host (not inside the ROS sandbox). Gazebo must already be running.
# Both containers use the host network, so ROS 2 nodes see each other.
set -e
VIO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
CONFIG_DIR="${1:-$VIO_DIR/config/sim_zed2}"
SANDBOX=${OPENVINS_SANDBOX:?set OPENVINS_SANDBOX to your OpenVINS Apptainer image}

apptainer exec --bind "${DATA_BIND:-$HOME}:${DATA_BIND:-$HOME}" --bind "$VIO_DIR:$VIO_DIR" "$SANDBOX" bash -c "
  source /opt/ros/jazzy/setup.bash && source /opt/ov_ws/install/setup.bash &&
  ros2 launch ov_msckf subscribe.launch.py config_path:=$CONFIG_DIR/estimator_config.yaml verbosity:=INFO
"
