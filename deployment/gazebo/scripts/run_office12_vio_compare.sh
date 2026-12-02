#!/usr/bin/env bash
# 2026-11-14 (retest): wheel odometry vs WIO vs VIO on the SAME drive, in the OTHER Husarion office (1.2 m doors,
# husarion_office_doors12_scout.sdf, start 0.8,-0.2 facing the door). Tour = the 7 short goals of the chain test (3/3 for D).
# Originally written for the office where
# the wheel+gyro was tested on 2026-11-03 (husarion_office_navigation_scout.sdf, start 7.3,-9.6 facing +y;
# worlds_husarion/odom_plot_20261103_145735: one 11.7 m drive to about (1.0,-10.0), WIO 0.34 m vs wheel 1.88 m final error).
# Run on the HOST (not inside the sandbox: OpenVINS has its own container). Gazebo must already be running in your GUI
# with vio_sensors:=true AND imu:=true (base IMU for the wheel+gyro odometry; see the guide). Uses the default ROS domain, like your GUI session.
#
#   bash run_office_vio_compare.sh truth   # D drives on ground truth; wheel, WIO and VIO are only measured (fair comparison)
#   bash run_office_vio_compare.sh vio     # D drives on VIO (closed loop: navigation with an onboard pose estimator)
#
# One continuous tour, no teleports (a teleport would break VIO): the 2026-11-03 drive's goal (1.0,-10.0) first, then
# the office_nav goals (12.5,-6.5), (10.5,-5.5), (6.0,-5.5). 120 s simulation time per goal.
# D runs with its trained limits: 1.2 m/s, 2.523 rad/s, no filter, reverse clamped at 0.3 m/s (reverse_clamp_relay.py:
# nav_supervisor's wall-clock watchdog would break at the ~0.2x real-time speed the VIO cameras cause).
MODE=${1:-truth}
[ "$MODE" = truth ] || [ "$MODE" = vio ] || { echo "usage: $0 truth|vio"; exit 1; }
DA="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # this folder (deployment/gazebo/scripts)
OV="$(cd "$DA/../../vio_openvins" && pwd)"   # deployment/vio_openvins
SB=${ROS_SANDBOX:?set ROS_SANDBOX to your ROS 2 Jazzy + Gazebo Apptainer image}
OVSB=${OPENVINS_SANDBOX:?set OPENVINS_SANDBOX to your OpenVINS Apptainer image}
POLICY=nav_policy.onnx
SPAWN="0.8,-0.2,-1.5708"
GOALS="1.45,-4.0;3.4,-6.75;4.75,-6.5;5.55,-5.8;8.0,-6.15;8.4,-3.55;5.7,-3.3"
L=$DA/logs/office12_vio_2026-11-14/${MODE}_$(date +%H%M%S); mkdir -p $L
ENV="source /opt/ros/jazzy/setup.bash && source ${SRU_WS:-$HOME/sru_ws}/install/setup.bash"
sbx() { apptainer exec --bind "${DATA_BIND:-$HOME}:${DATA_BIND:-$HOME}" --bind /tmp:/tmp $SB bash -c "$ENV && $1"; }
PIDS=()
cleanup() {
  echo "=== stopping $(date +%T)"
  sbx "timeout 5 ros2 topic pub --once /path_manager/path_manager_ros/nav_vel geometry_msgs/msg/Twist '{}'" >/dev/null 2>&1
  for p in "${PIDS[@]}"; do kill -INT $p 2>/dev/null; done; sleep 4
  for p in "${PIDS[@]}"; do kill -TERM $p 2>/dev/null; done; sleep 2
  pkill -f "reverse_clamp_relay.py|vio_to_odom.py|wheel_imu_odom.py|odom_vs_truth_logger.py|goal_tour.py|run_subscribe_msckf|rl_nav_controller --sim" 2>/dev/null
}
trap cleanup EXIT

echo "=== checks $(date +%T)"
sbx "gz service -l" 2>/dev/null | grep -q "/world/husarion_office/set_pose" || { echo "!! Gazebo with husarion_office is not running"; exit 1; }
sbx "timeout 8 ros2 topic echo /zed/left/image_raw --once --field header" >/dev/null 2>&1 || { echo "!! no /zed/left/image_raw - start Gazebo with vio_sensors:=true"; exit 1; }
pgrep -f "rl_nav_controller --sim" >/dev/null && { echo "!! a controller is already running - stop it first"; exit 1; }
sbx "python3 $DA/save_camera_frame.py /zed/left/image_raw $L/left_start.png" 2>&1 | tail -1

echo "=== OpenVINS + VIO adapter + wheel-gyro odometry $(date +%T)"
apptainer exec --bind "${DATA_BIND:-$HOME}:${DATA_BIND:-$HOME}" --bind $OV:$OV $OVSB bash -c \
  "source /opt/ros/jazzy/setup.bash && source /opt/ov_ws/install/setup.bash && ros2 launch ov_msckf subscribe.launch.py config_path:=$OV/config/sim_zed2/estimator_config.yaml verbosity:=INFO" > $L/openvins.log 2>&1 &
PIDS+=($!)
sbx "python3 -u $DA/vio_to_odom.py" > $L/vio_to_odom.log 2>&1 & PIDS+=($!)
sbx "python3 -u $DA/wheel_imu_odom.py --wheel /odom --imu /imu --out /odom_wio" > $L/wio.log 2>&1 & PIDS+=($!)
sbx "timeout 20 ros2 topic echo /odom_wio --once --field header" >/dev/null 2>&1 || { echo "!! no /odom_wio - start Gazebo with imu:=true (base IMU)"; exit 1; }
for i in $(seq 1 120); do grep -q "successful initialization" $L/openvins.log && break; sleep 3; done
grep -m1 "successful initialization" $L/openvins.log || { echo "!! VIO did not initialise (see $L/openvins.log)"; exit 1; }

if [ $MODE = vio ]; then OT=/odom_vio; FR=odom_vio; else OT=/ground_truth_odom; FR=ground_truth_odom; fi
echo "=== controller D on $OT, reverse clamp relay, logger $(date +%T)"
sbx "python3 -u $DA/reverse_clamp_relay.py --max_reverse 0.3" > $L/relay.log 2>&1 & PIDS+=($!)
sbx "ros2 run rl_nav_controller rl_nav_controller --sim --policy_file=$POLICY --max_linear=1.2 --no_filter --ros-args -p use_sim_time:=true -r /dlio/odom_node/odom:=$OT -r /path_manager/path_manager_ros/nav_vel:=/policy_cmd" > $L/controller.log 2>&1 &
PIDS+=($!)
sleep 8
sbx "timeout 20 ros2 topic echo /odom_vio --once --field header" >/dev/null 2>&1 || { echo "!! no /odom_vio"; exit 1; }
sbx "python3 -u $DA/odom_vs_truth_logger.py --src /odom /odom_wio /odom_vio --out $L/odom_vs_truth.csv" > $L/logger.log 2>&1 &
LG=$!; PIDS+=($LG)
sleep 4
echo "=== tour: 7 short goals, 120 s simulation time each $(date +%T)"
sbx "python3 -u $DA/goal_tour.py --goals='$GOALS' --frame $FR --spawn=$SPAWN --timeout 120" 2>&1 | tee $L/tour.log | grep --line-buffered -E "^RES|TOUR_DONE"
kill -INT $LG; sleep 4
sbx "python3 $DA/save_camera_frame.py /zed/left/image_raw $L/left_end.png" 2>&1 | tail -1
echo "=== errors vs ground truth over the whole drive (aligned once at the start):"
grep -iE "final|largest|max" $L/logger.log
echo "=== logs: $L"
echo "VIO_COMPARE_DONE"
