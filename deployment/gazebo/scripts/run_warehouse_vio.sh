#!/usr/bin/env bash
# 2026-11-14: VIO (OpenVINS stereo + IMU) in the OpenRobotics warehouse, as vio_warehouse_2026-11-03 (Lin12, headless,
# closed loop: 5/6 goals, VIO 0.9% final drift), now in your GUI, with wheel and wheel+gyro (WIO) logged on the SAME drive.
# Run on the HOST (OpenVINS has its own container). Gazebo must already be running in your GUI with the warehouse,
# vio_sensors:=true AND imu:=true. Uses the default ROS domain, like your GUI session.
#
#   bash run_warehouse_vio.sh vio  [D|lin12]   # the policy drives on VIO (closed loop), as on 2026-11-03   (default D)
#   bash run_warehouse_vio.sh truth [D|lin12]  # the policy drives on ground truth; wheel, WIO and VIO only measured
#
# One continuous tour, no teleports, the 2026-11-03 goals: (-0.9,12.8) (0.1,6.8) (0.1,0.8) (10.8,2.6) (10.8,-10.0)
# (-11.2,-1.0); 120 s simulation time per goal. D: 1.2 m/s, 2.523 rad/s, reverse clamped at 0.3 m/s (relay); Lin12: no
# reverse clamp (its trained limits).
MODE=${1:-vio}
POL=${2:-D}
[ "$POL" = D ] || [ "$POL" = lin12 ] || { echo "policy must be D or lin12"; exit 1; }
[ "$MODE" = truth ] || [ "$MODE" = vio ] || { echo "usage: $0 truth|vio [D|lin12]"; exit 1; }
DA="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # this folder (deployment/gazebo/scripts)
OV="$(cd "$DA/../../vio_openvins" && pwd)"   # deployment/vio_openvins
SB=${ROS_SANDBOX:?set ROS_SANDBOX to your ROS 2 Jazzy + Gazebo Apptainer image}
OVSB=${OPENVINS_SANDBOX:?set OPENVINS_SANDBOX to your OpenVINS Apptainer image}
if [ $POL = D ]; then POLICY=nav_policy.onnx; MAXREV=0.3; else POLICY=nav_policy_sru_1p2.onnx; MAXREV=100; fi
SPAWN="-0.9,18.7,-1.5708"
GOALS="-0.9,12.8;0.1,6.8;0.1,0.8;10.8,2.6;10.8,-10.0;-11.2,-1.0"
L=$DA/logs/warehouse_vio_2026-11-14/${POL}_${MODE}_$(date +%H%M%S); mkdir -p $L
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
sbx "gz service -l" 2>/dev/null | grep -q "/world/world_demo/set_pose" || { echo "!! Gazebo with the warehouse (world_demo) is not running"; exit 1; }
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
echo "=== controller $POL on $OT, reverse clamp $MAXREV m/s, logger $(date +%T)"
sbx "python3 -u $DA/reverse_clamp_relay.py --max_reverse $MAXREV" > $L/relay.log 2>&1 & PIDS+=($!)
sbx "ros2 run rl_nav_controller rl_nav_controller --sim --policy_file=$POLICY --max_linear=1.2 --no_filter --ros-args -p use_sim_time:=true -r /dlio/odom_node/odom:=$OT -r /path_manager/path_manager_ros/nav_vel:=/policy_cmd" > $L/controller.log 2>&1 &
PIDS+=($!)
sleep 8
sbx "timeout 20 ros2 topic echo /odom_vio --once --field header" >/dev/null 2>&1 || { echo "!! no /odom_vio"; exit 1; }
sbx "python3 -u $DA/odom_vs_truth_logger.py --src /odom /odom_wio /odom_vio --out $L/odom_vs_truth.csv" > $L/logger.log 2>&1 &
LG=$!; PIDS+=($LG)
sleep 4
echo "=== tour: 6 goals, 120 s simulation time each $(date +%T)"
sbx "python3 -u $DA/goal_tour.py --goals='$GOALS' --frame $FR --spawn=$SPAWN --timeout 120" 2>&1 | tee $L/tour.log | grep --line-buffered -E "^RES|TOUR_DONE"
kill -INT $LG; sleep 4
sbx "python3 $DA/save_camera_frame.py /zed/left/image_raw $L/left_end.png" 2>&1 | tail -1
echo "=== errors vs ground truth over the whole drive (aligned once at the start):"
grep -iE "final|largest|max" $L/logger.log
echo "=== logs: $L"
echo "VIO_COMPARE_DONE"
