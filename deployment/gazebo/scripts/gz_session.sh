#!/usr/bin/env bash
# One-terminal Gazebo session (2026-11-03): Gazebo + RL controller + coloured depth viewer (tiled beside
# Gazebo), optionally the wheel-inertial odometry node and the odometry-vs-truth logger. Ctrl-C stops all.
# Run inside the ROS sandbox (apptainer shell ...). Send goals from a second terminal with send_goal.sh,
# which takes WORLD coordinates and converts them to whatever odometry frame the controller uses.
#
#   gz_session.sh                                   office_nav world, Lin12, ground truth, viewer
#   gz_session.sh --odom wheel --log                drive on wheel odometry, log it against ground truth
#   gz_session.sh --odom wio --log                  drive on wheel-inertial odometry (adds the IMU), log both
#   gz_session.sh --world warehouse --policy paper
#
# Options:
#   --world office_nav|office|warehouse|blocks   (default office_nav)
#   --odom truth|wheel|wio|vio                    (default truth; vio = OpenVINS stereo+IMU, start it with
#                                                 gz_vio_session.sh on the HOST, which runs this script)
#   --policy lin12|paper                          (default lin12: 1.2 m/s, trained 2.52 rad/s turn limit)
#   --max-angular W                               extra turn clamp (rad/s); default none (trained limit)
#   --spawn X Y YAW                               override the world's default start
#   --log                                         run odom_vs_truth_logger.py (all odometries in use)
#   --no-viewer                                   no depth viewer / tiling
#   --headless                                    Gazebo server only, no GUI windows (for scripted checks)
#   --domain N                                    separate ROS_DOMAIN_ID / GZ_PARTITION (default: yours)
#   --yaw-sweep "0 0.025 0.05 0.1 inf"            (2026-11-03) also run yaw_fusion_odom.py at these wheel yaw-rate
#                                                 noise values (adds the IMU) and log each /odom_yaw_* (needs --log)
#   --wheel-scale K                               wheel yaw-rate scale for --yaw-sweep (default 1.0; Gazebo ~0.48)
#   --gyro-noise STD BIAS                         simulated gyro z noise (rad/s per sample) and bias (rad/s)
# Logs: ~/gz_sessions/<time>_<world>_<odom>/ (gazebo, controller, viewer, logger output and CSV).
set -u
DA="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # this folder (deployment/gazebo/scripts)
GA="$(cd "$DA/.." && pwd)"   # deployment/gazebo
WORLD=office_nav; ODOM=truth; POLICY=lin12; MAXANG=""; SPAWN=""; LOG=0; VIEWER=1; HEADLESS=0; DOMAIN=""
YAWSWEEP=""; WSCALE=1.0; GNOISE=""
while [ $# -gt 0 ]; do
  case "$1" in
    --world) WORLD=$2; shift 2 ;;
    --odom) ODOM=$2; shift 2 ;;
    --policy) POLICY=$2; shift 2 ;;
    --max-angular) MAXANG=$2; shift 2 ;;
    --spawn) SPAWN="$2 $3 $4"; shift 4 ;;
    --log) LOG=1; shift ;;
    --no-viewer) VIEWER=0; shift ;;
    --headless) HEADLESS=1; VIEWER=0; shift ;;
    --domain) DOMAIN=$2; shift 2 ;;
    --yaw-sweep) YAWSWEEP=$2; shift 2 ;;
    --wheel-scale) WSCALE=$2; shift 2 ;;
    --gyro-noise) GNOISE="imu_gyro_std:=$2 imu_gyro_bias:=$3"; shift 3 ;;
    -h|--help) sed -n "2,/^# Logs/p" "$0"; exit 0 ;;
    *) echo "unknown option $1 (see --help)"; exit 1 ;;
  esac
done
set +u; source /opt/ros/jazzy/setup.bash && source ${SRU_WS:-$HOME/sru_ws}/install/setup.bash; set -u
if [ -n "$DOMAIN" ]; then export ROS_DOMAIN_ID=$DOMAIN GZ_PARTITION=gzsession_$DOMAIN; fi
export DISPLAY=${DISPLAY:-:10.0}

case "$WORLD" in
  office_nav) W=$GA/worlds/husarion_office/husarion_office_navigation_scout.sdf; DS="7.3 -9.6 1.5708"
              export GZ_SIM_RESOURCE_PATH=${HUSARION_GZ_WORLDS:?clone husarion_gz_worlds and set HUSARION_GZ_WORLDS to it}/models:${GZ_SIM_RESOURCE_PATH:-} ;;
  office)     W=$GA/worlds/husarion_office/husarion_office_scout.sdf; DS="0.0 0.0 0.0"
              export GZ_SIM_RESOURCE_PATH=${HUSARION_GZ_WORLDS:?clone husarion_gz_worlds and set HUSARION_GZ_WORLDS to it}/models:${GZ_SIM_RESOURCE_PATH:-} ;;
  warehouse)  W=$GA/worlds/warehouse/warehouse_scout.sdf; DS="-0.9 18.7 -1.5708" ;;
  blocks)     W=$GA/worlds/block_field/ISAACLAB_TRAIN_NOSTAIRS.world; DS="0.0 0.0 0.0" ;;
  *) echo "unknown world $WORLD"; exit 1 ;;
esac
read SX SY SYAW <<< "${SPAWN:-$DS}"
case "$ODOM" in
  truth) OT=/ground_truth_odom; FRAME=ground_truth_odom ;;
  wheel) OT=/odom; FRAME=odom ;;
  wio)   OT=/odom_wio; FRAME=odom_wio ;;
  vio)   OT=/odom_vio; FRAME=odom_vio ;;
  *) echo "unknown odom $ODOM"; exit 1 ;;
esac
case "$POLICY" in
  lin12) PARGS="--policy_file=nav_policy_sru_1p2.onnx --max_linear=1.2" ;;
  paper) PARGS="--policy_file=nav_policy_v5steerfix.onnx" ;;
  *) echo "unknown policy $POLICY"; exit 1 ;;
esac
[ -n "$MAXANG" ] && PARGS="$PARGS --max_angular=$MAXANG"
L=~/gz_sessions/$(date +%Y%m%d_%H%M%S)_${WORLD}_${ODOM}; mkdir -p "$L"
PIDS=()

cleanup() {
  trap - INT TERM
  echo; echo "stopping ..."
  for ((i=${#PIDS[@]}-1; i>=0; i--)); do kill -INT "${PIDS[$i]}" 2>/dev/null; done
  sleep 4
  for p in "${PIDS[@]}"; do kill -TERM "$p" 2>/dev/null; done
  [ -f "$L/logger.log" ] && { echo "--- odometry vs ground truth ---"; grep -E "final error|saved" "$L/logger.log"; }
  echo "logs: $L"
  exit 0
}
trap cleanup INT TERM

GZARGS="world_file:=$W accel_limits:=true lin_accel:=6.0 ang_accel:=15.0 x:=$SX y:=$SY yaw:=$SYAW"
{ [ "$ODOM" = wio ] || [ -n "$YAWSWEEP" ]; } && GZARGS="$GZARGS imu:=true $GNOISE"
[ "$ODOM" = vio ] && GZARGS="$GZARGS vio_sensors:=true"
if [ "$HEADLESS" = 1 ]; then
  sed -e 's|IfElseSubstitution(LaunchConfiguration("paused"), if_value="", else_value="-r "),|"-s ", IfElseSubstitution(LaunchConfiguration("paused"), if_value="", else_value="-r "),|' \
    "$(ros2 pkg prefix scout_description)/share/scout_description/launch/scout_gazebo.launch.py" > "$L/scout_gazebo_server.launch.py"
  ros2 launch "$L/scout_gazebo_server.launch.py" $GZARGS > "$L/gazebo.log" 2>&1 &
else
  ros2 launch scout_description scout_gazebo.launch.py $GZARGS > "$L/gazebo.log" 2>&1 &
fi
PIDS+=($!)
echo "[1/5] Gazebo: $WORLD, start ($SX, $SY, yaw $SYAW), accel limits 6/15 $( { [ "$ODOM" = wio ] || [ -n "$YAWSWEEP" ]; } && echo "+ IMU $GNOISE")$( [ "$ODOM" = vio ] && echo "+ ZED2 stereo/IMU (vio_sensors)")  (log $L/gazebo.log)"
echo -n "      waiting for the robot "
for i in $(seq 1 90); do
  timeout 3 ros2 topic echo /ground_truth_odom --once > /dev/null 2>&1 && break
  echo -n "."; sleep 2
done; echo
if ! timeout 3 ros2 topic echo /ground_truth_odom --once > /dev/null 2>&1; then echo "!! no /ground_truth_odom after 3 min - see $L/gazebo.log"; cleanup; fi
sleep 3

# where does the chosen odometry put the robot now? (/odom should start at 0,0 at the spawn; send_goal.sh needs to know)
ORIGIN=world
if [ "$ODOM" = wio ]; then
  python3 $DA/wheel_imu_odom.py --wheel /odom --imu /imu --out /odom_wio > "$L/wio.log" 2>&1 &
  PIDS+=($!); sleep 3; echo "[2/5] wheel-inertial odometry node (gyro /imu + wheels /odom -> /odom_wio)"
fi
if [ "$ODOM" = vio ]; then
  python3 -u $DA/vio_to_odom.py > "$L/vio_to_odom.log" 2>&1 &
  PIDS+=($!)
  echo "[2/5] VIO adapter (/ov_msckf/odomimu -> /odom_vio); robot held at the start until VIO runs"
  [ -n "${OV_READY_FILE:-}" ] && echo "$L" > "$OV_READY_FILE"   # tells gz_vio_session.sh to start OpenVINS
  echo -n "      waiting for OpenVINS to initialise (keep the robot still) "
  for i in $(seq 1 200); do
    [ -n "${OV_LOG:-}" ] && grep -q "successful initialization" "$OV_LOG" 2>/dev/null && break
    [ -z "${OV_LOG:-}" ] && ros2 node list 2>/dev/null | grep -q ov_msckf && { sleep 20; break; }
    echo -n "."; sleep 3
  done; echo
  if [ -n "${OV_LOG:-}" ] && ! grep -q "successful initialization" "$OV_LOG" 2>/dev/null; then
    echo "!! OpenVINS did not initialise - see $OV_LOG"; cleanup; fi
  echo "      OpenVINS initialised"
fi
if [ -n "$YAWSWEEP" ]; then
  python3 $DA/yaw_fusion_odom.py --sigmas $YAWSWEEP --wheel_scale $WSCALE > "$L/yaw_fusion.log" 2>&1 &
  PIDS+=($!); sleep 3; echo "      yaw-noise fusion at sigma_w = $YAWSWEEP (wheel scale $WSCALE)"
fi
if [ "$ODOM" != truth ]; then
  P=$(timeout 10 ros2 topic echo $OT --once --field pose.pose.position 2>/dev/null | grep -E "^x:|^y:" | awk '{print $2}' | tr '\n' ' ')
  read PX PY <<< "$P"
  if python3 -c "import sys; sys.exit(0 if abs(float('${PX:-99}'))<0.3 and abs(float('${PY:-99}'))<0.3 else 1)"; then ORIGIN=spawn; fi
  echo "      $OT now reads ($PX, $PY) -> its origin is the $( [ $ORIGIN = spawn ] && echo 'start point' || echo 'world origin')"
fi
cat > ~/.gz_session_state_${ROS_DOMAIN_ID:-0} <<EOF
FRAME=$FRAME
ORIGIN=$ORIGIN
SX=$SX
SY=$SY
SYAW=$SYAW
EOF

ros2 run rl_nav_controller rl_nav_controller --sim $PARGS --no_filter \
  --ros-args -p use_sim_time:=true -r /dlio/odom_node/odom:=$OT > "$L/controller.log" 2>&1 &
PIDS+=($!)
echo "[3/5] controller: $POLICY, driving on $OT  (log $L/controller.log)"

if [ "$VIEWER" = 1 ]; then
  python3 $DA/depth_colorizer.py > "$L/colorizer.log" 2>&1 &
  PIDS+=($!)
  ros2 run rqt_image_view rqt_image_view /zed/zed_node/depth/depth_colored > "$L/viewer.log" 2>&1 &
  PIDS+=($!)
  echo -n "[4/5] depth viewer (coloured, 0.25-10 m), tiling beside Gazebo "
  for i in $(seq 1 24); do
    sleep 5; echo -n "."
    python3 $DA/tile_windows.py "Gazebo GUI" "rqt_image_view__ImageView" 2>/dev/null | grep -q "^tiled" && { echo " tiled"; break; }
  done; echo
else
  echo "[4/5] no viewer"
fi

if [ "$LOG" = 1 ]; then
  SRC=$OT; [ "$ODOM" = wio ] && SRC="/odom /odom_wio"; [ "$ODOM" = truth ] && SRC="/odom"; [ "$ODOM" = vio ] && SRC="/odom /odom_vio"
  for s in $YAWSWEEP; do SRC="$SRC /odom_yaw_$(python3 -c "import math,sys; s=float(sys.argv[1]); print('s' + ('inf' if math.isinf(s) else ('%g' % s).replace('.', 'p')))" $s)"; done
  python3 -u $DA/odom_vs_truth_logger.py --src $SRC --out "$L/odom_vs_truth.csv" > "$L/logger.log" 2>&1 &
  PIDS+=($!)
  echo "[5/5] logging $SRC against ground truth -> $L/odom_vs_truth.csv"
else
  echo "[5/5] no odometry logging (add --log)"
fi
echo
echo "READY. In another sandbox terminal, send goals in WORLD coordinates, e.g.:"
echo "   $DA/send_goal.sh 6.0 -5.5"
echo "Ctrl-C here stops everything."
while true; do sleep 1; done
