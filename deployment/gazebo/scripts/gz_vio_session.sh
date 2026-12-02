#!/usr/bin/env bash
# One-terminal VIO session (2026-11-03). Run on the HOST (a plain terminal, NOT inside the ROS sandbox):
# OpenVINS lives in its own container (openvins_jazzy_sandbox), so this starts
#   1. gz_session.sh --odom vio  in the ROS sandbox (Gazebo + ZED2 stereo/IMU, VIO adapter, controller,
#      depth viewer, logger) - same options as gz_session.sh, e.g. --world warehouse --log
#   2. OpenVINS in its container once Gazebo is up (log: ~/gz_sessions/openvins_<time>.log)
# The robot is held at the start until OpenVINS has initialised; then send goals as usual from a
# sandbox terminal with send_goal.sh (world coordinates). Ctrl-C stops everything.
#
#   bash gz_vio_session.sh --world warehouse --log
#   bash gz_vio_session.sh --world office_nav --log --headless
# Note: the two 672x376 cameras render on the CPU, so the simulator runs at about 0.2x real time.
set -u
DA="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # this folder (deployment/gazebo/scripts)
OV="$(cd "$DA/../../vio_openvins" && pwd)"   # deployment/vio_openvins
SB=${ROS_SANDBOX:?set ROS_SANDBOX to your ROS 2 Jazzy + Gazebo Apptainer image}
OVS=${OPENVINS_SANDBOX:?set OPENVINS_SANDBOX to your OpenVINS Apptainer image}
CFG=${OV_CONFIG:-$OV/config/sim_zed2}
command -v ros2 >/dev/null 2>&1 && [ -d /opt/ros/jazzy ] && { echo "run this on the HOST, not inside the ROS sandbox"; exit 1; }
mkdir -p ~/gz_sessions
# --domain N must reach OpenVINS too (gz_session.sh applies it only inside the sandbox)
ARGS=("$@")
for ((i=0; i<${#ARGS[@]}; i++)); do
  [ "${ARGS[$i]}" = --domain ] && export ROS_DOMAIN_ID=${ARGS[$((i+1))]} GZ_PARTITION=gzsession_${ARGS[$((i+1))]}
done
echo "VIO session on ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-0}"
T=$(date +%Y%m%d_%H%M%S)
export OV_LOG=~/gz_sessions/openvins_$T.log OV_READY_FILE=~/gz_sessions/.ov_ready_$T
rm -f "$OV_READY_FILE"
apptainer exec --nv --bind /tmp/.X11-unix:/tmp/.X11-unix --bind "${DATA_BIND:-$HOME}:${DATA_BIND:-$HOME}" --bind /tmp:/tmp \
  "$SB" bash "$DA/gz_session.sh" --odom vio "$@" &
GS=$!
OVP=""
stop() {
  trap - INT TERM
  [ -n "$OVP" ] && kill -INT "$OVP" 2>/dev/null
  wait "$GS" 2>/dev/null
  [ -n "$OVP" ] && { sleep 2; kill -TERM "$OVP" 2>/dev/null; }
  rm -f "$OV_READY_FILE"
  echo "OpenVINS log: $OV_LOG"
  exit 0
}
trap stop INT TERM
while [ ! -s "$OV_READY_FILE" ]; do
  kill -0 "$GS" 2>/dev/null || { echo "gz_session.sh ended before OpenVINS was started"; rm -f "$OV_READY_FILE"; exit 1; }
  sleep 2
done
echo "      starting OpenVINS (stereo + IMU, config $CFG; log $OV_LOG)"
apptainer exec --bind "${DATA_BIND:-$HOME}:${DATA_BIND:-$HOME}" --bind "$OV:$OV" "$OVS" bash -c \
  "source /opt/ros/jazzy/setup.bash && source /opt/ov_ws/install/setup.bash && \
   ros2 launch ov_msckf subscribe.launch.py config_path:=$CFG/estimator_config.yaml verbosity:=INFO" > "$OV_LOG" 2>&1 &
OVP=$!
wait "$GS"
stop
