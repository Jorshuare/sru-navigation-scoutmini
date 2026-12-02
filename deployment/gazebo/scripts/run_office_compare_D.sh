#!/usr/bin/env bash
# 2026-11-13: office test of stage-3 policy D (same setup as run_office_compare.sh) in the RUNNING Gazebo (the user's GUI session, 1.2 m-door office,
# start 0.8,-0.2 facing the door). For each policy: start the supervised controller (supervisor in MONITOR mode, each
# policy with its trained limits), run 4 goals x 3 repeats (120 s timeout, teleport reset between trials), stop it.
# Run inside the ROS sandbox (tmux is fine; Gazebo must already be up):
#   bash deployment/gazebo/scripts/run_office_compare_D.sh
source /opt/ros/jazzy/setup.bash && source ${SRU_WS:-$HOME/sru_ws}/install/setup.bash
DA="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # this folder (deployment/gazebo/scripts)
OUT=$DA/logs/office_compare_2026-11-13/run_D
GOALS="1.0,-2.7;2.6,-6.0;5.7,-3.3;8.0,-9.5"
mkdir -p $OUT
gz model -m scout_mini -p > /dev/null 2>&1 || { echo "!! Gazebo / scout_mini not found - start the office world first"; exit 1; }
if pgrep -f "rl_nav_controller --sim" > /dev/null; then echo "!! a controller is already running - stop it first (Ctrl+C in its terminal)"; exit 1; fi

run_policy() {  # $1 label, $2 policy file, $3 extra launch args
  local L=$1; mkdir -p $OUT/$L
  echo "=== $L  $(date +%T)  starting controller"
  setsid ros2 launch $DA/rl_nav_controller_supervised.launch.py sim:=true policy_file:=$2 max_linear:=1.2 \
    supervisor_mode:=monitor $3 supervisor_log:=$OUT/$L/supervisor_events.csv > $OUT/$L/controller.log 2>&1 &
  local LP=$!
  for i in $(seq 1 60); do ros2 node list 2>/dev/null | grep -q "^/rl_nav_controller$" && ros2 node list 2>/dev/null | grep -q "^/nav_supervisor$" && break; sleep 2; done
  sleep 5
  echo "=== $L  $(date +%T)  12 trials"
  python3 $DA/gz_turn_benchmark.py --label $L --world husarion_office --spawn=0.8,-0.2,-1.5708 --goals_abs="$GOALS" \
    --repeats 3 --timeout 120 --out $OUT/$L 2>&1 | tee $OUT/$L/results.log | grep --line-buffered "^RES"
  echo "=== $L  $(date +%T)  stopping controller"
  kill -INT -$LP 2>/dev/null; sleep 6; kill -TERM -$LP 2>/dev/null; sleep 2
  pgrep -f "rl_nav_controller --sim|nav_supervisor.py" > /dev/null && { echo "!! leftover controller processes"; pkill -f "nav_supervisor.py"; pkill -f "rl_nav_controller --sim"; }
}

run_policy indoorD nav_policy.onnx "reverse_limit:=true max_reverse:=0.3 max_reverse_time:=0"
echo "=== ALL_DONE $(date +%T)"
for L in indoorD; do echo "--- $L: $(grep -c 'REACHED' $OUT/$L/results.log) reached, $(grep -c 'timeout in' $OUT/$L/results.log) timeouts, $(grep -c 'TIPPED' $OUT/$L/results.log) tipped (of $(grep -c '^RES' $OUT/$L/results.log))"; done
