#!/usr/bin/env bash
# 2026-11-14: OpenRobotics warehouse (as warehouse_test_2026-11-02, which was headless), Lin12 then D, in the RUNNING Gazebo (the user's GUI session).
# Same protocol as the Husarion office tests (run_office_compare*.sh): for each policy, start the supervised controller
# (supervisor in MONITOR mode, each policy with its trained limits), then 8 goals x 3 repeats. Each trial: teleport to
# the start, publish the goal, wait until reached (0.75 m) or 120 s, log. Then stop the controller.
# Run inside the ROS sandbox (Gazebo must already be up with warehouse_scout.sdf):
#   bash deployment/gazebo/scripts/run_warehouse_compare.sh        # Lin12, then D
#   bash deployment/gazebo/scripts/run_warehouse_compare.sh D      # D only
source /opt/ros/jazzy/setup.bash && source ${SRU_WS:-$HOME/sru_ws}/install/setup.bash
DA="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # this folder (deployment/gazebo/scripts)
OUT=$DA/logs/warehouse_gui_2026-11-14
SPAWN="-0.9,18.7,-1.5708"
GOALS="-0.9,12.8;-6.4,20.0;0.1,6.8;-10.4,11.1;0.1,0.8;10.8,2.6;-11.2,-1.0;10.8,-10.0"
mkdir -p $OUT
gz model -m scout_mini -p > /dev/null 2>&1 || { echo "!! Gazebo / scout_mini not found - start the warehouse world first"; exit 1; }
gz service -l 2>/dev/null | grep -q "/world/world_demo/set_pose" || { echo "!! the running world is not the warehouse (world_demo)"; exit 1; }
if pgrep -f "rl_nav_controller --sim" > /dev/null; then echo "!! a controller is already running - stop it first (Ctrl+C in its terminal)"; exit 1; fi

run_policy() {  # $1 label, $2 policy file, $3 extra launch args
  local L=$1; mkdir -p $OUT/$L
  echo "=== $L  $(date +%T)  starting controller"
  setsid ros2 launch $DA/rl_nav_controller_supervised.launch.py sim:=true policy_file:=$2 max_linear:=1.2 \
    supervisor_mode:=monitor $3 supervisor_log:=$OUT/$L/supervisor_events.csv > $OUT/$L/controller.log 2>&1 &
  local LP=$!
  for i in $(seq 1 60); do ros2 node list 2>/dev/null | grep -q "^/rl_nav_controller$" && ros2 node list 2>/dev/null | grep -q "^/nav_supervisor$" && break; sleep 2; done
  sleep 5
  echo "=== $L  $(date +%T)  24 trials (8 goals x 3, 120 s each at most)"
  python3 $DA/gz_turn_benchmark.py --label $L --world world_demo --spawn=$SPAWN --goals_abs="$GOALS" \
    --repeats 3 --timeout 120 --out $OUT/$L 2>&1 | tee $OUT/$L/results.log | grep --line-buffered "^RES"
  echo "=== $L  $(date +%T)  stopping controller"
  kill -INT -$LP 2>/dev/null; sleep 6; kill -TERM -$LP 2>/dev/null; sleep 2
  pgrep -f "rl_nav_controller --sim|nav_supervisor.py" > /dev/null && { echo "!! leftover controller processes"; pkill -f "nav_supervisor.py"; pkill -f "rl_nav_controller --sim"; }
}

LABELS=""
if [ "${1:-}" != "D" ]; then
  run_policy lin12 nav_policy_sru_1p2.onnx "reverse_limit:=false"; LABELS="lin12"
fi
run_policy indoorD nav_policy.onnx "reverse_limit:=true max_reverse:=0.3 max_reverse_time:=0"
LABELS="$LABELS indoorD"
echo "=== ALL_DONE $(date +%T)"
for L in $LABELS; do echo "--- $L: $(grep -c 'REACHED' $OUT/$L/results.log) reached, $(grep -c 'timeout in' $OUT/$L/results.log) timeouts, $(grep -c 'TIPPED' $OUT/$L/results.log) tipped (of $(grep -c '^RES' $OUT/$L/results.log))"; done
