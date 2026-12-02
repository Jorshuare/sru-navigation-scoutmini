#!/usr/bin/env bash
# 2026-11-14: rehearsal of the live test in the Husarion office with 1.2 m doors (husarion_office_doors12_scout.sdf),
# in the RUNNING Gazebo (the user's GUI session). Policy D with its trained limits; supervisor in monitor mode.
# The goal every policy failed as ONE goal, (5.7, -3.3), is given as 7 short goals in a row, as on the real robot:
# each one in a clear straight line from the previous (>= 0.35 m clearance on the office collision map), 1.1-3.9 m
# apart, the next sent once the rover is within 0.75 m of the current one, at most 120 s per leg.
# 3 repeats, teleport reset to the start (0.8, -0.2, facing the door) before each repeat only.
# Run inside the ROS sandbox (Gazebo must already be up with the 1.2 m-door office):
#   bash deployment/gazebo/scripts/run_office_chain_D.sh
source /opt/ros/jazzy/setup.bash && source ${SRU_WS:-$HOME/sru_ws}/install/setup.bash
DA="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # this folder (deployment/gazebo/scripts)
OUT=$DA/logs/office_chain_2026-11-14
SPAWN="0.8,-0.2,-1.5708"
WAYPOINTS="1.45,-4.0;3.4,-6.75;4.75,-6.5;5.55,-5.8;8.0,-6.15;8.4,-3.55;5.7,-3.3"
mkdir -p $OUT/indoorD
gz model -m scout_mini -p > /dev/null 2>&1 || { echo "!! Gazebo / scout_mini not found - start the 1.2 m-door office first"; exit 1; }
gz service -l 2>/dev/null | grep -q "/world/husarion_office/set_pose" || { echo "!! the running world is not husarion_office"; exit 1; }
if pgrep -f "rl_nav_controller --sim" > /dev/null; then echo "!! a controller is already running - stop it first (Ctrl+C in its terminal)"; exit 1; fi

echo "=== indoorD  $(date +%T)  starting controller"
setsid ros2 launch $DA/rl_nav_controller_supervised.launch.py sim:=true \
  policy_file:=nav_policy.onnx max_linear:=1.2 \
  supervisor_mode:=monitor reverse_limit:=true max_reverse:=0.3 max_reverse_time:=0 \
  supervisor_log:=$OUT/indoorD/supervisor_events.csv > $OUT/indoorD/controller.log 2>&1 &
LP=$!
for i in $(seq 1 60); do ros2 node list 2>/dev/null | grep -q "^/rl_nav_controller$" && ros2 node list 2>/dev/null | grep -q "^/nav_supervisor$" && break; sleep 2; done
sleep 5
echo "=== indoorD  $(date +%T)  3 repeats x 7 short goals (120 s per leg at most)"
python3 $DA/gz_chain_benchmark.py --label indoorD --world husarion_office --spawn=$SPAWN --waypoints="$WAYPOINTS" \
  --repeats 3 --timeout 120 --out $OUT/indoorD 2>&1 | tee $OUT/indoorD/results.log | grep --line-buffered -E "^RES|^CHAIN"
echo "=== indoorD  $(date +%T)  stopping controller"
kill -INT -$LP 2>/dev/null; sleep 6; kill -TERM -$LP 2>/dev/null; sleep 2
pgrep -f "rl_nav_controller --sim|nav_supervisor.py" > /dev/null && { echo "!! leftover controller processes"; pkill -f "nav_supervisor.py"; pkill -f "rl_nav_controller --sim"; }
echo "=== ALL_DONE $(date +%T)"
echo "--- final goal reached in $(grep -c 'FINAL GOAL REACHED' $OUT/indoorD/results.log) of $(grep -c '^CHAIN' $OUT/indoorD/results.log) repeats; legs reached $(grep '^RES' $OUT/indoorD/results.log | grep -c REACHED) of $(grep -c '^RES' $OUT/indoorD/results.log)"
