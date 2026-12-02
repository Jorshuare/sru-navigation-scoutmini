#!/usr/bin/env bash
# 2026-11-14: Nav2 (map-based baseline) in the RUNNING Gazebo GUI session, 1.2 m-door office, same test as
# run_office_compare_D.sh: start (0.8,-0.2) facing the door, 4 goals x 3 repeats, teleport reset, 120 s timeout.
# Run on the HOST (Nav2 has its own container). No RL controller may be running.
N="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # deployment/nav2_baseline
DA="$(cd "$N/../gazebo/scripts" && pwd)"
SB=${ROS_SANDBOX:?set ROS_SANDBOX to your ROS 2 Jazzy + Gazebo Apptainer image}
NSB=${NAV2_SANDBOX:?set NAV2_SANDBOX to your Nav2 Apptainer image}
L=$N/logs/office12_gui_$(date +%H%M%S); mkdir -p $L
ENV="source /opt/ros/jazzy/setup.bash && source ${SRU_WS:-$HOME/sru_ws}/install/setup.bash"
sbx() { apptainer exec --bind "${DATA_BIND:-$HOME}:${DATA_BIND:-$HOME}" --bind /tmp:/tmp $SB bash -c "$ENV && $1"; }
sbx "gz service -l" 2>/dev/null | grep -q "/world/husarion_office/set_pose" || { echo "!! Gazebo with husarion_office is not running"; exit 1; }
sbx "timeout 6 ros2 topic echo /zed/left/image_raw --once --field header" >/dev/null 2>&1 && { echo "!! Gazebo is running with vio_sensors:=true (stereo cameras slow the simulation; the 120 s limit is wall time). Restart Gazebo WITHOUT vio_sensors and imu."; exit 1; }
pgrep -f "rl_nav_controller --sim|nav_supervisor.py|controller_server" >/dev/null && { echo "!! a controller is already running - stop it first"; exit 1; }
echo "=== Nav2 starting $(date +%T)"
apptainer exec --bind "${DATA_BIND:-$HOME}:${DATA_BIND:-$HOME}" $NSB bash -c "source /opt/ros/jazzy/setup.bash && ros2 launch $N/nav2_scout.launch.py map:=$N/maps/office_doors12.yaml" > $L/nav2.log 2>&1 &
NV=$!
trap 'kill -INT $NV 2>/dev/null; sleep 4; pkill -f "controller_server|planner_server|behavior_server|bt_navigator|map_server|lifecycle_manager|depth_to_scan.py" 2>/dev/null' EXIT
for i in $(seq 1 60); do grep -q "Managed nodes are active" $L/nav2.log && break; sleep 2; done
grep -q "Managed nodes are active" $L/nav2.log || { echo "!! Nav2 did not become active (see $L/nav2.log)"; exit 1; }
sleep 5
echo "=== nav2  $(date +%T)  12 trials"
sbx "python3 $DA/gz_turn_benchmark.py --label nav2 --world husarion_office --spawn=0.8,-0.2,-1.5708 --goals_abs='1.0,-2.7;2.6,-6.0;5.7,-3.3;8.0,-9.5' --repeats 3 --timeout 120 --out $L" 2>&1 | tee $L/results.log | grep --line-buffered "^RES"
echo "=== ALL_DONE $(date +%T)"
echo "--- nav2: $(grep -c 'REACHED' $L/results.log) reached, $(grep -c 'timeout in' $L/results.log) timeouts, $(grep -c 'TIPPED' $L/results.log) tipped (of $(grep -c '^RES' $L/results.log))   logs: $L"
