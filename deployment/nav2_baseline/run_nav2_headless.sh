#!/usr/bin/env bash
# 2026-11-14: Nav2 baseline, HEADLESS check on its own ROS domain / Gazebo partition (does not touch the GUI session).
#   run_nav2_headless.sh LABEL WORLD_SDF WORLD_NAME MAP_YAML "SPAWN" "GOALS" REPEATS
N="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # deployment/nav2_baseline
DA="$(cd "$N/../gazebo/scripts" && pwd)"
GA="$(cd "$N/../gazebo" && pwd)"
SB=${ROS_SANDBOX:?set ROS_SANDBOX to your ROS 2 Jazzy + Gazebo Apptainer image}
NSB=${NAV2_SANDBOX:?set NAV2_SANDBOX to your Nav2 Apptainer image}
LAB=$1; W=$2; WN=$3; MAP=$4; SPAWN=$5; GOALS=$6; REPS=${7:-1}
export ROS_DOMAIN_ID=84 GZ_PARTITION=nav2_$$ DISPLAY=:10
export GZ_SIM_RESOURCE_PATH=${HUSARION_GZ_WORLDS:?set HUSARION_GZ_WORLDS}/models:${GZ_SIM_RESOURCE_PATH}
L=$N/logs/$LAB; mkdir -p $L
ENV="source /opt/ros/jazzy/setup.bash && source ${SRU_WS:-$HOME/sru_ws}/install/setup.bash"
sbx() { apptainer exec --bind "${DATA_BIND:-$HOME}:${DATA_BIND:-$HOME}" --bind /tmp:/tmp $SB bash -c "$ENV && $1"; }
IFS=',' read -r SX SY SYAW <<< "$SPAWN"
sbx "ros2 launch $DA/logs/office_nav_test_2026-11-02/scout_gazebo_server.launch.py world_file:=$W headless:=false accel_limits:=true lin_accel:=6.0 ang_accel:=15.0 x:=$SX y:=$SY yaw:=$SYAW" > $L/gazebo.log 2>&1 &
GZ=$!
for i in $(seq 1 90); do sbx "timeout 3 ros2 topic echo /ground_truth_odom --once" >/dev/null 2>&1 && break; sleep 2; done
echo "gazebo up $(date +%T)"
apptainer exec --bind "${DATA_BIND:-$HOME}:${DATA_BIND:-$HOME}" $NSB bash -c "source /opt/ros/jazzy/setup.bash && ros2 launch $N/nav2_scout.launch.py map:=$MAP" > $L/nav2.log 2>&1 &
NV=$!
for i in $(seq 1 60); do grep -q "Managed nodes are active" $L/nav2.log && break; sleep 2; done
grep -m1 "Managed nodes are active" $L/nav2.log || { echo "!! Nav2 did not become active"; grep -iE "error|fatal|fail" $L/nav2.log | head -8; }
sleep 5
sbx "python3 $DA/gz_turn_benchmark.py --label $LAB --world $WN --spawn=$SPAWN --goals_abs='$GOALS' --repeats $REPS --timeout 120 --out $L" 2>&1 | tee $L/results.log | grep --line-buffered "^RES"
kill -INT $NV; sleep 4; kill -INT $GZ; sleep 5
for p in $(pgrep -f "gz sim|controller_server|planner_server|behavior_server|bt_navigator|map_server|lifecycle_manager|depth_to_scan|parameter_bridge|robot_state_publisher|static_transform|joy_node"); do grep -qa "ROS_DOMAIN_ID=84" /proc/$p/environ 2>/dev/null && kill $p 2>/dev/null; done
echo "NAV2_DONE $LAB"
