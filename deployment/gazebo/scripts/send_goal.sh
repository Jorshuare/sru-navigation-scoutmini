#!/usr/bin/env bash
# Send a goal in WORLD coordinates to the controller of the running gz_session.sh (2026-11-03).
# Converts to the odometry frame the controller drives on (ground truth: unchanged; wheel / wheel-inertial
# odometry: relative to the start point and start heading), using the state gz_session.sh wrote.
#   send_goal.sh X Y
set -u
[ $# -eq 2 ] || { echo "usage: send_goal.sh X Y   (world coordinates)"; exit 1; }
set +u; source /opt/ros/jazzy/setup.bash && source ${SRU_WS:-$HOME/sru_ws}/install/setup.bash; set -u
S=~/.gz_session_state_${ROS_DOMAIN_ID:-0}
[ -f "$S" ] || { echo "no running gz_session.sh found ($S missing)"; exit 1; }
source "$S"
read GX GY <<< "$(python3 -c "
import math
gx, gy, sx, sy, yaw = $1, $2, $SX, $SY, $SYAW
if '$ORIGIN' == 'spawn':
    dx, dy = gx - sx, gy - sy
    gx, gy = math.cos(yaw) * dx + math.sin(yaw) * dy, -math.sin(yaw) * dx + math.cos(yaw) * dy
print('%.3f %.3f' % (gx, gy))")"
echo "goal world ($1, $2) -> $FRAME ($GX, $GY)"
ros2 topic pub --once -w 1 /goal_pose geometry_msgs/msg/PoseStamped \
  "{header: {frame_id: '$FRAME'}, pose: {position: {x: $GX, y: $GY, z: 0.0}, orientation: {w: 1.0}}}" > /dev/null && echo "sent"
