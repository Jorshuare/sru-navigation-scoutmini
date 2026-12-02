#!/bin/bash
# Enter / use the existing ROS sandbox (ros_jazzy_sandbox) with ROS + the workspace sourced.
#   bash sb.sh                      -> open an interactive shell inside the sandbox
#   bash sb.sh 'ros2 topic list'    -> run ONE command there and return
SANDBOX=${ROS_SANDBOX:?set ROS_SANDBOX to your ROS 2 Jazzy + Gazebo Apptainer image}
SRC="source /opt/ros/jazzy/setup.bash && source ~/sru_ws/install/setup.bash"
if [ $# -eq 0 ]; then
  exec apptainer exec --nv --bind /tmp/.X11-unix:/tmp/.X11-unix --bind "${DATA_BIND:-$HOME}:${DATA_BIND:-$HOME}" \
    "$SANDBOX" bash -c "$SRC && exec bash -i"
else
  exec apptainer exec --nv --bind /tmp/.X11-unix:/tmp/.X11-unix --bind "${DATA_BIND:-$HOME}:${DATA_BIND:-$HOME}" \
    "$SANDBOX" bash -c "$SRC && $*"
fi
