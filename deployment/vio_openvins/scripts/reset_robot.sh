#!/bin/bash
# Put the Scout back at the spawn point (0, 0, 0.5), facing +x, in the running Gazebo.
# Stop OpenVINS first and start it again afterwards, so it initialises from rest.
DIR="$(cd "$(dirname "$0")" && pwd)"
bash "$DIR/sb.sh" "gz service -s /world/ISAACLAB_TRAIN_world/set_pose --reqtype gz.msgs.Pose --reptype gz.msgs.Boolean --timeout 5000 --req 'name: \"scout_mini\", position: {x: 0, y: 0, z: 0.5}, orientation: {w: 1.0}'"
