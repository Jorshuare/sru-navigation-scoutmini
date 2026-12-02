# rl_nav_controller (Scout Mini)

ROS 2 node that runs the navigation policy with ONNX Runtime at 5 Hz, as in training. Adapted from
[sru-robot-deployment](https://github.com/leggedrobotics/sru-robot-deployment)'s `rl_nav_controller` (B2W) to the
Scout Mini: 2-DOF action `(v, ω)`, the Scout Mini speed limits, and the depth contract of training (no return =
20 m, closer than 0.3 m = 0).

| Direction | Topic | Type |
|---|---|---|
| in | `/zed/zed_node/depth/depth_registered` | `sensor_msgs/Image` (32FC1, metres) |
| in | `/dlio/odom_node/odom` (remapped to `/ground_truth_odom` with `sim:=true`) | `nav_msgs/Odometry` |
| in | `/goal_pose` | `geometry_msgs/PoseStamped`, in the odometry frame |
| in | `/rsl_joy` | `sensor_msgs/Joy` (deadman switch) |
| out | `/path_manager/path_manager_ros/nav_vel` | `geometry_msgs/Twist` |

```bash
ros2 launch rl_nav_controller rl_nav_controller.launch.py sim:=true                       # SRU-Indoor (nav_policy.onnx)
ros2 launch rl_nav_controller rl_nav_controller.launch.py sim:=true policy_file:=nav_policy_sru_1p2.onnx max_linear:=1.2
```

Policies in `deployment_policies/`: `nav_policy.onnx` (SRU-Indoor), `nav_policy_sru_1p2.onnx` (SRU-1.2),
`nav_policy_sru_3p0.onnx` (SRU-3.0), and the depth encoder `vae_encoder.onnx`. Export your own with
`scripts/export_policy.py`.
