"""Nav2 for the Scout Mini in the running Gazebo (2026-11-14, map-based baseline). Run in the Nav2 container.
Pose = Gazebo ground truth (TF ground_truth_odom -> base_link from the simulator; map == ground_truth_odom).
Wheel command on /path_manager/path_manager_ros/nav_vel (the topic bridged to Gazebo, as the RL controller uses).
    ros2 launch nav2_scout.launch.py map:=/.../maps/office_doors12.yaml
"""
import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

HERE = os.path.dirname(os.path.abspath(__file__))
CMD = "/path_manager/path_manager_ros/nav_vel"


def generate_launch_description():
    params = os.path.join(HERE, "config", "nav2_scout.yaml")
    sim = {"use_sim_time": True}
    names = ["map_server", "controller_server", "planner_server", "behavior_server", "bt_navigator"]
    return LaunchDescription([
        DeclareLaunchArgument("map"),
        Node(package="tf2_ros", executable="static_transform_publisher", parameters=[sim],
             arguments=["--frame-id", "map", "--child-frame-id", "ground_truth_odom"]),
        ExecuteProcess(cmd=["python3", "-u", os.path.join(HERE, "depth_to_scan.py"), "--ros-args", "-p", "use_sim_time:=true"],
                       output="screen"),
        Node(package="nav2_map_server", executable="map_server", name="map_server", output="screen",
             parameters=[sim, {"yaml_filename": LaunchConfiguration("map")}]),
        Node(package="nav2_controller", executable="controller_server", output="screen", parameters=[params],
             remappings=[("cmd_vel", CMD)]),
        Node(package="nav2_planner", executable="planner_server", name="planner_server", output="screen", parameters=[params]),
        Node(package="nav2_behaviors", executable="behavior_server", name="behavior_server", output="screen",
             parameters=[params], remappings=[("cmd_vel", CMD)]),
        Node(package="nav2_bt_navigator", executable="bt_navigator", name="bt_navigator", output="screen", parameters=[params]),
        Node(package="nav2_lifecycle_manager", executable="lifecycle_manager", name="lifecycle_manager_navigation",
             output="screen", parameters=[sim, {"autostart": True, "node_names": names, "bond_timeout": 20.0}]),
    ])
