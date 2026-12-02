import os
import launch
import launch_ros

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch_ros.substitutions import FindPackageShare
from launch.substitutions import FindExecutable, PathJoinSubstitution
from launch.substitutions import LaunchConfiguration, Command
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    # Was 'scout_v2.xacro' (Scout 2.0 dimensions + B2W-era camera - see
    # sru_retrain/gazebo_scout_mini_adaptation/GAZEBO_ADAPTATION.md). Now points at
    # the corrected file with Scout Mini's real, confirmed dimensions and camera
    # mount, matching what the SRU policy was actually trained on.
    model_name = 'scout_mini_real.xacro'
    # model_path = os.path.join(get_package_share_directory('scout_description'), "urdf", model_name)
    # print(model_path)
    # vio_sensors / accel_limits switches, off by default (= the robot the policy was
    # trained with). See the header of scout_mini_real.xacro.
    robot_description_content = Command([
        PathJoinSubstitution([FindExecutable(name="xacro")]), " ",
        PathJoinSubstitution(
            [FindPackageShare("scout_description"), "urdf", model_name]
        ),
        " vio_sensors:=", LaunchConfiguration("vio_sensors"),
        " accel_limits:=", LaunchConfiguration("accel_limits"),
        " lin_accel:=", LaunchConfiguration("lin_accel"),
        " ang_accel:=", LaunchConfiguration("ang_accel"),
        " imu:=", LaunchConfiguration("imu"),
        " imu_gyro_std:=", LaunchConfiguration("imu_gyro_std"),
        " imu_gyro_bias:=", LaunchConfiguration("imu_gyro_bias"),
    ])
    # ParameterValue wrapper needed as of this file's switch to scout_mini_real.xacro:
    # ROS2's launch system tries to auto-detect whether a Command()-substitution
    # result should be parsed as YAML or treated as a plain string. scout_v2.xacro's
    # resolved output apparently never tripped this; scout_mini_real.xacro's does
    # ("Unable to parse the value of parameter robot_description as yaml"). This is
    # exactly the fix the error message itself points at - force it to be treated
    # as a string, not a robot_description content change.
    robot_description_content = ParameterValue(robot_description_content, value_type=str)

    return launch.LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='false',
            description='Use simulation clock if true'),
        DeclareLaunchArgument('vio_sensors', default_value='false',
            description='ZED2 stereo pair + IMU of the VIO test'),
        DeclareLaunchArgument('accel_limits', default_value='false',
            description='DiffDrive 1.0 m/s^2 / 1.0 rad/s^2 acceleration limits (training had none)'),
        DeclareLaunchArgument('lin_accel', default_value='1.0',
            description='with accel_limits: linear acceleration/deceleration limit (m/s^2)'),
        DeclareLaunchArgument('ang_accel', default_value='1.0',
            description='with accel_limits: angular acceleration/deceleration limit (rad/s^2)'),
        DeclareLaunchArgument('imu', default_value='false', description='base_link IMU (/imu, 200 Hz)'),
        DeclareLaunchArgument('imu_gyro_std', default_value='0.0', description='gyro z noise std (rad/s)'),
        DeclareLaunchArgument('imu_gyro_bias', default_value='0.0', description='gyro z bias mean (rad/s)'),

        launch.actions.LogInfo(msg='use_sim_time: '),
        launch.actions.LogInfo(msg=launch.substitutions.LaunchConfiguration('use_sim_time')),
        
        launch_ros.actions.Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            name='robot_state_publisher',
            output='screen',
            parameters=[{
                'use_sim_time': launch.substitutions.LaunchConfiguration('use_sim_time'),
                'robot_description':robot_description_content
            }]),
    ])
