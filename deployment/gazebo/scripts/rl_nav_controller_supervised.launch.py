# 2026-11-12 SUPERVISED copy of rl_nav_controller.launch.py (INDOOR_ROBUSTNESS_PLAN Step 2a).
# Identical, except: (1) the controller output /path_manager/path_manager_ros/nav_vel is remapped to /policy_cmd;
# (2) nav_supervisor.py is started and is the ONLY publisher of /path_manager/path_manager_ros/nav_vel.
# Extra args: supervisor_mode:=stop|monitor (default stop), reverse_limit:=true|false (default true),
# max_reverse (default 0.3 m/s), max_reverse_time (default 1.5 s; 0 = pure speed clamp).
# Launch by path: ros2 launch <this file> sim:=true ... ; the original launch file is unchanged.
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration, PythonExpression, PathJoinSubstitution
from launch.conditions import IfCondition
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource

def generate_launch_description():
    # ----------------------------------------------------------------------------
    # 1. Declare a 'sim' argument (default = 'false' = no simulation)
    # ----------------------------------------------------------------------------
    sim_arg = DeclareLaunchArgument(
        'sim',
        default_value='false',
        description='If "true", run in simulation mode. If "false", run on real hardware.'
    )
    sim = LaunchConfiguration('sim')  # will be either 'true' or 'false'


    # 2026-10-05: choose another ONNX file in deployment_policies/ (e.g. nav_policy_v5steerfix.onnx)
    policy_file_arg = DeclareLaunchArgument('policy_file', default_value='',
                                            description='ONNX file in deployment_policies/ to run instead of the default.')
    policy_file = LaunchConfiguration('policy_file')

    # 2026-10-18: expose the node's --max_linear/--max_angular overrides (previously
    # only reachable by running the executable directly, bypassing this launch file).
    # Needed because constants.MAX_LINEAR_VELOCITY/MAX_ANGULAR_VELOCITY (3.0 m/s,
    # 2.523 rad/s) do NOT auto-match a speed-capped policy_file's own trained limits -
    # e.g. v5steerfix_lin12 (1.2 m/s, angular unchanged) or v5steerfix_slow (1.2 m/s,
    # 1.0 rad/s) - leaving these blank keeps today's default (hardcoded constants).
    max_linear_arg = DeclareLaunchArgument('max_linear', default_value='',
                                            description='Override |v| clamp (m/s) - match policy_file\'s trained limit.')
    max_linear = LaunchConfiguration('max_linear')
    max_angular_arg = DeclareLaunchArgument('max_angular', default_value='',
                                            description='Override |omega| clamp (rad/s) - match policy_file\'s trained limit.')
    max_angular = LaunchConfiguration('max_angular')

    # 2026-10-29: expose the node's --no_filter. Training applies the clamped action
    # directly, with no smoothing; the node's low-pass filter (constants.LOW_PASS_FILTER_COEF
    # 0.9/0.5) lagged turn commands in Gazebo and made the policy weave. Default true =
    # as trained; no_filter:=false restores the filter used before this date.
    no_filter_arg = DeclareLaunchArgument('no_filter', default_value='true',
                                          description='If "true", send the policy command without the low-pass filter (as in training).')
    no_filter = LaunchConfiguration('no_filter')

    # 2026-11-01: expose the node's --angular_gain (policy omega x gain before publishing; 1.0 = unchanged).
    angular_gain_arg = DeclareLaunchArgument('angular_gain', default_value='1.0',
                                             description='Scale the policy turn command sent to the robot (after the clamp).')
    angular_gain = LaunchConfiguration('angular_gain')

    # ----------------------------------------------------------------------------
    # 2. Declare a 'launch_zed' argument (default = 'false' = do not launch ZED)
    # ----------------------------------------------------------------------------
    launch_zed_arg = DeclareLaunchArgument(
        'launch_zed',
        default_value='false',
        description='If "true", launch the ZED camera. If "false", do not launch ZED camera.'
    )
    launch_zed = LaunchConfiguration('launch_zed')  # will be either 'true' or 'false'

    # ----------------------------------------------------------------------------
    # 2. Package names
    # ----------------------------------------------------------------------------
    joy_package_name = 'joy'
    rl_navigation_package_name = 'rl_nav_controller'

    # ----------------------------------------------------------------------------
    # 3. Joy node (always launched)
    # ----------------------------------------------------------------------------
    joy_node = Node(
        package=joy_package_name,
        executable='game_controller_node',
        name='joy_rsl',
        output='screen',
        remappings=[
            ('/joy', 'rsl_joy'),
            ('/joy_vel', 'rsl_joy_vel'),
        ],
        parameters=[{
            'autorepeat_rate': 50.0
        }]
    )

    # ----------------------------------------------------------------------------
    # 4. ZED camera launch (only if launch_zed=='true')
    # ----------------------------------------------------------------------------
    zed_launch_camera = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([
                FindPackageShare('zed_wrapper'),
                'launch',
                'zed_camera.launch.py'
            ])
        ]),
        launch_arguments={
            'camera_model': 'zedx'
        }.items(),
        condition=IfCondition(launch_zed)  # only include when launch_zed == 'true'
    )

    # ----------------------------------------------------------------------------
    # 5. Static tf publisher (always launched to publish base_link → zed_camera_link)
    # ----------------------------------------------------------------------------
    static_tf_node = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        output="screen",
        arguments=[
            "0.06", "0.0", "0.257",
            "0", "0", "0",
            "base_link", "zed_camera_link"
        ],
    )

    # ----------------------------------------------------------------------------
    # 6. RL‐navigation node (always launched, but use_sim_time follows 'sim')
    # ----------------------------------------------------------------------------
    # The node subscribes to the real-robot LIO odometry topic
    # ('/dlio/odom_node/odom') by default. In sim there is no dlio node - so
    # remap the subscription in sim mode. On real hardware (sim:=false) this
    # remaps the topic to itself, i.e. a no-op.
    #
    # DIAGNOSTIC CHANGE (temporary, per explicit instruction): was
    # '/odom' (Gazebo's wheel-integrated DiffDrive odometry) - now
    # '/ground_truth_odom' (Gazebo's OdometryPublisher, immune to wheel slip).
    # Root-cause investigation found /odom's HEADING estimate diverging from
    # ground truth by up to 225 degrees during a real test (wheel-integrated
    # odometry accumulates rotation error from the confirmed skid-steer scrub
    # effect, then that wrong heading corrupts ALL subsequent position
    # integration via cos/sin of the wrong heading - not just a magnitude
    # error). Confirmed the ENTIRE rest of this SRU stack - training
    # (asset.data.root_pos_w/root_quat_w, real IsaacLab/PhysX ground truth,
    # read directly from observations.py/goal_commands.py) and B2W's own prior
    # real deployment (DLIO real hardware / ground-truth model pose in Gazebo,
    # confirmed via b2w_gz_bridge.yaml) - has NEVER used wheel-integrated
    # dead-reckoning for orientation. This switch tests whether that mismatch
    # is the actual root cause of the erratic navigation, separate from
    # whatever the final real-hardware odometry source ends up being.
    odom_topic_remap = PythonExpression([
        "'/ground_truth_odom' if '", sim, "' == 'true' else '/dlio/odom_node/odom'"
    ])

    rl_navigation_node = Node(
        package='rl_nav_controller',
        executable='rl_nav_controller',  # or the actual executable name
        name='rl_nav_controller',
        output='screen',
        parameters=[{
            'use_sim_time': sim
        }],
        remappings=[
            ('/dlio/odom_node/odom', odom_topic_remap),
            ('/path_manager/path_manager_ros/nav_vel', '/policy_cmd'),  # SUPERVISED: output goes to the supervisor
        ],
        arguments=[
            # This PythonExpression will expand to "--sim" if sim=="true", or "" otherwise.
            PythonExpression([
                "'",
                sim,
                "' == 'true' and '--sim' or ''"
            ]),
            PythonExpression([
                "'",
                policy_file,
                "' and '--policy_file=", policy_file, "' or ''"
            ]),
            PythonExpression([
                "'",
                max_linear,
                "' and '--max_linear=", max_linear, "' or ''"
            ]),
            PythonExpression([
                "'",
                max_angular,
                "' and '--max_angular=", max_angular, "' or ''"
            ]),
            PythonExpression([
                "'",
                no_filter,
                "' == 'true' and '--no_filter' or ''"
            ]),
            PythonExpression([
                "'--angular_gain=", angular_gain, "'"
            ])
        ]
    )

    # ----------------------------------------------------------------------------
    # 7. Assemble LaunchDescription
    # ----------------------------------------------------------------------------
    supervisor_mode_arg = DeclareLaunchArgument('supervisor_mode', default_value='stop',
                                                description='stop: halt on a stuck/looping event; monitor: log only')
    reverse_limit_arg = DeclareLaunchArgument('reverse_limit', default_value='true',
                                              description='cap reverse at 0.3 m/s and 1.5 s continuous')
    max_reverse_arg = DeclareLaunchArgument('max_reverse', default_value='0.3', description='reverse speed cap (m/s)')
    supervisor_log_arg = DeclareLaunchArgument(
        'supervisor_log', default_value=os.path.expanduser('~/.ros/sru_scoutmini/supervisor_events.csv'),
        description='CSV file for supervisor events')
    max_reverse_time_arg = DeclareLaunchArgument('max_reverse_time', default_value='1.5',
                                                 description='continuous reverse allowed (s); 0 = no block, pure speed clamp')
    motion_topic = PythonExpression(["'/ground_truth_odom' if '", sim, "' == 'true' else '/zed2/zed_node/odom'"])
    supervisor_node = ExecuteProcess(
        cmd=['python3', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nav_supervisor.py'),
             ['--mode=', LaunchConfiguration('supervisor_mode')],
             ['--reverse_limit=', LaunchConfiguration('reverse_limit')],
             ['--max_reverse=', LaunchConfiguration('max_reverse')],
             ['--max_reverse_time=', LaunchConfiguration('max_reverse_time')],
             ['--log=', LaunchConfiguration('supervisor_log')],
             ['--motion_topic=', motion_topic]],
        output='screen')

    return LaunchDescription([
        # 1) declare arguments
        sim_arg,
        policy_file_arg,
        max_linear_arg,
        max_angular_arg,
        no_filter_arg,
        angular_gain_arg,
        launch_zed_arg,
        supervisor_mode_arg,
        reverse_limit_arg,
        max_reverse_arg,
        supervisor_log_arg,
        max_reverse_time_arg,

        # 2) always-launch nodes
        joy_node,
        static_tf_node,
        rl_navigation_node,
        supervisor_node,

        # 3) conditionally include ZED launch only when launch_zed == 'true'
        zed_launch_camera,
    ])
