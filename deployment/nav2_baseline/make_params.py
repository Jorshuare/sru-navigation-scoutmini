"""Nav2 parameters for the Scout Mini map-based baseline (2026-11-14): Nav2's own default file
(nav2_bringup/params/nav2_params.yaml, Jazzy 1.3.13) with ONLY the changes listed below, so the tuning is Nav2's.
    python3 make_params.py <nav2_params.yaml> config/nav2_scout.yaml
"""
import sys, yaml
p = yaml.safe_load(open(sys.argv[1]))
FOOT = "[[0.306, 0.290], [0.306, -0.290], [-0.306, -0.290], [-0.306, 0.290]]"  # Scout Mini 0.612 x 0.580 m
for k in list(p):
    if "ros__parameters" in p[k]:
        p[k]["ros__parameters"]["use_sim_time"] = True
# pose: simulator ground truth, as for the RL policy (no AMCL). map == ground_truth_odom (static identity TF).
bt = p["bt_navigator"]["ros__parameters"]
bt.update(global_frame="map", robot_base_frame="base_link", odom_topic="/ground_truth_odom")
cs = p["controller_server"]["ros__parameters"]
cs["odom_topic"] = "/ground_truth_odom"
m = cs["FollowPath"]
# speed limits = the RL policy's deployment limits (1.2 m/s, 2.523 rad/s; reverse 0.3 m/s as policy D);
# accelerations = the Gazebo drive limits used in every test (6 m/s^2, 15 rad/s^2 are the plugin caps; MPPI keeps
# Nav2's own smoother values below them)
# goal = a position only, as for the RL policy (the benchmark's goals carry no heading)
cs["general_goal_checker"].update(xy_goal_tolerance=0.25, yaw_goal_tolerance=6.3)
m.update(vx_max=1.2, vx_min=-0.3, wz_max=2.5, vx_std=0.3, wz_std=0.6, prune_distance=3.4)
m["CostCritic"]["consider_footprint"] = True  # near-square 0.61 x 0.58 m body, not a circle
for c, frame in (("local_costmap", "ground_truth_odom"), ("global_costmap", "map")):
    r = p[c][c]["ros__parameters"]
    r.pop("robot_radius", None); r["footprint"] = FOOT; r["global_frame"] = frame; r["use_sim_time"] = True
    r["inflation_layer"].update(inflation_radius=0.55, cost_scaling_factor=4.0)
loc = p["local_costmap"]["local_costmap"]["ros__parameters"]
loc.update(width=8, height=8)   # 1.2 m/s x 2.8 s MPPI horizon = 3.4 m ahead
# the forward depth camera as a planar scan (depth_to_scan.py); same range limits in both costmaps
loc["plugins"] = ["obstacle_layer", "inflation_layer"]; loc.pop("voxel_layer", None); loc.pop("static_layer", None)
src = dict(topic="/scan", max_obstacle_height=2.0, clearing=True, marking=True, data_type="LaserScan", inf_is_valid=True,
           raytrace_max_range=6.0, raytrace_min_range=0.0, obstacle_max_range=5.0, obstacle_min_range=0.0)
for c in ("local_costmap", "global_costmap"):
    p[c][c]["ros__parameters"]["obstacle_layer"] = dict(plugin="nav2_costmap_2d::ObstacleLayer", enabled=True,
                                                         observation_sources="scan", scan=dict(src))
# planner: Smac 2D (grid A*), footprint-inflated costs
p["planner_server"]["ros__parameters"]["GridBased"] = dict(plugin="nav2_smac_planner::SmacPlanner2D", tolerance=0.25,
                                                            allow_unknown=True, max_planning_time=2.0)
bh = p["behavior_server"]["ros__parameters"]
bh.update(local_frame="ground_truth_odom", global_frame="map", robot_base_frame="base_link",
          max_rotational_vel=2.5, min_rotational_vel=0.4, rotational_acc_lim=3.2)
keep = ["bt_navigator", "controller_server", "local_costmap", "global_costmap", "planner_server", "behavior_server"]
out = {k: p[k] for k in keep}
yaml.safe_dump(out, open(sys.argv[2], "w"), default_flow_style=False, sort_keys=False)
print("written", sys.argv[2])
