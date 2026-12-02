# Copyright (c) 2022-2025, Fan Yang and Per Frivik, ETH Zurich.
# All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Reward functions for navigation tasks.

These functions can be passed to :class:`isaaclab.managers.RewardTermCfg`
to specify the reward function and its parameters.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg

from navigation_template.mdp.navigation.goal_commands import RobotNavigationGoalCommand

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def action_rate_l1(env: "ManagerBasedRLEnv") -> torch.Tensor:
    """Penalize the rate of change of the actions using L1 kernel."""
    return torch.sum(torch.abs(env.action_manager.action - env.action_manager.prev_action), dim=1)


def action_curvature(env: "ManagerBasedRLEnv") -> torch.Tensor:
    """Penalize the discrete curvature of the action trajectory (v6, 2026-08-24).

    Not in the original SRU/B2W reward set - added after finding a real
    wheeled-legged robot project (Go2-W, arXiv 2606.21387) uses exactly this
    term, weighted more heavily than its own action-rate term. Formula
    (their Table 3 / CAPS-style curvature):

        rate_t = action_t - action_{t-1}            (first difference)
        jerk_t = rate_t - rate_{t-1}                 (second difference)
        curvature = |jerk_t| / (1 + rate_t^2)^1.5

    The denominator is the point: it SHRINKS the penalty as rate grows, so a
    large but steady motion (constant rate) costs little, while only a sharp
    change in rate (true abruptness) is punished - a structurally different,
    gentler shape than action_rate_l2's plain squared delta (confirmed on
    real logged data: this formula's p95/median spread is ~4x, vs
    action_rate_l2's ~104x - it's not trying to crush rare spikes, it's
    trying to isolate genuine direction-reversal jerk specifically).

    Needs second-order state (jerk requires the PREVIOUS rate, not just the
    previous action) that nothing else in this codebase tracks, so a
    per-env rate buffer is kept on the env object itself. Reset-safety: for
    any env whose episode just started (episode_length_buf <= 1), the
    buffered previous rate is zeroed first so a stale rate from a finished
    episode never leaks into this one's jerk computation.
    """
    action = env.action_manager.action
    prev_action = env.action_manager.prev_action
    rate = action - prev_action

    if not hasattr(env, "_action_curvature_prev_rate"):
        env._action_curvature_prev_rate = torch.zeros_like(rate)
    prev_rate = env._action_curvature_prev_rate.clone()

    just_reset = env.episode_length_buf <= 1
    prev_rate[just_reset] = 0.0

    jerk = rate - prev_rate
    env._action_curvature_prev_rate = rate.detach().clone()

    curvature = torch.abs(jerk) / (1.0 + rate.square()).pow(1.5)
    return torch.sum(curvature, dim=1)


def lateral_movement(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Reward the agent for moving laterally using L1-Kernel.

    Args:
        env: The learning environment.
        asset_cfg: The name of the robot asset.

    Returns:
        Dense reward [0, +1] based on the lateral velocity.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    # compute the reward
    lateral_velocity = asset.data.root_lin_vel_b[:, 1]
    reward = torch.abs(lateral_velocity)
    return reward


def rot_movement(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Reward the agent for rotating around the z-axis using an L2-Kernel.

    Args:
        env: The learning environment.
        asset_cfg: The name of the robot asset.

    Returns:
        Dense reward [0, +1] based on the rotational velocity.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    rot_vel_norm = torch.norm(asset.data.root_ang_vel_b, dim=1)
    return rot_vel_norm


def reach_goal_xyz(
    env: ManagerBasedRLEnv,
    command_name: str,
    sigmoid: float,
    T_r: float,
    probability: float,
    flat: bool,
    ratio: bool,
) -> torch.Tensor:
    """Reward goal reaching with configurable sigmoid shaping.

    Args:
        env: The learning environment.
        command_name: Name of the goal command.
        sigmoid: Sigmoid parameter for shaping.
        T_r: Time reward scaling factor.
        probability: Probability of random sampling.
        flat: Whether to only consider xy error (ignore z).
        ratio: Whether to scale by travel distance ratio.

    Returns:
        Dense reward based on distance to goal.
    """
    goal_cmd_generator: RobotNavigationGoalCommand = env.command_manager._terms[command_name]

    t = env.episode_length_buf
    T = env.max_episode_length

    if flat:
        xyz_error = torch.norm(goal_cmd_generator._get_unscaled_command()[:, :2], dim=1)
    else:
        xyz_error = torch.norm(goal_cmd_generator._get_unscaled_command(), dim=1)

    reward = 1 / (1 + torch.square(xyz_error / sigmoid)) / T_r

    timeup_mask = t > (T - goal_cmd_generator.required_time_at_goal_in_steps)
    random_mask = torch.rand_like(t.float()) < probability
    timeup_mask = torch.logical_or(timeup_mask, random_mask)

    arrive_mask = goal_cmd_generator.time_at_goal > 0.0
    reward_mask = torch.logical_or(timeup_mask, arrive_mask)

    if ratio:
        # Calculate the travel distance ratio relative to the initial goal distance
        travel_distance = torch.max(
            goal_cmd_generator.distance_traveled, goal_cmd_generator.initial_distance_to_goal
        )
        travel_distance_ratio = goal_cmd_generator.initial_distance_to_goal / (travel_distance + 1e-6)
    else:
        travel_distance_ratio = torch.ones_like(reward)

    reward = reward * reward_mask.float() * travel_distance_ratio

    return reward


def progress_to_goal(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Reward net progress (distance closed) toward the goal this step.

    Added 2026-08-20: a dense, per-step signal active on every step -
    unlike reach_goal_xyz (backing reach_goal_xy_soft/tight), which is
    masked to fire only near episode end, once already at the goal, or on
    a random 1% sample of steps (confirmed by reading its source - the
    `timeup_mask`/`arrive_mask`/`random_mask` gating). For ~99% of a
    typical episode, reach_goal_xyz contributes exactly zero, leaving only
    movement-penalty terms (action_l2, action_rate_l1, rot_movement,
    backward_movement_penalty) with real per-step gradient - all of which
    push toward LESS motion, with nothing pushing toward the goal. This
    term fixes that gap directly.

    Formula: previous_distance_to_goal - distance_to_goal, i.e. positive
    when the robot got closer to the goal this step, negative when it
    moved away - this implicitly covers reversing/circling/stalling
    without needing a separate penalty for each.

    Returns:
        Signed progress in meters this step (use with a positive weight).
    """
    goal_cmd_generator: RobotNavigationGoalCommand = env.command_manager._terms[command_name]
    return goal_cmd_generator.previous_distance_to_goal - goal_cmd_generator.distance_to_goal


def backward_movement_penalty(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Small penalty for backward movement as a regularization term.

    Args:
        env: The learning environment.
        asset_cfg: The name of the robot asset.

    Returns:
        Penalty [0, +1] based on backward velocity (to be used with negative weight).
    """
    asset: Articulation = env.scene[asset_cfg.name]
    # compute the penalty
    forward_velocity = asset.data.root_lin_vel_b[:, 0]
    # Only penalize negative forward velocity (backward movement)
    backward_velocity = torch.clamp(-forward_velocity, min=0.0, max=1.0)
    return backward_velocity


def obstacle_clearance_penalty(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner_critic"),
    safe_distance: float = 0.75,
    obstacle_height_threshold: float = 0.15,
    search_radius: float = 2.0,
) -> torch.Tensor:
    """Dense hinge penalty for being close to a nearby raised obstacle -
    added 2026-09-16 to directly address `base_contact` (the dominant
    remaining failure mode: 41-44% of episodes in v9/v10, concentrated on
    small_obstacles/maze/non_maze - diagnose_v8_base_contact_by_terrain.py).

    The ONLY existing collision-related signal until now was
    `episode_termination` (-50, env_cfg_base.py), which fires once, AFTER
    contact has already happened - a sparse, purely terminal penalty that
    can only teach "don't do whatever I did right before that arrived",
    not "steer away from what's nearby". Real literature on RL collision
    avoidance converges on the same fix: a dense, distance-based proximity
    penalty that fires BEFORE contact (e.g. arXiv:2002.04109 "On Reward
    Shaping for Mobile Robot Navigation"; arXiv:2408.14183 "Robot
    Navigation with Entity-Based Collision Avoidance"; TTC-force reward
    shaping, AAMAS 2023) - this is that term.

    Method: reuses the EXISTING height_scanner_critic sensor (a 51x51 grid,
    0.2m resolution over 10x10m, robot-yaw-aligned, already used by
    mdp.height_scan_feat for the critic's terrain-awareness observation -
    not a new sensor) rather than adding new sensing infrastructure.
    For each ray hit, height above a LOCAL ground reference (the per-env
    MEDIAN hit height across the whole grid, not a fixed/global value) is
    computed - the median is robust to a minority of the grid being
    obstacle-covered, and critically, adapts correctly to a genuinely
    sloped local baseline (the slope terrain) instead of misreading a
    legitimate downhill/uphill grade as an "obstacle" the way a fixed
    absolute-height threshold would. Points sticking up more than
    `obstacle_height_threshold` above that local median (reusing
    SMALL_OBSTACLE_WALL_HEIGHT=0.15m, small_obstacles_config.py's own real,
    grounded ground-clearance-derived value - not a new guess) within
    `search_radius` of the robot count as "nearby obstacle" candidates; the
    penalty is a hinge on the distance to the CLOSEST one:

        penalty = clamp(safe_distance - min_obstacle_distance, min=0)

    Zero once the nearest qualifying obstacle is farther than
    `safe_distance`, growing linearly as the robot gets closer - same hinge
    shape. safe_distance=0.75m
    is a reasoned starting point (Scout Mini's own chassis half-diagonal is
    ~0.37m, 0.75m gives roughly double that as a reaction margin), NOT
    empirically calibrated - same flagged-uncalibrated status as every
    other new constant in this project, check against this run's own real
    Episode_Reward/obstacle_clearance_penalty log once it exists.
    """
    sensor = env.scene.sensors[sensor_cfg.name]
    hit_pos = sensor.data.ray_hits_w  # (N, R, 3)
    sensor_pos = sensor.data.pos_w  # (N, 3)

    hit_xy = hit_pos[..., :2]
    hit_z = hit_pos[..., 2]

    # Downward distance from sensor to each hit point - smaller means the
    # ground/obstacle surface there is CLOSER to (taller under) the sensor.
    downward_dist = sensor_pos[:, 2:3] - hit_z  # (N, R)

    # Local (per-env) ground reference - robust median across the grid,
    # adapts to sloped terrain automatically instead of assuming flat.
    local_ground = torch.median(downward_dist, dim=1, keepdim=True).values  # (N, 1)
    height_above_local_ground = local_ground - downward_dist  # (N, R), positive = sticks up

    obstacle_mask = height_above_local_ground > obstacle_height_threshold

    horiz_dist = torch.norm(hit_xy - sensor_pos[:, :2].unsqueeze(1), dim=-1)  # (N, R)
    within_radius = horiz_dist <= search_radius

    candidate_mask = obstacle_mask & within_radius
    masked_dist = torch.where(candidate_mask, horiz_dist, torch.full_like(horiz_dist, float("inf")))
    min_obstacle_dist = masked_dist.min(dim=1).values  # (N,), +inf if nothing qualifies nearby

    return torch.clamp(safe_distance - min_obstacle_dist, min=0.0)


def local_hazard_mask(hits_z: torch.Tensor, grid: int, k_raise: int = 5, k_drop: int = 11,
                      raise_thr: float = 0.06, drop_thr: float = 0.15) -> torch.Tensor:
    """(N, grid*grid) scan heights -> (N, grid*grid) hazard mask (added
    2026-09-30, v20). A point is RAISED if > raise_thr above the median of its
    own k_raise x k_raise neighbourhood, a DROP if > drop_thr below the median
    of its k_drop x k_drop neighbourhood. A median filter leaves planes and
    ramps unchanged, so slopes are never flagged, while obstacles narrower
    than the window stand out. Tested in test_clearance_rule_cpu.py on 18
    synthetic cases from the real terrain dimensions (7.5-22.5 cm pillars,
    0.2 m poles, 0.8 m bars, 1.5 m walls, trenches, 15-35% grades, ramps):
    18/18 correct vs 7/15 for the old whole-scan-median rule, which flagged
    25-35% uphills as obstacles and missed obstacles below 15 cm."""
    z = hits_z.view(-1, 1, grid, grid)

    def med(k):
        p = k // 2
        zp = torch.nn.functional.pad(z, (p, p, p, p), mode="replicate")
        win = zp.unfold(2, k, 1).unfold(3, k, 1)  # (N, 1, G, G, k, k)
        return win.reshape(z.shape[0], grid, grid, -1).median(dim=-1).values

    zz = z[:, 0]
    return (((zz - med(k_raise)) > raise_thr) | ((zz - med(k_drop)) < -drop_thr)).view(z.shape[0], -1)


def obstacle_clearance_penalty_local(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner_critic"),
    safe_distance: float = 0.75,
    search_radius: float = 2.0,
) -> torch.Tensor:
    """obstacle_clearance_penalty with the corrected hazard detection
    (local_hazard_mask) - same hinge: clamp(safe_distance - distance to the
    nearest hazard within search_radius, min=0). Added 2026-09-30 (v20)."""
    sensor = env.scene.sensors[sensor_cfg.name]
    hits = sensor.data.ray_hits_w
    grid = int(round(hits.shape[1] ** 0.5))
    z = torch.nan_to_num(hits[..., 2], nan=0.0, posinf=0.0, neginf=0.0)
    hazard = local_hazard_mask(z, grid)
    robot_xy = env.scene["robot"].data.root_pos_w[:, None, :2]
    d = (torch.nan_to_num(hits[..., :2]) - robot_xy).norm(dim=-1)
    d = torch.where(hazard & (d <= search_radius), d, torch.full_like(d, float("inf")))
    nearest = d.min(dim=1).values
    return torch.clamp(safe_distance - nearest, min=0.0)


def path_in_view(
    env: ManagerBasedRLEnv,
    camera_cfg: SceneEntityCfg = SceneEntityCfg("raycast_camera"),
    action_name: str = "velocity_command",
    horizon: tuple[float, float] = (0.4, 1.6),
    num_times: int = 7,
    half_width: float = 0.25,
    min_forward_speed: float = 0.1,
    base_height: float = 0.18,
) -> torch.Tensor:
    """'Look where you're going' (added 2026-09-30, v23): fraction (0..1) of the
    ground the rover is about to drive over that lies inside the depth
    camera's field of view.

    Path: the CURRENT commanded (v, omega) integrated as a unicycle over
    `horizon` seconds (num_times samples), at the centre line and +-half_width
    to either side, on the ground plane under the rover (body frame
    z = -base_height, so it follows slopes). In view = in front of the camera,
    inside its real intrinsics (|y/x| <= cx/fx, |z/x| <= cy/fy, x fwd / y left
    / z up camera frame) and within max_distance. Occlusion is ignored.
    When not driving forward (v < min_forward_speed) the same test is applied
    to a fixed patch 0.5-1.5 m straight ahead, so the value is always in [0,1]
    whatever the motion - it only shapes where the camera looks, never how
    fast or whether the rover drives. Training-time reward only."""
    from isaaclab.utils.math import quat_apply, quat_apply_inverse

    robot = env.scene["robot"]
    cam = env.scene.sensors[camera_cfg.name]
    vw = env.action_manager.get_term(action_name).processed_actions[:, :2]
    v, w = vw[:, 0], vw[:, 1]
    moving = v >= min_forward_speed
    n = v.shape[0]
    t = torch.linspace(horizon[0], horizon[1], num_times, device=v.device)[None, :]  # (1, T)
    v_ = torch.where(moving, v, torch.ones_like(v))[:, None]
    w_ = torch.where(moving, w, torch.zeros_like(w))[:, None]
    small = w_.abs() < 1e-3
    w_safe = torch.where(small, torch.ones_like(w_), w_)
    x = torch.where(small, v_ * t, v_ / w_safe * torch.sin(w_safe * t))
    y = torch.where(small, torch.zeros_like(x), v_ / w_safe * (1 - torch.cos(w_safe * t)))
    th = torch.where(small, torch.zeros_like(x), w_safe * t)
    # fixed patch straight ahead when not driving forward: 0.5-1.5 m
    x_fix = torch.linspace(0.5, 1.5, num_times, device=v.device)[None, :].expand(n, -1)
    x = torch.where(moving[:, None], x, x_fix)
    y = torch.where(moving[:, None], y, torch.zeros_like(y))
    th = torch.where(moving[:, None], th, torch.zeros_like(th))
    pts = []
    for off in (-half_width, 0.0, half_width):
        pts.append(torch.stack([x - off * torch.sin(th), y + off * torch.cos(th), torch.full_like(x, -base_height)], -1))
    p_b = torch.cat(pts, dim=1)  # (N, 3T, 3)
    K = p_b.shape[1]
    q = robot.data.root_quat_w[:, None, :].expand(n, K, 4).reshape(-1, 4)
    p_w = quat_apply(q, p_b.reshape(-1, 3)).view(n, K, 3) + robot.data.root_pos_w[:, None, :]
    cq = cam.data.quat_w_world[:, None, :].expand(n, K, 4).reshape(-1, 4)
    d = quat_apply_inverse(cq, (p_w - cam.data.pos_w[:, None, :]).reshape(-1, 3)).view(n, K, 3)
    Kmat = cam.data.intrinsic_matrices
    hx = (Kmat[:, 0, 2] / Kmat[:, 0, 0])[:, None]
    hz = (Kmat[:, 1, 2] / Kmat[:, 1, 1])[:, None]
    xf = d[..., 0].clamp(min=1e-6)
    inside = (d[..., 0] > 0.05) & ((d[..., 1] / xf).abs() <= hx) & ((d[..., 2] / xf).abs() <= hz) \
        & (d.norm(dim=-1) <= float(cam.cfg.max_distance))
    return inside.float().mean(dim=1)
