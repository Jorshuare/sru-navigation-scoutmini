# Copyright (c) 2022-2025, Fan Yang and Per Frivik, ETH Zurich.
# All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Common functions that can be used to activate certain terminations.

The functions can be passed to the :class:`isaaclab.managers.TerminationTermCfg` object to enable
the termination introduced by the function.
"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_inv, yaw_quat, quat_mul, euler_xyz_from_quat

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from navigation_template.mdp.navigation.goal_commands import RobotNavigationGoalCommand


def euler_xyz_from_quat_wrapped(quat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert quaternion to Euler angles (XYZ convention) with wrapping to [-pi, pi].

    Args:
        quat: Quaternion tensor of shape (..., 4) in (w, x, y, z) format.

    Returns:
        Tuple of (roll, pitch, yaw) tensors.
    """
    roll, pitch, yaw = euler_xyz_from_quat(quat)
    # Wrap to [-pi, pi]
    roll = torch.remainder(roll + torch.pi, 2 * torch.pi) - torch.pi
    pitch = torch.remainder(pitch + torch.pi, 2 * torch.pi) - torch.pi
    yaw = torch.remainder(yaw + torch.pi, 2 * torch.pi) - torch.pi
    return roll, pitch, yaw


def time_out_navigation(
    env: "ManagerBasedRLEnv",
    goal_cmd_name: str = "robot_goal",
    distance_threshold: float = 0.5
) -> torch.Tensor:
    """Terminate the episode when the episode length exceeds the maximum episode length.

    This also tracks success metrics by checking if the robot reached the goal before timeout.
    """
    from navigation_template.mdp.navigation.goal_commands import RobotNavigationGoalCommand

    goal_cmd_generator: RobotNavigationGoalCommand = env.command_manager._terms[goal_cmd_name]

    termination = env.episode_length_buf >= env.max_episode_length

    env_ids = torch.where(termination)[0]

    distance_goal = torch.norm(goal_cmd_generator._get_unscaled_command()[:, :2], dim=1)

    # update time at goal
    goal_cmd_generator.time_at_goal[distance_goal < distance_threshold] += 1 * env.step_dt

    if env_ids.numel() > 0:  # Check if env_ids is not empty
        success_masks = goal_cmd_generator.time_at_goal > 0.0
        value_buffer = torch.zeros_like(distance_goal)  # init with 0: Fail
        value_buffer[success_masks] = 1.0  # Success
        goal_cmd_generator.goal_reached_buffer.add(value_buffer, env_ids)

    return termination


def illegal_contact_navigation(
    env: "ManagerBasedRLEnv",
    threshold: float,
    sensor_cfg: SceneEntityCfg,
    goal_cmd_name: str = "robot_goal",
) -> torch.Tensor:
    """Terminate when the contact force on the sensor exceeds the force threshold."""
    from navigation_template.mdp.navigation.goal_commands import RobotNavigationGoalCommand

    # extract the used quantities (to enable type-hinting)
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history
    goal_cmd_generator: RobotNavigationGoalCommand = env.command_manager._terms[goal_cmd_name]

    termination = torch.any(
        torch.max(torch.norm(net_contact_forces[:, :, sensor_cfg.body_ids], dim=-1), dim=1)[0] > threshold, dim=1
    )

    env_ids = torch.where(termination)[0]

    if env_ids.numel() > 0:  # Check if env_ids is not empty
        goal_cmd_generator.goal_reached_buffer.add(torch.zeros_like(termination, dtype=torch.float), env_ids)

    return termination


def large_angle_termination_navigation(
    env: "ManagerBasedRLEnv",
    threshold: float,
    goal_cmd_name: str = "robot_goal",
) -> torch.Tensor:
    """Terminate when the robot exceeds a pitch or roll angle threshold."""
    from navigation_template.mdp.navigation.goal_commands import RobotNavigationGoalCommand

    goal_cmd_generator: RobotNavigationGoalCommand = env.command_manager._terms[goal_cmd_name]

    # degree to rad
    threshold_rad = threshold * torch.pi / 180.0

    robot = env.scene["robot"]
    yaw_q = yaw_quat(robot.data.root_quat_w)
    base_quat_b = quat_mul(quat_inv(yaw_q), robot.data.root_quat_w)
    robot_roll, robot_pitch, _ = euler_xyz_from_quat_wrapped(base_quat_b)

    termination = torch.logical_or(torch.abs(robot_pitch) > threshold_rad, torch.abs(robot_roll) > threshold_rad)

    env_ids = torch.where(termination)[0]

    if env_ids.numel() > 0:  # Check if env_ids is not empty
        goal_cmd_generator.goal_reached_buffer.add(torch.zeros_like(termination, dtype=torch.float), env_ids)

    return termination


def at_goal_navigation(
    env: "ManagerBasedRLEnv",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    distance_threshold: float = 0.5,
    goal_cmd_name: str = "robot_goal",
) -> torch.Tensor:
    """Terminate the episode when the goal is reached.

    Args:
        env: The learning environment.
        asset_cfg: The name of the robot asset.
        distance_threshold: The distance threshold to the goal.
        goal_cmd_name: The name of the goal command term.

    Returns:
        Boolean tensor indicating whether the goal is reached.
    """
    from navigation_template.mdp.navigation.goal_commands import RobotNavigationGoalCommand

    # Extract the used quantities
    asset: Articulation = env.scene[asset_cfg.name]
    goal_cmd_generator: RobotNavigationGoalCommand = env.command_manager._terms.get(goal_cmd_name)

    # Calculate distance to goal
    xy_error = torch.norm(goal_cmd_generator._get_unscaled_command()[:, :2], dim=1)

    # Check conditions for termination
    at_goal = xy_error < distance_threshold

    # already at goal
    already_at_goal = goal_cmd_generator.time_at_goal > 0.0
    at_goal = torch.logical_or(at_goal, already_at_goal)

    # Update the time at goal in steps
    goal_cmd_generator.time_at_goal_in_steps[at_goal] += 1  # Increment if at goal

    # Determine if termination condition is met
    termination = goal_cmd_generator.time_at_goal_in_steps > goal_cmd_generator.required_time_at_goal_in_steps

    # Update goal reached buffer if termination condition is met
    env_ids = torch.where(termination)[0]
    if env_ids.numel() > 0:  # Check if any environments have met the termination condition
        goal_cmd_generator.goal_reached_buffer.add(torch.ones_like(termination, dtype=torch.float), env_ids)

    return termination


def hole_depth(
    env: "ManagerBasedRLEnv",
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner_critic"),
    center_radius: float = 0.3,
    ring_radii: tuple[float, float] = (1.2, 2.0),
    num_sectors: int = 8,
) -> torch.Tensor:
    """How far the robot sits below ground that encloses it on two OPPOSITE
    sides (m, per env) - the statistic fell_into_hole thresholds.

    The ring (ring_radii) around the robot is split into num_sectors angular
    sectors; each sector's median ground height is taken relative to the
    median ground directly under the robot (within center_radius). For each
    pair of opposite sectors the smaller of the two rises counts, and the
    result is the largest such pair. So a pit or a trench (banks on both
    sides) scores high, while a single wall/cliff on one side, a slope face
    (uphill one way, downhill the other), a thin pole (a few rays in one
    sector) or a narrow bridge (lower along the trench) scores low. The
    result is additionally capped by how far the robot's ground sits below
    the median of the whole scanner window, so a narrow gap between two tall
    obstacles (floor = typical ground) scores low too.
    """
    sensor = env.scene.sensors[sensor_cfg.name]
    hits = torch.nan_to_num(sensor.data.ray_hits_w, nan=0.0, posinf=0.0, neginf=0.0)  # (N, R, 3)
    rel_xy = hits[..., :2] - sensor.data.pos_w[:, None, :2]
    r = torch.linalg.norm(rel_xy, dim=-1)  # (N, R)
    z = hits[..., 2]

    z_center = torch.nanmedian(torch.where(r <= center_radius, z, torch.nan), dim=1).values
    ring = (r >= ring_radii[0]) & (r <= ring_radii[1])
    angle = torch.atan2(rel_xy[..., 1], rel_xy[..., 0])
    sector = ((angle + torch.pi) / (2 * torch.pi) * num_sectors).long().clamp(max=num_sectors - 1)
    rise = torch.stack(
        [torch.nanmedian(torch.where(ring & (sector == s), z, torch.nan), dim=1).values for s in range(num_sectors)],
        dim=1,
    ) - z_center[:, None]  # (N, num_sectors)
    half = num_sectors // 2
    pair_rise = torch.minimum(rise[:, :half], rise[:, half:])
    enclosed = torch.nan_to_num(pair_rise, nan=0.0).max(dim=1).values
    # The robot must also sit well BELOW the typical ground of the whole
    # scanner window (10x10 m median). Without this, driving through a
    # narrow gap between two tall obstacles also reads as "enclosed on two
    # opposite sides" - verification on v14's non_maze/small_obstacles mix
    # (2026-09-28) showed exactly those false detections. In a pit/trench
    # the floor is ~1.5 m below that median; between two walls it is at it.
    below_typical = torch.nan_to_num(torch.nanmedian(z, dim=1).values - z_center, nan=0.0)
    return torch.minimum(enclosed, below_typical)


def fell_into_hole(
    env: "ManagerBasedRLEnv",
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner_critic"),
    depth_threshold: float = 0.8,
    goal_cmd_name: str = "robot_goal",
) -> torch.Tensor:
    """Terminate when the robot has driven into a pit/trench/hole (see
    hole_depth).

    Added 2026-09-28. terrain_fall uses an ABSOLUTE height (< -2.0 m in
    env_cfg_base.py), which a 1.5 m-deep pit never reaches (base ~ -1.3 m),
    and it is flagged time_out=True, so even when it fires it is not
    penalized by episode_termination (is_terminated excludes timeouts). An
    absolute threshold can't be raised to catch pits either: the slope
    valley is up to 2.1 m deep and is legitimately driven through.

    A first version used a one-sided test (75th percentile of the ring vs
    the ground under the robot); verification on the real task
    (verify_fell_into_hole.py) showed it fired in 7/291 slope episodes,
    consistent with the valley floor meeting the neighbouring tile's ~2 m
    higher ground at the tile edge - a wall on one side, not a hole. Hence
    the two-opposite-sides test. Not a timeout, so the episode_termination
    penalty applies.
    """
    termination = hole_depth(env, sensor_cfg) > depth_threshold

    if termination.any():
        goal_cmd = env.command_manager._terms.get(goal_cmd_name)
        if goal_cmd is not None:
            env_ids = termination.nonzero(as_tuple=False).squeeze(-1)
            goal_cmd.goal_reached_buffer.add(
                torch.zeros(env.num_envs, dtype=torch.float, device=env.device), env_ids
            )
    return termination


def terrain_fall(
    env: "ManagerBasedRLEnv",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    fall_height_threshold: float = -1.0,
    goal_cmd_name: str = "robot_goal",
) -> torch.Tensor:
    """Terminate when the robot falls below a certain height threshold.

    This termination is triggered when the robot's z-position falls below a
    specified threshold, indicating that the robot has fallen off the terrain
    or into a deep pit.

    Args:
        env: The learning environment.
        asset_cfg: The configuration for the robot asset.
        fall_height_threshold: The z-height below which the robot is considered fallen (in meters).
            Default is -1.0m to account for pits which can be ~1.5m deep.
        goal_cmd_name: The name of the goal command term.

    Returns:
        Boolean tensor indicating whether the robot has fallen.
    """
    # Direct tensor access for z-coordinate (avoids intermediate variable allocation)
    termination = env.scene[asset_cfg.name].data.root_pos_w[:, 2] < fall_height_threshold

    # Early exit if no terminations (common case - avoids torch.where overhead)
    if not termination.any():
        return termination

    # Update goal reached buffer with failure
    goal_cmd = env.command_manager._terms.get(goal_cmd_name)
    if goal_cmd is not None:
        env_ids = termination.nonzero(as_tuple=False).squeeze(-1)
        goal_cmd.goal_reached_buffer.add(torch.zeros(env.num_envs, dtype=torch.float, device=env.device), env_ids)

    return termination


def any_part_obstacle_contact(
    env: "ManagerBasedRLEnv",
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
    wheel_name_pattern: str = "wheel",
    body_threshold: float = 1.0,
    wheel_ratio: float = 2.0,
    wheel_force: float = 40.0,
    goal_cmd_name: str = "robot_goal",
) -> torch.Tensor:
    """Crash = ANY part of the rover hits something (base_link alone misses
    wheel hits).

    - Non-wheel bodies (base_link): any contact force > body_threshold N -
      they never touch the ground in normal driving.
    - Wheels are always on the ground and ground + obstacles are one terrain
      mesh, so contact alone can't tell them apart. net_forces_w is the NET
      NORMAL contact force (IsaacLab ContactSensorData, no friction); ground
      pushes a wheel roughly along the rover's up axis, an obstacle pushes it
      sideways/backwards. A wheel counts as hitting an obstacle when its
      normal force, in the rover's body frame, is tilted > atan(wheel_ratio)
      (63 deg for 2.0) from 'up' AND its horizontal part exceeds wheel_force N.
      Calibrated in phase_a_diagnostics.py on v18: 0 of 469k wheel-steps on
      obstacle-free ground (no raised point within 0.6 m) fired; 5.4% of
      wheel-steps next to an obstacle (raised point within 0.25 m) fired.
    Max over the sensor's force history (same as illegal_contact_navigation).
    Records the failure in the goal command's success tracker, like
    illegal_contact_navigation.
    """
    from isaaclab.utils.math import quat_apply_inverse

    from navigation_template.mdp.navigation.goal_commands import RobotNavigationGoalCommand

    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    robot: Articulation = env.scene["robot"]
    F = sensor.data.net_forces_w_history  # (N, H, B, 3)
    names = sensor.body_names
    wheel = torch.tensor([wheel_name_pattern in b for b in names], device=F.device)
    other_hit = (F[:, :, ~wheel].norm(dim=-1) > body_threshold).any(dim=(1, 2))
    Fw = F[:, :, wheel]  # (N, H, W, 3)
    N, H, W, _ = Fw.shape
    q = robot.data.root_quat_w[:, None, None, :].expand(N, H, W, 4).reshape(-1, 4)
    Fb = quat_apply_inverse(q, Fw.reshape(-1, 3)).view(N, H, W, 3)
    fh = Fb[..., :2].norm(dim=-1)
    fv = Fb[..., 2].abs()
    wheel_hit = ((fh > wheel_ratio * fv.clamp(min=1.0)) & (fh > wheel_force)).any(dim=(1, 2))
    termination = other_hit | wheel_hit

    goal_cmd: RobotNavigationGoalCommand = env.command_manager._terms[goal_cmd_name]
    env_ids = torch.where(termination)[0]
    if env_ids.numel() > 0:
        goal_cmd.goal_reached_buffer.add(torch.zeros_like(termination, dtype=torch.float), env_ids)
    return termination


