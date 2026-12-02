# Copyright (c) 2022-2025, Fan Yang and Per Frivik, ETH Zurich.
# All rights reserved.
#
# SPDX-License-Identifier: MIT


from __future__ import annotations

import math
from dataclasses import MISSING
from typing import TYPE_CHECKING, Literal

from isaaclab.managers import CommandTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg
from .goal_commands import RobotNavigationGoalCommand


"""
Base command generator.
"""

@configclass
class RobotNavigationGoalCommandCfg(CommandTermCfg):
    """Configuration for the robot goal command generator."""

    class_type: type = RobotNavigationGoalCommand

    asset_name: str = MISSING

    min_spawn_goal_distance: float = 0.0
    """Goals closer than this (m, straight line) to the spawn are re-drawn, up to 20
    times (2026-10-03, user's request: ~8% of episodes had the goal < 5 m away).
    0 = off (the original behaviour)."""
    max_spawn_goal_distance: float = 0.0
    """Goals farther than this (m, straight line) from the spawn are re-drawn too (same 20 tries;
    2026-10-10, close-quarters terrain: 5-10 m goals). 0 = off (the original behaviour)."""
    """Name of the asset in the environment for which the commands are generated."""

    robot_to_goal_line_vis: bool = True
    """If true, visualize the line from the robot to the goal."""

