# Copyright (c) 2026, Joshua.
# SPDX-License-Identifier: MIT
#
# Config for the memory-test dead-end trap (2026-10-30) - see hf_terrains_memory.py.
# Ranges are (easy, hard), interpolated by the tile's difficulty. Rover 0.58 m wide.

from dataclasses import MISSING
from typing import Any, Optional

import numpy as np

import torch

from isaaclab.terrains.height_field.hf_terrains_cfg import HfTerrainBaseCfg
from isaaclab.utils import configclass

from . import hf_terrains_memory


@configclass
class HfDeadEndTrapTerrainCfg(HfTerrainBaseCfg):
    """One U-shaped dead end per tile between the start zone and the goal zone."""

    function = hf_terrains_memory.dead_end_trap_terrain
    add_goal: Any = MISSING
    height_field_visual: torch.Tensor = None
    height_field_valid_mask: torch.Tensor = None
    height_field_platform_mask: torch.Tensor = None
    height_field_spawn_mask: torch.Tensor = None
    rng: Optional[np.random.Generator] = None

    wall_height: float = 1.5
    """As the maze walls: well above the 0.457 m camera."""
    wall_thickness: float = 0.4
    u_half_width_range: tuple = (3.0, 5.0)
    """Half the U's inside width (m): 6-10 m wide."""
    u_depth_range: tuple = (4.0, 7.0)
    """Arm length from the back wall toward the start (m)."""
    back_wall_x: float = 17.0
    spawn_x_range: tuple = (3.0, 6.0)
    """Start zone (m from the tile edge): 11-14 m in front of the back wall."""
    goal_gap: float = 1.5
    """Goal zone starts this far behind the back wall (m)."""
    goal_zone_depth: float = 3.5
    zone_half_width: float = 1.5
    """Start and goal zones are +-1.5 m about the U's centre line: the straight line always enters the U."""
    centre_jitter: float = 2.0
    random_rotation: bool = True
