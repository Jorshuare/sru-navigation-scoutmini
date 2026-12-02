# Copyright (c) 2026, Joshua.
# SPDX-License-Identifier: MIT
# Indoor rooms terrain config (2026-11-12, DRAFT for review - not registered for training).

from dataclasses import MISSING
from typing import Any, Optional

import numpy as np
import torch

from isaaclab.terrains.height_field.hf_terrains_cfg import HfTerrainBaseCfg
from isaaclab.utils import configclass

from . import hf_terrains_rooms


@configclass
class HfRoomsTerrainCfg(HfTerrainBaseCfg):
    """Office-like building per tile; difficulty 0 -> 1 narrows doorways and rooms and adds furniture."""

    function = hf_terrains_rooms.rooms_terrain
    add_goal: Any = MISSING
    height_field_visual: torch.Tensor = None
    height_field_valid_mask: torch.Tensor = None
    height_field_platform_mask: torch.Tensor = None
    height_field_spawn_mask: torch.Tensor = None
    rng: Optional[np.random.Generator] = None

    difficulty_range_in: tuple = (0.5, 1.0)
    """The terrain generator's difficulty range (training uses 0.5-1.0); mapped linearly onto this terrain's 0-1,
    so the rooms tiles still span doorways 1.4 -> 0.8 m."""
    wall_height: float = 1.5
    """As the maze walls: above the camera (0.457 m)."""
    wall_thickness: float = 0.2
    building_size_range: tuple = (16.0, 24.0)
    """Building side lengths (m) inside the 30 m tile; the rest is open floor around it."""
    margin: float = 2.5
    """Minimum gap between the building and the tile edge (m)."""
    door_width_range: tuple = (1.4, 0.8)
    """Clear doorway width at difficulty 0 -> 1 (m). The Scout Mini is 0.57 m wide."""
    door_jitter: float = 0.1
    door_corner_clear: float = 0.3
    """Doorways keep this distance (m) from wall corners/junctions."""
    door_keep_clear: float = 1.0
    """No furniture within this distance (m) of a doorway, on both sides."""
    room_min_range: tuple = (3.0, 2.2)
    room_max_range: tuple = (5.0, 3.0)
    """Room side lengths (m) at difficulty 0 -> 1."""
    corridor_width_range: tuple = (2.0, 1.2)
    corridor_prob: float = 0.35
    extra_door_prob: float = 0.25
    """Chance of a second doorway in a split wall (gives loops)."""
    exits_range: tuple = (1, 2)
    """Doorways in the outer wall."""
    large_per_room_lo: tuple = (0, 1)
    large_per_room_hi: tuple = (1, 2)
    """Large furniture items per room (against a wall): 0-1 at difficulty 0, 1-2 at difficulty 1."""
    furniture_length_range: tuple = (0.8, 1.6)
    furniture_depth_range: tuple = (0.4, 0.7)
    furniture_height_range: tuple = (0.45, 0.9)
    small_per_room_lo: tuple = (0, 2)
    small_per_room_hi: tuple = (1, 4)
    """Small free-standing items per room (bins, boxes, chair-sized): 0-1 at difficulty 0, 2-4 at difficulty 1."""
    small_per_corridor_lo: tuple = (0, 0)
    small_per_corridor_hi: tuple = (0, 2)
    """Small items per corridor, against a corridor wall: none at difficulty 0, 0-2 at difficulty 1."""
    small_size_range: tuple = (0.3, 0.6)
    """Small item footprint sides (m)."""
    small_height_range: tuple = (0.25, 0.7)
    corridor_min_free: float = 0.9
    """A corridor item is only placed if at least this much width (m) stays free beside it."""
    min_passage_clearance: float = 0.33
    """Passability check: every start room must reach goal cells through cells this far (m) from any obstacle
    (rover half-width 0.285 m + 0.045 m); otherwise the most recently placed items are removed."""
    min_start_cells: int = 20
    """A start room needs at least this many start cells (0.2 m^2); otherwise it becomes a goal room."""
    start_room_fraction: float = 0.5
    num_start_rooms: Optional[int] = None
    """If set: exactly this many start rooms per tile (rooms at least 2 m wide), instead of start_room_fraction."""
    start_patch_radius: Optional[float] = None
    """If set (m): starts only within this radius of one random point in the start room (with goal_geodesic_range,
    the goal range then holds for every start)."""
    goal_geodesic_range: Optional[tuple] = None
    """If set (min, max) in m: goals only this far from the start cells along the walkable path (e.g. (2, 10):
    one or two doorways away). None = goals anywhere outside the start rooms."""
    exit_clearance: float = 1.2
    """With goal_geodesic_range: goals at least this far (m) from every cell of the start room, so a goal cannot be
    reached (Isaac 0.5 m, Gazebo 0.75 m arrival radius) before the rover has left the room."""
    max_doorways: int = 2
    """With goal_geodesic_range: goals only in areas reached from the start room through 1..max_doorways doorways."""
    min_doorways: int = 1
    """With goal_geodesic_range: the shortest route from the start patch must cross at least this many doorways."""
    min_detour_ratio: Optional[float] = None
    """With goal_geodesic_range: if set, every start/goal pair has walkable route >= this x straight-line distance
    (goal behind a wall: the rover must turn away from the goal to reach it). None = no detour rule."""
    route_patch_tries: int = 10
    min_goal_cells: int = 50
    max_layout_attempts: int = 10
    """If no start patch gives at least min_goal_cells valid goals, the tile layout is rebuilt (up to this many times)."""
    spawn_padding_cells: int = 5
    """0.5 m from any obstacle (maze terrains use 6 = 0.6 m). Rover half-diagonal ~0.42 m: no overlap at any heading."""
