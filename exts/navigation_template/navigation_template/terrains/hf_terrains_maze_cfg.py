# Copyright (c) 2022-2025, Fan Yang and Per Frivik, ETH Zurich.
# All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Configuration for maze height field terrains."""

from dataclasses import MISSING
from typing import Any, Optional

import numpy as np
import torch

from isaaclab.utils import configclass
from isaaclab.terrains.height_field.hf_terrains_cfg import HfTerrainBaseCfg

from . import hf_terrains_maze


@configclass
class HfMazeTerrainCfg(HfTerrainBaseCfg):
    """Configuration for a maze height field terrain.

    This terrain generates a procedural maze with configurable wall structures,
    obstacles, and optional stairs. The maze can be used for navigation tasks
    with various difficulty levels.

    Height Field Data (set during terrain generation):
        - height_field_visual: Heights for Z-lookup (num_terrains, W, H)
        - height_field_valid_mask: Valid goal positions with safety padding
        - height_field_platform_mask: Platform positions for curriculum
        - height_field_spawn_mask: Valid spawn positions with larger padding
    """

    function = hf_terrains_maze.maze_terrain

    # =========================================================================
    # Height Field Storage (populated during terrain generation)
    # =========================================================================

    height_field_visual: torch.Tensor = None
    """Height field for Z-lookup (actual terrain heights)."""

    height_field_valid_mask: torch.Tensor = None
    """Boolean mask of valid goal positions (padded with GOAL_PADDING)."""

    height_field_platform_mask: torch.Tensor = None
    """Boolean mask of platform positions for curriculum learning."""

    height_field_spawn_mask: torch.Tensor = None
    """Boolean mask of valid spawn positions (larger padding for robot body)."""

    # =========================================================================
    # Maze Generation Parameters
    # =========================================================================

    maze: bool = True
    """Flag indicating this is a maze terrain."""

    open_probability: float = None
    """Probability of a cell being open in the maze."""

    grid_size: tuple[int, int] = (15, 15)
    """Size of the maze grid (number of cells in width and height)."""

    cell_size: float = 2.0
    """Size of each cell in the maze grid (in meters)."""

    wall_height: float = 1.5
    """Height of the walls (in meters). Defaults to 1.5."""

    # =========================================================================
    # Terrain Features
    # =========================================================================

    add_goal: Any = MISSING
    """Enable goal sampling data generation."""

    add_noise_to_flat: Any = MISSING
    """Add noise to flat areas of the maze."""

    randomize_wall: Any = MISSING
    """Use randomized obstacle shapes instead of full walls."""

    random_wall_ratio: float = 0.5
    """Mix ratio between randomized and standard walls. Defaults to 0.5."""

    non_maze_terrain: bool = False
    """Use non-maze terrain with random obstacles. Defaults to False."""

    stairs: bool = False
    """Add stairs to empty map. Defaults to False."""

    add_stairs_to_maze: bool = False
    """Add stairs to the maze. Defaults to False."""

    dynamic_obstacles: bool = False
    """Enable pit/trough obstacles. Defaults to False."""

    obstacle_height_range: tuple[float, float] | None = None
    """Optional absolute height range in meters (added 2026-09-30, v22) for the
    random obstacles of a non-maze terrain. None (default) keeps the shared
    wall_height x OBSTACLES.SCALE_MIN..SCALE_MAX behavior for every terrain
    that doesn't set it. v22's small obstacles use (0.12, 0.25): every one
    taller than the Scout Mini's 0.115 m ground clearance."""
    force_positive_obstacles: bool = False
    """When True, every obstacle generated via `make_random_obstacle` in
    `_add_walls` is forced to be a raised obstacle (`is_pit=False`), never a
    negative/recessed one. Defaults to False (existing behavior, unchanged
    for every current sub-terrain): `_add_walls` calls `make_random_obstacle`
    without `is_pit=`, so it defaults to random pit-or-wall per
    `OBSTACLES.DEFAULT_PIT_PROB` (~15%) for every obstacle shape, including
    non-maze/small-obstacle terrains that have nothing to do with the
    dedicated `pits` sub-terrain.

    Added 2026-09-08 for the small-obstacles terrain
    (`terrains/small_obstacles_config.py`): the user found ~15% of obstacles
    coming out as shallow recessed dips (e.g. cross-shaped depressions) at
    that terrain's much shorter `wall_height` - redundant with the dedicated
    `pits` sub-terrain (which already exists for negative-obstacle testing
    at a real hazard depth) and not part of that terrain's purpose. Opt-in,
    so `maze`/`non_maze`/`pits` are completely unaffected unless they
    explicitly set this too.
    """

    narrow_bridges: bool = False
    """Pits terrain only (dynamic_obstacles=True). When True, each pit
    trench becomes continuous and is crossable only via narrow bridge strips
    (width from `bridge_width_range`), plus decoy bridges that stop partway
    across. Defaults to False: the original layout, where a bridge is a
    whole 2-cell (4 m) gap in the trench.

    Added 2026-09-28 (user's request, to force looking down): a 4 m bridge
    is ~10x the rover's 0.40 m width and trivially visible; a ~1 m strip, and
    especially a decoy that only reveals its missing end up close, has to be
    inspected at ground level near the trench."""

    bridge_width_range: tuple[float, float] = (0.8, 1.2)
    """Real/decoy bridge strip width (m) when `narrow_bridges` is True - 2-3x
    the rover's 0.40 m chassis width."""

    smooth_obstacles: bool = False
    """Maze/non-maze wall cells as one axis-aligned rectangular block with straight
    vertical sides (2026-10-04, user: the small-obstacles bars/crosses had jagged,
    partly ramped edges and many were below ground clearance, so the rover climbed
    them). Height from smooth_height_ranges (one picked per block), skewed low."""
    smooth_height_ranges: tuple = ((0.15, 0.25), (0.20, 0.30))
    """smooth_obstacles: block height ranges (m); each block picks one at random, then
    height = lo + (hi - lo) * u**smooth_height_skew. Both above the 0.115 m clearance."""
    smooth_height_skew: float = 2.0
    smooth_side_range: tuple[float, float] = (0.6, 1.6)
    """smooth_obstacles: block side lengths (m), drawn per side, inside the cell."""

    middle_obstacle_density: float | None = None
    """Pits terrain: per-cell obstacle probability between the trenches before
    difficulty scaling. None = OBSTACLES.PITS_DENSITY (0.6)."""

    clear_bridge_landings: bool = False
    """Pits terrain with narrow_bridges (2026-10-03, user's finding): no middle
    obstacle in the cell directly past either end of a real bridge - before
    this, a rover that crossed often landed in front of another pit."""

    ensure_bridge_route: bool = False
    """Pits terrain with narrow_bridges (2026-10-03): after placing the middle
    obstacles, check (cell grid, BFS) that some real bridge of one trench
    connects to some real bridge of the other; if not, re-draw them (up to 20
    times, then clear a straight lane from a bridge landing)."""

    decoy_bridges_per_trench: tuple[int, int] = (1, 2)
    """Inclusive range for the number of decoy bridges per trench."""

    decoy_span_range: tuple[float, float] = (0.5, 0.7)
    """Fraction of the trench width a decoy strip covers, starting from a
    random side - it ends over the pit, short of the far edge."""

    # =========================================================================
    # Random Number Generator
    # =========================================================================

    rng: Optional[np.random.Generator] = None
    """Random number generator for reproducible terrain generation.

    Set by the terrain generator (patches.py) before calling the terrain function.
    If None, will create a new unseeded generator (non-reproducible).
    """


