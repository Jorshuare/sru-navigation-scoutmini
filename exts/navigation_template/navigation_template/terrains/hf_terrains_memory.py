# Copyright (c) 2026, Joshua.
# SPDX-License-Identifier: MIT
#
# Memory test terrain (2026-10-30, paper revision, evaluation only): the dead-end trap.
# One U-shaped wall per 30 m tile, open toward the start zone, the goal zone hidden behind
# its back wall. The straight line to the goal runs into the U; the way out is to back out
# and go round an arm end, which a policy has to keep doing after the goal direction keeps
# pointing it back in. Walls 1.5 m (the maze's height; camera at 0.457 m cannot see over).
# Same TerrainData / padding / spawn-mask pipeline as the maze and perception terrains.

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from isaaclab.terrains.height_field.utils import height_field_to_mesh

from .hf_terrains_maze import TerrainData, _get_rng
from .terrain_constants import PADDING

if TYPE_CHECKING:
    from . import hf_terrains_memory_cfg as mcfg


def _lerp(r, t):
    return r[0] + t * (r[1] - r[0])


@height_field_to_mesh
def dead_end_trap_terrain(difficulty: float, cfg: "mcfg.HfDeadEndTrapTerrainCfg") -> np.ndarray:
    """Canonical frame (before a random quarter turn): start zone at small x, U opening toward -x,
    back wall at x = back_wall_x, goal zone just behind it, all centred on y = c."""
    rng = _get_rng(cfg)
    hs = cfg.horizontal_scale
    W = int(cfg.size[0] / hs)
    H = int(cfg.size[1] / hs)
    px = lambda m: int(round(m / hs))  # noqa: E731
    terrain = TerrainData.create(W, H)
    wall = int(cfg.wall_height / cfg.vertical_scale)
    t = px(cfg.wall_thickness)

    half_w = _lerp(cfg.u_half_width_range, difficulty)
    depth = _lerp(cfg.u_depth_range, difficulty)
    c = cfg.size[1] / 2 + rng.uniform(-cfg.centre_jitter, cfg.centre_jitter)
    bx = cfg.back_wall_x
    # back wall, then the two arms reaching toward the start
    terrain.set_obstacle(px(bx), px(bx) + t, px(c - half_w), px(c + half_w) + t, wall)
    for ya in (c - half_w, c + half_w):
        terrain.set_obstacle(px(bx - depth), px(bx) + t, px(ya), px(ya) + t, wall)

    terrain.apply_padding(PADDING.GOAL_PADDING)
    terrain.exclude_borders(PADDING.BORDER_CELLS)
    free_spawn = terrain.create_spawn_mask(PADDING.SPAWN_PADDING)

    zone_goal = np.zeros((W, H), dtype=bool)
    gx0 = bx + cfg.wall_thickness + cfg.goal_gap
    zone_goal[px(gx0):px(gx0 + cfg.goal_zone_depth), px(c - cfg.zone_half_width):px(c + cfg.zone_half_width)] = True
    zone_spawn = np.zeros((W, H), dtype=bool)
    zone_spawn[px(cfg.spawn_x_range[0]):px(cfg.spawn_x_range[1]),
               px(c - cfg.zone_half_width):px(c + cfg.zone_half_width)] = True
    goal = terrain.valid_mask & zone_goal
    spawn = free_spawn & zone_spawn

    k = int(rng.integers(4)) if cfg.random_rotation else 0
    heights = np.rot90(terrain.heights, k).copy()
    goal, spawn = np.rot90(goal, k).copy(), np.rot90(spawn, k).copy()
    terrain.heights = heights
    if cfg.add_goal:
        cfg.height_field_visual = torch.from_numpy(heights.copy()).unsqueeze(0)
        cfg.height_field_valid_mask = torch.from_numpy(goal).unsqueeze(0)
        cfg.height_field_platform_mask = torch.from_numpy(np.zeros_like(goal)).unsqueeze(0)
        cfg.height_field_spawn_mask = torch.from_numpy(spawn).unsqueeze(0)
    return heights
