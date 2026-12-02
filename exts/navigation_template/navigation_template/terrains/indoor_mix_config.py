# Copyright (c) 2026, Joshua.
# SPDX-License-Identifier: MIT
"""Indoor fine-tune terrain mix (2026-11-12, INDOOR_ROBUSTNESS_PLAN Step 5; terrain approved by the user 2026-11-12).

The training maze configuration (maze_config.SCOUT_MINI_MAZE_TERRAIN_CFG: 30 m tiles, 6 x 30 grid, difficulty
0.5-1.0, no curriculum) with the indoor rooms terrain added and the proportions changed to
rooms 40% / maze 25% / non_maze 15% / pits 20%. The maze, non_maze and pits tiles themselves are unchanged,
so performance on the original terrains can be checked for retention.
"""
import copy

from .hf_terrains_rooms_cfg import HfRoomsTerrainCfg
from .maze_config import SCOUT_MINI_MAZE_TERRAIN_CFG

SCOUT_MINI_INDOOR_MIX_TERRAIN_CFG = copy.deepcopy(SCOUT_MINI_MAZE_TERRAIN_CFG)
SCOUT_MINI_INDOOR_MIX_TERRAIN_CFG.sub_terrains["maze"].proportion = 0.25
SCOUT_MINI_INDOOR_MIX_TERRAIN_CFG.sub_terrains["non_maze"].proportion = 0.15
SCOUT_MINI_INDOOR_MIX_TERRAIN_CFG.sub_terrains["pits"].proportion = 0.20
SCOUT_MINI_INDOOR_MIX_TERRAIN_CFG.sub_terrains["rooms"] = HfRoomsTerrainCfg(proportion=0.40, add_goal=True)

# ---- DRAFT 2026-11-13 (not registered for training until the user approves the terrain) -------------------------
# "Easy" rooms stage, after the pilot (indoor_finetune/PILOT_RESULTS_2026-11-13.md): only ~11% of the full rooms
# episodes succeeded (goals up to 33 m away through many doorways), too sparse to learn doorway-finding. This stage:
# one start room per tile, goals 2-10 m away along the walkable path (one or two doorways), wider doorways
# (1.6 -> 1.0 m) and somewhat fewer small items. Same generator, other settings.
ROOMS_EASY_OVERRIDES = dict(
    door_width_range=(1.6, 1.0),
    num_start_rooms=1,
    start_patch_radius=1.0,
    goal_geodesic_range=(2.0, 10.0),
    small_per_room_hi=(1, 3),
    small_per_corridor_hi=(0, 1),
)
SCOUT_MINI_INDOOR_EASY_MIX_TERRAIN_CFG = copy.deepcopy(SCOUT_MINI_INDOOR_MIX_TERRAIN_CFG)
SCOUT_MINI_INDOOR_EASY_MIX_TERRAIN_CFG.sub_terrains["rooms"] = HfRoomsTerrainCfg(proportion=0.40, add_goal=True,
                                                                                **ROOMS_EASY_OVERRIDES)

# ---- DRAFT 2026-11-14 (not registered for training until the user approves the terrain) -------------------------
# "Detour" rooms stage, after the stage-2 office test (C reached 9/12, but 0/3 on the goal behind the start room's
# wall: 5.8 m straight, 17 m walkable). Same easy-room settings, but goals 8-20 m along the walkable path, 1-3
# doorways away, and for EVERY start/goal pair the route is >= 2x the straight line (goal behind a wall).
ROOMS_DETOUR_OVERRIDES = dict(ROOMS_EASY_OVERRIDES, goal_geodesic_range=(8.0, 20.0), max_doorways=3, min_detour_ratio=2.0)
# Proposed mix (to agree): detour rooms 30 / easy rooms 15 / maze 25 / non_maze 10 / pits 20.
SCOUT_MINI_INDOOR_DETOUR_MIX_TERRAIN_CFG = copy.deepcopy(SCOUT_MINI_INDOOR_EASY_MIX_TERRAIN_CFG)
SCOUT_MINI_INDOOR_DETOUR_MIX_TERRAIN_CFG.sub_terrains["rooms"].proportion = 0.15
SCOUT_MINI_INDOOR_DETOUR_MIX_TERRAIN_CFG.sub_terrains["non_maze"].proportion = 0.10
SCOUT_MINI_INDOOR_DETOUR_MIX_TERRAIN_CFG.sub_terrains["rooms_detour"] = HfRoomsTerrainCfg(proportion=0.30, add_goal=True,
                                                                                        **ROOMS_DETOUR_OVERRIDES)
