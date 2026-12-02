# Copyright (c) 2026, Joshua.
# SPDX-License-Identifier: MIT
#
# Indoor rooms terrain (2026-11-12, INDOOR_ROBUSTNESS_PLAN Step 3, DRAFT - not registered for training).
# One office-like building per tile, made by recursive (BSP) splitting: small rooms (2-5 m), optional
# corridors, one doorway per split wall (so every room is reachable), optional extra doorways, low
# furniture blocks kept clear of doorways, and 1-2 exits in the outer wall. Difficulty narrows doorways
# (1.4 m -> 0.8 m), shrinks rooms and corridors, and adds furniture. Starts are only inside the
# "start rooms" (about half the rooms) and at least 0.5 m from any obstacle (no overlap for any heading:
# Scout Mini half-diagonal ~0.42 m); goals are only outside the start rooms, so every episode has to leave
# its room through a doorway. Same TerrainData / padding / mask pipeline as the maze and memory terrains.

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from scipy.ndimage import binary_dilation, distance_transform_edt, label
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from isaaclab.terrains.height_field.utils import height_field_to_mesh

from .hf_terrains_maze import TerrainData, _get_rng
from .terrain_constants import PADDING

if TYPE_CHECKING:
    from . import hf_terrains_rooms_cfg as rcfg


def _lerp(r, t):
    return r[0] + t * (r[1] - r[0])


def _build_rooms_once(difficulty: float, cfg, rng: np.random.Generator):
    """Pure-numpy core (testable without the mesh decorator).

    Returns heights (int16 [W,H], x-major like the maze), goal_mask, spawn_mask and an info dict with the
    building rectangle, rooms, doors (axis, fixed coord, start, end in metres) and start-room flags.
    """
    hs = cfg.horizontal_scale
    W, H = int(cfg.size[0] / hs), int(cfg.size[1] / hs)
    px = lambda m: int(round(m / hs))  # noqa: E731
    wall_h = int(cfg.wall_height / cfg.vertical_scale)
    t = cfg.wall_thickness
    lo_d, hi_d = getattr(cfg, 'difficulty_range_in', (0.0, 1.0))
    d = float(np.clip((difficulty - lo_d) / max(hi_d - lo_d, 1e-6), 0.0, 1.0))  # generator difficulty -> rooms 0..1
    door_w = _lerp(cfg.door_width_range, d)
    room_min, room_max = _lerp(cfg.room_min_range, d), _lerp(cfg.room_max_range, d)
    corr_w = _lerp(cfg.corridor_width_range, d)

    def jitter_door():
        w = door_w + rng.uniform(-cfg.door_jitter, cfg.door_jitter)
        return round(max(cfg.door_width_range[1], w) / hs) * hs  # quantised to the grid, never below the minimum

    bw = rng.uniform(*cfg.building_size_range)
    bh = rng.uniform(*cfg.building_size_range)
    x0 = rng.uniform(cfg.margin, cfg.size[0] - cfg.margin - bw)
    y0 = rng.uniform(cfg.margin, cfg.size[1] - cfg.margin - bh)

    walls = []   # (x0, y0, x1, y1) solid rectangles in metres
    doors = []   # (axis, c, s, e): axis 'x' = wall runs along x at y=c, gap s..e in x; 'y' = runs along y at x=c
    rooms = []   # leaf rooms (x0, y0, x1, y1)
    corridors = []

    def add_wall(axis, c, s, e, n_doors=1):
        """Wall from s to e along `axis` at fixed coordinate c, with n_doors gaps."""
        gaps = []
        for _ in range(n_doors):
            w = jitter_door()
            lo, hi = s + t + cfg.door_corner_clear, e - t - cfg.door_corner_clear - w
            if hi <= lo:
                continue
            for _try in range(20):
                g0 = rng.uniform(lo, hi)
                if all(g0 + w + 0.6 < a or g0 > b + 0.6 for a, b in gaps):
                    gaps.append((g0, g0 + w))
                    break
        gaps.sort()
        cur = s
        for a, b in gaps:
            seg = (cur, a)
            if seg[1] > seg[0]:
                walls.append((seg[0], c, seg[1], c + t) if axis == 'x' else (c, seg[0], c + t, seg[1]))
            doors.append((axis, c, a, b))
            cur = b
        if e > cur:
            walls.append((cur, c, e, c + t) if axis == 'x' else (c, cur, c + t, e))

    def split_ok(axis_cut, pos, rect):
        """A new wall at `pos` must not end inside an existing doorway of the rectangle's boundary."""
        rx0, ry0, rx1, ry1 = rect
        for ax, c, a, b in doors:
            if axis_cut == 'y' and ax == 'x' and (abs(c - ry0) < 0.3 or abs(c - ry1) < 0.3):   # cut runs along y at x=pos
                if a - t - 0.3 < pos < b + 0.3:
                    return False
            if axis_cut == 'x' and ax == 'y' and (abs(c - rx0) < 0.3 or abs(c - rx1) < 0.3):
                if a - t - 0.3 < pos < b + 0.3:
                    return False
        return True

    def split(rect, depth=0):
        rx0, ry0, rx1, ry1 = rect
        w, h = rx1 - rx0, ry1 - ry0
        if (w <= room_max and h <= room_max) or depth > 12:
            rooms.append(rect)
            return
        along_x = w >= h  # cut perpendicular to the longer side
        L = w if along_x else h
        base = rx0 if along_x else ry0
        corridor = rng.random() < cfg.corridor_prob and L > 2 * room_min + corr_w + 2 * t
        for _try in range(30):
            if corridor:
                p = rng.uniform(base + room_min, base + L - room_min - corr_w - t)
            else:
                if L < 2 * room_min + t:
                    rooms.append(rect)
                    return
                p = rng.uniform(base + room_min, base + L - room_min - t)
            ends = [p] + ([p + t + corr_w] if corridor else [])
            if all(split_ok('y' if along_x else 'x', q, rect) for q in ends):
                break
        else:
            rooms.append(rect)
            return
        extra = lambda: 1 + int(rng.random() < cfg.extra_door_prob)  # noqa: E731
        if along_x:
            add_wall('y', p, ry0, ry1, extra())
            if corridor:
                q = p + t + corr_w
                add_wall('y', q, ry0, ry1, extra())
                corridors.append((p + t, ry0, q, ry1))
                split((rx0, ry0, p, ry1), depth + 1)
                split((q + t, ry0, rx1, ry1), depth + 1)
            else:
                split((rx0, ry0, p, ry1), depth + 1)
                split((p + t, ry0, rx1, ry1), depth + 1)
        else:
            add_wall('x', p, rx0, rx1, extra())
            if corridor:
                q = p + t + corr_w
                add_wall('x', q, rx0, rx1, extra())
                corridors.append((rx0, p + t, rx1, q))
                split((rx0, ry0, rx1, p), depth + 1)
                split((rx0, q + t, rx1, ry1), depth + 1)
            else:
                split((rx0, ry0, rx1, p), depth + 1)
                split((rx0, p + t, rx1, ry1), depth + 1)

    # outer wall (exits added below), then the interior
    inner = (x0 + t, y0 + t, x0 + bw - t, y0 + bh - t)
    split(inner)
    n_exit = int(rng.integers(cfg.exits_range[0], cfg.exits_range[1] + 1))
    sides = rng.permutation(4)[:n_exit]
    for k in range(4):
        n = 1 if k in sides else 0
        if k == 0:
            add_wall('x', y0, x0, x0 + bw, n)
        elif k == 1:
            add_wall('x', y0 + bh - t, x0, x0 + bw, n)
        elif k == 2:
            add_wall('y', x0, y0 + t, y0 + bh - t, n)
        else:
            add_wall('y', x0 + bw - t, y0 + t, y0 + bh - t, n)

    terrain = TerrainData.create(W, H)
    for a0, b0, a1, b1 in walls:
        terrain.set_obstacle(px(a0), max(px(a1), px(a0) + 1), px(b0), max(px(b1), px(b0) + 1), wall_h)

    # doorway keep-clear zones (furniture never goes here)
    keep = np.zeros((W, H), dtype=bool)
    for ax, c, a, b in doors:
        r = cfg.door_keep_clear
        if ax == 'x':
            keep[px(a - 0.2):px(b + 0.2), px(c - r):px(c + t + r)] = True
        else:
            keep[px(c - r):px(c + t + r), px(a - 0.2):px(b + 0.2)] = True

    base_heights = terrain.heights.copy()
    vs = cfg.vertical_scale

    # start rooms: about half of the rooms (at least one); goals everywhere else
    n_start = getattr(cfg, 'num_start_rooms', None)
    if n_start:  # a fixed number of start rooms, chosen among rooms big enough to start in comfortably
        big = [i for i, r in enumerate(rooms) if min(r[2] - r[0], r[3] - r[1]) >= 2.0] or list(range(len(rooms)))
        start = np.zeros(len(rooms), dtype=bool)
        start[rng.choice(big, size=min(n_start, len(big)), replace=False)] = True
    else:
        start = rng.random(len(rooms)) < cfg.start_room_fraction
    if len(rooms) and not start.any():
        start[int(rng.integers(len(rooms)))] = True

    def build_masks(item_list, start_flags):
        hts = base_heights.copy()
        for (a0, b0, a1, b1, h, _k) in item_list:
            sx, sy = cells((a0, b0, a1, b1))
            hts[sx, sy] = int(h / vs)
        obstacles = hts > 0
        room_mask = np.zeros((W, H), dtype=bool)
        per_room = []
        for (rx0, ry0, rx1, ry1), st in zip(rooms, start_flags):
            m = np.zeros((W, H), dtype=bool)
            m[px(rx0):px(rx1), px(ry0):px(ry1)] = True
            per_room.append(m)
            if st:
                room_mask |= m
        # start cells: >= spawn_padding_cells * 0.1 m from any obstacle (built from the raw obstacles; the
        # pipeline's create_spawn_mask can only ADD to the goal padding, which would give 0.6 m)
        n = max(cfg.spawn_padding_cells - 1, 0)
        free_s = ~binary_dilation(obstacles, structure=np.ones((2 * n + 1, 2 * n + 1), dtype=bool)) if n else ~obstacles
        b = PADDING.BORDER_CELLS
        free_s[:b, :] = free_s[-b:, :] = False
        free_s[:, :b] = free_s[:, -b:] = False
        g = PADDING.GOAL_PADDING
        free_g = ~binary_dilation(obstacles, structure=np.ones((2 * g + 1, 2 * g + 1), dtype=bool))
        free_g[:b, :] = free_g[-b:, :] = False
        free_g[:, :b] = free_g[:, -b:] = False
        return hts, free_s & room_mask, free_g & ~room_mask, per_room

    def connected(hts, spawn, goal, per_room, start_flags):
        """Every start room has start cells, and they reach goal cells with >= min_passage_clearance."""
        clear = distance_transform_edt(hts == 0) * hs
        lab, _ = label(clear >= cfg.min_passage_clearance)
        good = set(np.unique(lab[goal])) - {0}
        bad = []
        for i, (m, st) in enumerate(zip(per_room, start_flags)):
            if not st:
                continue
            sc = spawn & m
            if sc.sum() < cfg.min_start_cells or not np.isin(lab[sc], list(good)).all():
                bad.append(i)
        return bad

    # ---- obstacles: large furniture against room walls, small free-standing items in rooms, small items
    # against corridor walls. Counts grow with difficulty. Nothing inside a doorway keep-clear zone, no overlaps.
    occ = np.zeros((W, H), dtype=bool)
    items = []  # (x0, y0, x1, y1, height, kind)
    rejected = [0]

    def cells(r):
        return slice(px(r[0]), max(px(r[2]), px(r[0]) + 1)), slice(px(r[1]), max(px(r[3]), px(r[1]) + 1))

    def place(r, h, kind, gap):
        sx, sy = cells(r)
        g = px(gap)
        if keep[sx, sy].any() or occ[max(sx.start - g, 0):sx.stop + g, max(sy.start - g, 0):sy.stop + g].any():
            return False
        items.append((r[0], r[1], r[2], r[3], h, kind))
        if connected(*build_masks(items, start), start):  # would block a start room: reject this item
            items.pop()
            rejected[0] += 1
            return False
        occ[sx, sy] = True
        return True

    def n_of(lo_rng, hi_rng):
        lo, hi = int(round(_lerp(lo_rng, d))), int(round(_lerp(hi_rng, d)))
        return int(rng.integers(lo, max(hi, lo) + 1))

    def against_wall(rx0, ry0, rx1, ry1, ln, dp, h, kind, gap):
        side = int(rng.integers(4))
        for _try in range(15):
            if side in (0, 1):
                if rx1 - rx0 < ln + 0.2:
                    side = 2
                    continue
                fx = rng.uniform(rx0 + 0.1, rx1 - ln - 0.1)
                fy = ry0 + 0.05 if side == 0 else ry1 - dp - 0.05
                r = (fx, fy, fx + ln, fy + dp)
            else:
                if ry1 - ry0 < ln + 0.2:
                    side = 0
                    continue
                fy = rng.uniform(ry0 + 0.1, ry1 - ln - 0.1)
                fx = rx0 + 0.05 if side == 2 else rx1 - dp - 0.05
                r = (fx, fy, fx + dp, fy + ln)
            if place(r, h, kind, gap):
                return True
            side = int(rng.integers(4))
        return False

    for (rx0, ry0, rx1, ry1) in rooms:
        for _ in range(n_of(cfg.large_per_room_lo, cfg.large_per_room_hi)):
            against_wall(rx0, ry0, rx1, ry1, rng.uniform(*cfg.furniture_length_range),
                         rng.uniform(*cfg.furniture_depth_range), rng.uniform(*cfg.furniture_height_range), 'large', 0.15)
        for _ in range(n_of(cfg.small_per_room_lo, cfg.small_per_room_hi)):
            sx_, sy_ = rng.uniform(*cfg.small_size_range), rng.uniform(*cfg.small_size_range)
            h = rng.uniform(*cfg.small_height_range)
            for _try in range(15):
                if rx1 - rx0 < sx_ + 0.2 or ry1 - ry0 < sy_ + 0.2:
                    break
                fx, fy = rng.uniform(rx0 + 0.05, rx1 - sx_ - 0.05), rng.uniform(ry0 + 0.05, ry1 - sy_ - 0.05)
                if place((fx, fy, fx + sx_, fy + sy_), h, 'small', 0.15):
                    break
    for (cx0, cy0, cx1, cy1) in corridors:
        width = min(cx1 - cx0, cy1 - cy0)
        for _ in range(n_of(cfg.small_per_corridor_lo, cfg.small_per_corridor_hi)):
            dp = rng.uniform(*cfg.small_size_range)
            if width - dp < cfg.corridor_min_free:
                break
            against_wall(cx0, cy0, cx1, cy1, rng.uniform(*cfg.small_size_range), dp,
                         rng.uniform(*cfg.small_height_range), 'corridor_small', 0.6)

    hts, spawn, goal, per_room = build_masks(items, start)
    bad = connected(hts, spawn, goal, per_room, start)
    for i in bad:  # only possible for a start room that is too small even without items: make it a goal room
        start[i] = False
    if bad:
        if not start.any() and len(rooms):
            start[int(np.argmax([(r[2] - r[0]) * (r[3] - r[1]) for r in rooms]))] = True
        hts, spawn, goal, per_room = build_masks(items, start)
    geo = getattr(cfg, 'goal_geodesic_range', None)
    route = None
    if geo is not None:
        # Every (start, goal) pair must satisfy the route rules, because Isaac samples the start and the goal
        # independently from the two masks. Route distance = shortest 8-neighbour grid path with no diagonal corner
        # cutting through cells with the rover's passage clearance (the same metric as the independent audit,
        # review_easy_20261113/audit_easy.py). With c = the start patch centre and r = the largest route distance from c
        # to any start cell, a goal with route distance d(c, g) in [lo + r, hi - r] gives lo <= d(s, g) <= hi for EVERY
        # start s (triangle inequality). Goals must also lie >= exit_clearance from the start room (arrival cannot
        # count before the rover has left) and in areas reached through <= max_doorways doorways. No widening of the
        # goal set, and no fallback to unrestricted goals: if no valid set exists the tile is rebuilt.
        route = _restrict_route(cfg, hts, spawn, goal, per_room, start, doors, rng, hs, px, t)
        if route is None:
            return None
        spawn, goal = route['spawn'], route['goal']
    terrain.heights = hts
    furniture = [it for it in items]
    info = dict(building=(x0, y0, x0 + bw, y0 + bh), walls=walls, rooms=rooms, corridors=corridors, doors=doors,
                start_rooms=start.tolist(), furniture=furniture, removed_for_passability=rejected[0], door_width=door_w,
                route={k: v for k, v in (route or {}).items() if k not in ('spawn', 'goal')},
                room_range=(room_min, room_max), corridor_width=corr_w)
    return terrain.heights, goal, spawn, info


def _route_graph(passable, hs):
    """Undirected 8-neighbour grid graph over passable cells; diagonal steps only if both side cells are passable."""
    ids = np.arange(passable.size).reshape(passable.shape)
    src_l, dst_l, w_l = [], [], []
    for di, dj in ((1, 0), (0, 1), (1, 1), (1, -1)):
        a = (slice(0, passable.shape[0] - di), slice(max(0, -dj), passable.shape[1] - max(0, dj)))
        b = (slice(di, passable.shape[0]), slice(max(0, dj), passable.shape[1] - max(0, -dj)))
        ok = passable[a] & passable[b]
        if di and dj:
            ok &= passable[a[0], b[1]] & passable[b[0], a[1]]
        src_l.append(ids[a][ok]); dst_l.append(ids[b][ok]); w_l.append(np.full(int(ok.sum()), hs * np.hypot(di, dj)))
    src, dst, w = np.concatenate(src_l), np.concatenate(dst_l), np.concatenate(w_l)
    return csr_matrix((np.r_[w, w], (np.r_[src, dst], np.r_[dst, src])), shape=(passable.size, passable.size))


def _doorway_counts(hts, wall_h, doors, start_cell, hs, px, t):
    """Areas (rooms, corridors, outside) separated at doorways; number of doorways from the start area to each."""
    walls = hts >= wall_h
    closed = walls.copy()
    for ax, c, a, b in doors:  # close every doorway gap along its wall line
        if ax == 'x':
            closed[px(a):px(b), px(c):max(px(c + t), px(c) + 1)] = True
        else:
            closed[px(c):max(px(c + t), px(c) + 1), px(a):px(b)] = True
    lab, n = label(~closed)
    adj = {k: set() for k in range(1, n + 1)}
    off = t / 2 + 0.35
    for ax, c, a, b in doors:
        m = (a + b) / 2
        p1, p2 = ((m, c + t / 2 - off), (m, c + t / 2 + off)) if ax == 'x' else ((c + t / 2 - off, m), (c + t / 2 + off, m))
        try:
            l1, l2 = lab[px(p1[0]), px(p1[1])], lab[px(p2[0]), px(p2[1])]
        except IndexError:
            continue
        if l1 and l2 and l1 != l2:
            adj[l1].add(l2); adj[l2].add(l1)
    count = np.full(n + 1, -1)
    s0 = lab[start_cell]
    if s0 == 0:
        return lab, count
    count[s0] = 0
    frontier = [s0]
    while frontier:
        nxt = []
        for u in frontier:
            for v in adj[u]:
                if count[v] < 0:
                    count[v] = count[u] + 1
                    nxt.append(v)
        frontier = nxt
    return lab, count


def _restrict_route(cfg, hts, spawn, goal, per_room, start, doors, rng, hs, px, t):
    W, H = hts.shape
    lo, hi = cfg.goal_geodesic_range
    passable = distance_transform_edt(hts == 0) * hs >= cfg.min_passage_clearance
    graph = _route_graph(passable, hs)
    room = np.zeros_like(spawn)
    for m, st in zip(per_room, start):
        if st:
            room |= m
    exit_ok = distance_transform_edt(~room) * hs >= cfg.exit_clearance
    wall_h = int(cfg.wall_height / cfg.vertical_scale)
    door_id = np.zeros((W, H), dtype=np.int32)
    for n_, (ax, c_, a_, b_) in enumerate(doors, 1):
        if ax == 'x':
            door_id[px(a_):px(b_), px(c_):max(px(c_ + t), px(c_) + 1)] = n_
        else:
            door_id[px(c_):max(px(c_ + t), px(c_) + 1), px(a_):px(b_)] = n_
    cand = np.argwhere(spawn & passable)
    if not len(cand):
        return None
    ii, jj = np.ogrid[:W, :H]
    patch = getattr(cfg, 'start_patch_radius', None) or 1e9
    for k in rng.permutation(len(cand))[:cfg.route_patch_tries]:
        c = tuple(cand[k])
        disk = (ii - c[0]) ** 2 + (jj - c[1]) ** 2 <= (patch / hs) ** 2
        s_mask = spawn & passable & disk
        if s_mask.sum() < cfg.min_start_cells:
            continue
        c_id = int(np.ravel_multi_index(c, (W, H)))
        dc_flat, pred = dijkstra(graph, directed=False, indices=c_id, return_predecessors=True)
        dc = dc_flat.reshape(W, H)
        # doorways crossed along the shortest route from the patch centre to every cell (dynamic programme over the
        # shortest-path tree, in order of distance)
        order = np.argsort(dc_flat)
        order = order[np.isfinite(dc_flat[order])]
        dflat = door_id.ravel()
        cross = np.zeros(W * H, dtype=np.int16)
        for node in order[1:]:
            pnode = pred[node]
            cross[node] = cross[pnode] + (1 if dflat[node] and dflat[node] != dflat[pnode] else 0)
        min_doors = getattr(cfg, 'min_doorways', 1)
        route_doors_ok = (cross.reshape(W, H) >= min_doors) & (cross.reshape(W, H) <= cfg.max_doorways)
        r = float(dc[s_mask].max())
        if not np.isfinite(r) or hi - r <= lo + r:
            continue
        lab, cnt = _doorway_counts(hts, wall_h, doors, c, hs, px, t)
        door_ok = np.isin(lab, np.nonzero((cnt >= 1) & (cnt <= cfg.max_doorways))[0])
        g_mask = goal & passable & exit_ok & door_ok & route_doors_ok & (dc >= lo + r) & (dc <= hi - r)
        ratio = getattr(cfg, 'min_detour_ratio', None)
        if ratio:
            # Detour rule for EVERY pair: d(s, g) >= d(c, g) - r (triangle inequality on the route metric) and
            # |s - g| <= |c - g| + e (e = largest straight distance from c to a start cell), so
            # d(c, g) - r >= ratio * (|c - g| + e) gives d(s, g) >= ratio * |s - g| for all starts s.
            e = float(np.sqrt(((np.argwhere(s_mask) - np.array(c)) ** 2).sum(1)).max()) * hs
            straight_c = np.sqrt((ii - c[0]) ** 2 + (jj - c[1]) ** 2) * hs
            g_mask &= (dc - r) >= ratio * (straight_c + e)
        if g_mask.sum() >= cfg.min_goal_cells:
            return dict(spawn=s_mask, goal=g_mask, centre_xy=(c[0] * hs, c[1] * hs), patch_route_radius=round(r, 2),
                        centre_route_band=(round(lo + r, 2), round(hi - r, 2)), start_cells=int(s_mask.sum()),
                        goal_cells=int(g_mask.sum()), min_doorways=min_doors,
                        min_detour_ratio=getattr(cfg, 'min_detour_ratio', None))
    return None


def build_rooms(difficulty: float, cfg, rng: np.random.Generator):
    """Build a tile; if the route rules cannot be met (rare), rebuild with the next layout from the same rng."""
    for _attempt in range(getattr(cfg, 'max_layout_attempts', 10)):
        out = _build_rooms_once(difficulty, cfg, rng)
        if out is not None:
            return out
    raise RuntimeError('rooms terrain: no layout satisfied the start/goal route rules')


@height_field_to_mesh
def rooms_terrain(difficulty: float, cfg: "rcfg.HfRoomsTerrainCfg") -> np.ndarray:
    rng = _get_rng(cfg)
    heights, goal, spawn, _ = build_rooms(difficulty, cfg, rng)
    if cfg.add_goal:
        cfg.height_field_visual = torch.from_numpy(heights.copy()).unsqueeze(0)
        cfg.height_field_valid_mask = torch.from_numpy(goal.copy()).unsqueeze(0)
        cfg.height_field_platform_mask = torch.from_numpy(np.zeros_like(goal)).unsqueeze(0)
        cfg.height_field_spawn_mask = torch.from_numpy(spawn.copy()).unsqueeze(0)
    return heights
