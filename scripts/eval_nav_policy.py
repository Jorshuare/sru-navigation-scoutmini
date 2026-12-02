# Copyright (c) 2026, Joshua.
# SPDX-License-Identifier: MIT
#
# Evaluate a navigation policy (actions [v, omega]) on a fixed terrain layout.
# Per sub-terrain: success, crash, tipped, fell, timeout, close contact, reversing,
# mean forward speed, mean |yaw rate|. Crash = any part of the rover touching an
# obstacle (mdp.any_part_obstacle_contact) unless --base_link_crash (base_link only,
# the rule used for the paper's numbers).

import argparse
from collections import defaultdict

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=192)
parser.add_argument("--steps", type=int, default=2000)
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--experiment_name", type=str, required=True)
parser.add_argument("--load_run", type=str, required=True)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--result", type=str, required=True)
parser.add_argument("--terrain_seed", type=int, default=60)
parser.add_argument("--cam_z", type=float, default=None,
                    help="2026-11-15: camera height above base_link (m); training 0.257 (= 0.457 m above the floor); real robot 0.81 m above the floor -> 0.61")
parser.add_argument("--max_reverse", type=float, default=None,
                    help="2026-11-15: override the task's reverse speed cap (m/s), e.g. 0 = forward only; default = the task's own")
parser.add_argument("--base_link_crash", action="store_true", default=False,
                    help="v5's crash rule (base_link contact only) instead of the any-part rule")
parser.add_argument("--fov_mask_deg", type=float, nargs=2, default=None, metavar=("HFOV", "VFOV"),
                    help="2026-10-13 FOV sweep: blank the policy's depth pixels outside a centred HFOV x VFOV window "
                         "(set to 0 = the encoder's 'invalid / no return' value) before encoding; same camera, same "
                         "intrinsics. The critic's image is untouched (not used for acting).")
parser.add_argument("--terrain_override", default=None, choices=["maze_d1", "maze_solid", "trap", "rooms", "rooms_easy", "rooms_detour", "standard"],
                    help="2026-10-30 memory test: maze_d1 = the task's maze sub-terrain alone at difficulty 1.0 "
                         "(DFS maze, but half the wall cells are random smaller obstacles, as trained: porous); maze_solid = "
                         "the same with every wall cell a full block (randomize_wall off: a real maze, dead ends); trap = the dead-end trap "
                         "(terrains/hf_terrains_memory.py); rooms (2026-11-12) = indoor rooms terrain alone, doorways 1.4 -> 0.8 m over "
                         "difficulty 0-1 (terrains/hf_terrains_rooms.py). Same tile size/grid as the task.")
parser.add_argument("--min_goal_dist", type=float, default=None,
                    help="re-draw goals closer than this to the start (m, straight line; 20 tries, as training's option)")
parser.add_argument("--action_stats", action="store_true", default=False,
                    help="2026-11-01: log the policy's pre-clamp (v, omega) command and the robot's actual yaw rate "
                         "(saturation share, percentiles, actual/commanded turn ratio)")
parser.add_argument("--zero_reset", action="store_true", default=False,
                    help="2026-11-01: start every episode with ZERO recurrent memory (as the ROS controller does), "
                         "instead of training's copy of a random other robot's memory")
parser.add_argument("--start_stats", action="store_true", default=False,
                    help="2026-11-01: per episode, how far the robot moves AWAY from the goal in its first 5 s, "
                         "binned by the goal's initial bearing")
parser.add_argument("--per_env", action="store_true", default=False,
                    help="also print each env's tile difficulty and how its episodes ended (env = the robot "
                         "play.py's --depth_env follows; same tiles for the same --num_envs and seed)")
parser.add_argument("--episode_s", type=float, default=None, help="episode time limit (s); the actor never sees it")
parser.add_argument("--difficulty", type=float, default=None,
                    help="with --terrain_override: every tile at this difficulty (0-1) instead of the override's "
                         "default (mazes 1.0, trap 0-1); trap 0.5 = U 8 m wide, 5.5 m deep")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import os  # noqa: E402

import gymnasium as gym  # noqa: E402
import math  # noqa: E402

import torch  # noqa: E402

import navigation_template  # noqa: F401,E402
import navigation_template.mdp as mdp  # noqa: E402
from isaaclab.managers import SceneEntityCfg  # noqa: E402
from isaaclab.terrains.terrain_generator import TerrainGenerator  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import get_checkpoint_path  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

CLOSE_DIST = 0.40
OBSTACLE_HEIGHT = 0.15
REVERSE_SPEED = 0.05


def nearest_obstacle_dist(scanner, robot_xy):
    hits = scanner.data.ray_hits_w
    down = scanner.data.pos_w[:, 2:3] - hits[..., 2]
    above = down.median(dim=1, keepdim=True).values - down
    d = (hits[..., :2] - robot_xy[:, None, :]).norm(dim=-1)
    d = torch.where(above > OBSTACLE_HEIGHT, d, torch.full_like(d, float("inf")))
    return d.min(dim=1).values

LABELS = {"early_termination": "success", "base_contact": "crash", "large_pitch_angle": "tipped",
          "terrain_fall": "fell_off", "fell_into_hole": "fell_hole", "time_out": "timeout"}


def main():
    out = open(args_cli.result, "w")

    def log(msg):
        print(msg, flush=True)
        out.write(str(msg) + "\n")
        out.flush()

    env_cfg = load_cfg_from_registry(args_cli.task, "env_cfg_entry_point")
    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
    agent_cfg.experiment_name, agent_cfg.load_run, agent_cfg.load_checkpoint = (
        args_cli.experiment_name, args_cli.load_run, args_cli.checkpoint)
    env_cfg.scene.num_envs = args_cli.num_envs
    if args_cli.cam_z is not None:
        _p = tuple(env_cfg.scene.raycast_camera.offset.pos)
        env_cfg.scene.raycast_camera.offset.pos = (_p[0], _p[1], args_cli.cam_z)
        print("[eval] camera offset", env_cfg.scene.raycast_camera.offset.pos, flush=True)
    if args_cli.max_reverse is not None:
        env_cfg.actions.velocity_command.max_reverse_velocity = args_cli.max_reverse
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device
    env_cfg.scene.terrain.terrain_generator.seed = args_cli.terrain_seed
    if args_cli.terrain_override is not None:
        import copy as _copy
        gen_o = _copy.deepcopy(env_cfg.scene.terrain.terrain_generator)
        if args_cli.terrain_override in ("maze_d1", "maze_solid"):
            sub = _copy.deepcopy(gen_o.sub_terrains["maze"])
            sub.proportion = 1.0
            if args_cli.terrain_override == "maze_solid":
                sub.randomize_wall = False
                # 2026-10-30: at 6 x 30 tiles the solid maze's ground mesh (10.1 M triangles) fails PhysX
                # cooking ("Unable to create triangle mesh") and the rovers fall through; 6 x 20 cooks
                gen_o.num_cols = 20
            gen_o.sub_terrains = {args_cli.terrain_override: sub}
            gen_o.difficulty_range = (1.0, 1.0)
        elif args_cli.terrain_override == "standard":
            # 2026-11-13: the original training terrain (maze/non_maze/pits, difficulty 0.5-1.0), whatever the task's own
            # terrain is - for retention checks of fine-tunes trained on another terrain mix
            from navigation_template.terrains.maze_config import SCOUT_MINI_MAZE_TERRAIN_CFG
            gen_o = _copy.deepcopy(SCOUT_MINI_MAZE_TERRAIN_CFG)
            gen_o.seed = args_cli.terrain_seed
        elif args_cli.terrain_override == "rooms":
            from navigation_template.terrains.hf_terrains_rooms_cfg import HfRoomsTerrainCfg
            gen_o.sub_terrains = {"rooms": HfRoomsTerrainCfg(proportion=1.0, add_goal=True, difficulty_range_in=(0.0, 1.0))}
            gen_o.difficulty_range = (0.0, 1.0)
        elif args_cli.terrain_override == "rooms_easy":
            # 2026-11-13: the easy rooms stage (indoor_mix_config.ROOMS_EASY_OVERRIDES), difficulty 0-1 = doorways 1.6 -> 1.0 m
            from navigation_template.terrains.hf_terrains_rooms_cfg import HfRoomsTerrainCfg
            from navigation_template.terrains.indoor_mix_config import ROOMS_EASY_OVERRIDES
            gen_o.sub_terrains = {"rooms_easy": HfRoomsTerrainCfg(proportion=1.0, add_goal=True, difficulty_range_in=(0.0, 1.0),
                                                                  **ROOMS_EASY_OVERRIDES)}
            gen_o.difficulty_range = (0.0, 1.0)
        elif args_cli.terrain_override == "rooms_detour":
            # 2026-11-14: detour rooms (indoor_mix_config.ROOMS_DETOUR_OVERRIDES): goal behind a wall, route 8-20 m and
            # >= 2x the straight line for every start/goal pair; difficulty 0-1 = doorways 1.6 -> 1.0 m
            from navigation_template.terrains.hf_terrains_rooms_cfg import HfRoomsTerrainCfg
            from navigation_template.terrains.indoor_mix_config import ROOMS_DETOUR_OVERRIDES
            gen_o.sub_terrains = {"rooms_detour": HfRoomsTerrainCfg(proportion=1.0, add_goal=True, difficulty_range_in=(0.0, 1.0),
                                                                    **ROOMS_DETOUR_OVERRIDES)}
            gen_o.difficulty_range = (0.0, 1.0)
        else:
            from navigation_template.terrains.hf_terrains_memory_cfg import HfDeadEndTrapTerrainCfg
            gen_o.sub_terrains = {"dead_end_trap": HfDeadEndTrapTerrainCfg(proportion=1.0, add_goal=True)}
            gen_o.difficulty_range = (0.0, 1.0)
        gen_o.curriculum = False
        if args_cli.difficulty is not None:
            gen_o.difficulty_range = (args_cli.difficulty, args_cli.difficulty)
        env_cfg.scene.terrain.terrain_generator = gen_o
    if args_cli.min_goal_dist is not None:
        env_cfg.commands.robot_goal.min_spawn_goal_distance = args_cli.min_goal_dist
    if args_cli.episode_s is not None:
        env_cfg.episode_length_s = args_cli.episode_s
    if not args_cli.base_link_crash:
        env_cfg.terminations.base_contact.func = mdp.any_part_obstacle_contact
        env_cfg.terminations.base_contact.params = {
            "sensor_cfg": SceneEntityCfg("contact_forces"), "body_threshold": 1.0, "wheel_ratio": 2.0, "wheel_force": 40.0,
        }
    else:
        # v5's own rule, set explicitly: tasks from v20 on train with the any-part rule
        env_cfg.terminations.base_contact.func = mdp.illegal_contact_navigation
        env_cfg.terminations.base_contact.params = {
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["base_link"]), "threshold": 1.0,
        }

    by_id = {id(v): k for k, v in env_cfg.scene.terrain.terrain_generator.sub_terrains.items()}
    cell_name = {}
    cell_diff = {}  # 2026-10-30: (row, col) -> the difficulty the generator drew for that tile
    last_diff = [None]
    orig = TerrainGenerator._add_sub_terrain
    orig_mesh = TerrainGenerator._get_terrain_mesh

    def patched(self, mesh, origin, row, col, sub_cfg):
        cell_name[(row, col)] = by_id.get(id(sub_cfg), "UNKNOWN")
        cell_diff[(row, col)] = last_diff[0]
        return orig(self, mesh, origin, row, col, sub_cfg)

    def patched_mesh(self, difficulty, cfg):
        last_diff[0] = difficulty
        return orig_mesh(self, difficulty, cfg)

    TerrainGenerator._add_sub_terrain = patched
    TerrainGenerator._get_terrain_mesh = patched_mesh
    resume = get_checkpoint_path(os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)),
                                 agent_cfg.load_run, agent_cfg.load_checkpoint)
    env = gym.make(args_cli.task, cfg=env_cfg)
    wrapped = RslRlVecEnvWrapper(env)
    TerrainGenerator._add_sub_terrain = orig
    TerrainGenerator._get_terrain_mesh = orig_mesh
    u = env.unwrapped
    log(f"checkpoint: {resume}")
    log(f"task: {args_cli.task}  robot: {os.path.basename(env_cfg.scene.robot.spawn.usd_path)}  "
        f"solver: {'PGS' if env_cfg.sim.physx.solver_type == 0 else 'TGS'}  "
        f"crash rule: {'base_link only' if args_cli.base_link_crash else 'any part'}")
    gen = env_cfg.scene.terrain.terrain_generator
    log(f"sub_terrains: {list(gen.sub_terrains)}  difficulty_range: {gen.difficulty_range}")
    ti = u.scene.terrain
    names = [cell_name.get((ti.terrain_levels[i].item(), ti.terrain_types[i].item()), "UNKNOWN")
             for i in range(args_cli.num_envs)]
    terrains = sorted(set(names))
    env_diff = [cell_diff.get((ti.terrain_levels[i].item(), ti.terrain_types[i].item())) for i in range(args_cli.num_envs)]
    per_env = [defaultdict(int) for _ in range(args_cli.num_envs)]
    log(f"envs per terrain: { {t: names.count(t) for t in terrains} }  (terrain seed {args_cli.terrain_seed})")
    log(f"episode limit: {env_cfg.episode_length_s} s  min goal distance: "
        f"{env_cfg.commands.robot_goal.min_spawn_goal_distance} m")
    log(f"first env origins: {[tuple(round(float(x), 2) for x in u.scene.env_origins[i, :2]) for i in range(3)]}")

    runner = OnPolicyRunner(wrapped, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume, load_optimizer=False)  # evaluation needs no optimizer
    ac = runner.alg.actor_critic
    ac.eval()
    active = u.termination_manager.active_terms
    robot = u.scene["robot"]
    scanner = u.scene.sensors["height_scanner_critic"]
    ends = {t: defaultdict(int) for t in terrains}
    ep_close = torch.zeros(u.num_envs, dtype=torch.bool, device=u.device)
    cam = u.scene.sensors["raycast_camera"]
    if args_cli.fov_mask_deg is not None:
        # keep pixel (u, v) iff its centre ray lies within +-HFOV/2, +-VFOV/2 of the optical axis
        import math as _m
        H_img, W_img = cam.image_shape
        K = cam.data.intrinsic_matrices[0]
        fx, fy, cx, cy = K[0, 0].item(), K[1, 1].item(), K[0, 2].item(), K[1, 2].item()
        uu = torch.arange(W_img, device=u.device) + 0.5
        vv = torch.arange(H_img, device=u.device) + 0.5
        keep_u = (torch.abs(uu - cx) / fx) <= _m.tan(_m.radians(args_cli.fov_mask_deg[0] / 2))
        keep_v = (torch.abs(vv - cy) / fy) <= _m.tan(_m.radians(args_cli.fov_mask_deg[1] / 2))
        fov_drop = ~(keep_v[:, None] & keep_u[None, :]).reshape(-1)  # (H*W,), row-major like the camera buffer
        names_p = u.observation_manager._group_obs_term_names["policy"]
        tcfg = u.observation_manager._group_obs_term_cfgs["policy"][names_p.index("depth_image")]
        _orig_depth_func = tcfg.func

        def _masked_depth(env_, **kw):
            buf = env_.scene.sensors[kw["sensor_cfg"].name].data.output["distance_to_image_plane"]
            flat = buf.view(buf.shape[0], -1)
            saved = flat[:, fov_drop].clone()
            flat[:, fov_drop] = 0.0
            try:
                return _orig_depth_func(env_, **kw)
            finally:
                flat[:, fov_drop] = saved

        tcfg.func = _masked_depth
        log(f"FOV MASK: policy sees {args_cli.fov_mask_deg[0]:.1f} x {args_cli.fov_mask_deg[1]:.1f} deg "
            f"(camera {2 * _m.degrees(_m.atan(cx / fx)):.1f} x {2 * _m.degrees(_m.atan(cy / fy)):.1f}): "
            f"{int(keep_u.sum())} x {int(keep_v.sum())} of {W_img} x {H_img} pixels kept, rest = 0 (invalid)")
    obs, _ = wrapped.reset()
    pobs = obs
    ac.memory_a.hidden_states = None
    ac.memory_c.hidden_states = None
    # 2026-10-30: per-episode start-goal distance (2-D, straight line) and duration
    goal_cmd = u.command_manager.get_term("robot_goal")

    def start_goal_dist():
        return (goal_cmd.goal_position_world[:, :2] - goal_cmd.spawn_position_world[:, :2]).norm(dim=1)

    ep_dist = start_goal_dist().clone()
    act_log, yaw_log = [], []
    START_STEPS = int(round(5.0 / u.step_dt))
    st_d0 = torch.zeros(u.num_envs, device=u.device); st_bear = torch.zeros_like(st_d0); st_rise = torch.zeros_like(st_d0)
    st_rows = []  # (bearing rad, max rise m in first 5 s, episode steps, success) per finished episode
    ep_steps = torch.zeros(u.num_envs, dtype=torch.long, device=u.device)
    DIST_BINS = [0, 5, 10, 15, 20, 25, 1e9]
    by_dist = defaultdict(lambda: defaultdict(int))
    succ_times, all_dists = [], []
    with torch.no_grad():
        for _ in range(args_cli.steps):
            act = ac.act_inference(pobs)
            if args_cli.action_stats:
                dd = u.action_manager._terms["velocity_command"]
                pre = act[:, :2] * dd._scale + dd._offset
                act_log.append((pre.cpu(), dd.cfg.max_linear_velocity, dd.cfg.max_angular_velocity))
            obs, _, dones, _ = wrapped.step(act)
            pobs = obs
            if args_cli.zero_reset:
                ac.memory_a.reset(dones, use_random_init=False)
                ac.memory_c.reset(dones, use_random_init=False)
            else:
                ac.reset(dones)
            if args_cli.start_stats:
                cur_d = (goal_cmd.goal_position_world[:, :2] - robot.data.root_pos_w[:, :2]).norm(dim=1)
                fresh = ep_steps == 0  # first live step of the episode (ep_steps counts up after this)
                if fresh.any():
                    rel = goal_cmd._get_unscaled_command()[:, :2]
                    st_d0[fresh] = cur_d[fresh]
                    st_bear[fresh] = torch.atan2(rel[:, 1], rel[:, 0]).abs()[fresh]
                    st_rise[fresh] = 0.0
                early = (ep_steps < START_STEPS) & ~dones.bool()
                st_rise[early] = torch.maximum(st_rise[early], cur_d[early] - st_d0[early])
            live = ~dones.bool()  # on an env's terminal step it has already been reset
            close = (nearest_obstacle_dist(scanner, robot.data.root_pos_w[:, :2]) < CLOSE_DIST) & live
            vx = robot.data.root_lin_vel_b[:, 0]
            wz = robot.data.root_ang_vel_b[:, 2]
            ep_close |= close
            if args_cli.action_stats:
                clamped_w = act_log[-1][0][:, 1].clamp(-act_log[-1][2], act_log[-1][2])
                yaw_log.append((wz.cpu(), vx.cpu(), clamped_w, live.cpu()))
            for e in torch.nonzero(live).flatten().tolist():
                t = names[e]
                ends[t]["steps"] += 1
                ends[t]["close_steps"] += int(close[e])
                ends[t]["rev_steps"] += int(vx[e] < -REVERSE_SPEED)
                ends[t]["speed_sum"] += float(vx[e])
                ends[t]["yawrate_sum"] += float(wz[e].abs())
            per = {n: u.termination_manager.get_term(n) for n in active}
            ep_steps += 1
            new_dist = start_goal_dist()
            if args_cli.start_stats:
                for e in torch.nonzero(dones).flatten().tolist():
                    succ = "early_termination" in per and bool(per["early_termination"][e])
                    st_rows.append((float(st_bear[e]), float(st_rise[e]), int(ep_steps[e]), succ))
            for e in torch.nonzero(dones).flatten().tolist():
                d0 = float(ep_dist[e])
                b = next(i for i in range(len(DIST_BINS) - 1) if d0 < DIST_BINS[i + 1])
                by_dist[b]["episodes"] += 1
                all_dists.append(d0)
                for n, v in per.items():
                    if bool(v[e]):
                        by_dist[b][n] += 1
                if "early_termination" in per and bool(per["early_termination"][e]):
                    succ_times.append(float(ep_steps[e]) * u.step_dt)
                per_env[e]["episodes"] += 1
                for n, v in per.items():
                    if bool(v[e]):
                        per_env[e][n] += 1
                ep_dist[e] = new_dist[e]
                ep_steps[e] = 0
                t = names[e]
                ends[t]["episodes"] += 1
                ends[t]["close_eps"] += int(ep_close[e])
                ep_close[e] = False
                for n, v in per.items():
                    if bool(v[e]):
                        ends[t][n] += 1
    log("=" * 100)
    for t in terrains + ["ALL"]:
        if t == "ALL":
            agg = defaultdict(int)
            for tt in terrains:
                for k2, v2 in ends[tt].items():
                    agg[k2] += v2
        else:
            agg = ends[t]
        n = max(agg["episodes"], 1)
        steps = max(agg["steps"], 1)
        outcome = "  ".join(f"{LABELS.get(k, k)}={agg[k] / n * 100:5.1f}%" for k in active)
        log(f"--- {t:16s} episodes={agg['episodes']:5d}  {outcome}  | close-contact eps={agg['close_eps'] / n * 100:5.1f}%  "
            f"reversing={agg['rev_steps'] / steps * 100:5.1f}%  mean vx={agg['speed_sum'] / steps:+.2f} m/s  "
            f"mean |yaw rate|={agg['yawrate_sum'] / steps:.2f} rad/s")
    if all_dists:
        ad = torch.tensor(all_dists)
        log(f"start-goal distance (straight line): mean {ad.mean():.1f} m, min {ad.min():.1f}, max {ad.max():.1f}")
        for b in sorted(by_dist):
            agg = by_dist[b]
            n = max(agg["episodes"], 1)
            hi = DIST_BINS[b + 1]
            rng_s = f"{DIST_BINS[b]:>2d}-{int(hi):<2d} m" if hi < 1e8 else f"{DIST_BINS[b]:>2d}+    m"
            outcome = "  ".join(f"{LABELS.get(k, k)}={agg[k] / n * 100:5.1f}%" for k in active)
            log(f"--- goal {rng_s}  episodes={agg['episodes']:5d}  {outcome}")
    if env_diff[0] is not None:
        # by tile difficulty (dead-end trap: difficulty sets the U's width and depth)
        for lo, hi in ((0.0, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1.0001)):
            agg = defaultdict(int)
            for e in range(args_cli.num_envs):
                if lo <= env_diff[e] < hi:
                    for k2, v2 in per_env[e].items():
                        agg[k2] += v2
            if agg["episodes"]:
                n = agg["episodes"]
                outcome = "  ".join(f"{LABELS.get(k, k)}={agg[k] / n * 100:5.1f}%" for k in active)
                log(f"--- difficulty {lo:.2f}-{min(hi, 1.0):.2f}  episodes={n:5d}  {outcome}")
    if args_cli.per_env:
        for e in range(args_cli.num_envs):
            pe = per_env[e]
            d = f"{env_diff[e]:.2f}" if env_diff[e] is not None else "?"
            log(f"env {e:3d}  tile ({ti.terrain_levels[e].item()},{ti.terrain_types[e].item()})  difficulty {d}  "
                f"episodes {pe['episodes']:3d}  success {pe['early_termination']:3d}  timeout {pe['time_out']:3d}  "
                f"crash {pe['base_contact']:3d}")
    if st_rows:
        long_ = [r for r in st_rows if r[2] >= START_STEPS]
        log(f"start stats (first 5 s, episodes lasting >= 5 s, n={len(long_)}; zero_reset={args_cli.zero_reset}):")
        for lo, hi in ((0, 30), (30, 60), (60, 120), (120, 181)):
            g = [r for r in long_ if lo <= math.degrees(r[0]) < hi]
            if g:
                rise = torch.tensor([r[1] for r in g])
                log(f"--- start bearing {lo:3d}-{hi:3d} deg  episodes={len(g):5d}  mean rise {rise.mean():.2f} m  "
                    f"rise>1m {(rise > 1).float().mean() * 100:5.1f}%  rise>3m {(rise > 3).float().mean() * 100:5.1f}%  "
                    f"success {sum(r[3] for r in g) / len(g) * 100:5.1f}%")
    if act_log:
        P = torch.stack([x[0] for x in act_log])  # steps x envs x 2, pre-clamp
        vmax, wmax = act_log[0][1], act_log[0][2]
        W = P[..., 1].flatten().abs()
        V = P[..., 0].flatten()
        log(f"action stats: pre-clamp |omega| > {wmax:.3f} on {(W > wmax).float().mean() * 100:.1f}% of steps; "
            f"|omega| median {W.median():.2f} p90 {W.quantile(.9):.2f} max {W.max():.2f} rad/s; "
            f"v > {vmax:.2f} on {(V > vmax).float().mean() * 100:.1f}%, v median {V.median():+.2f} p90 {V.quantile(.9):+.2f}")
        WZ = torch.stack([x[0] for x in yaw_log]).flatten(); VX = torch.stack([x[1] for x in yaw_log]).flatten()
        CW = torch.stack([x[2] for x in yaw_log]).flatten(); LV = torch.stack([x[3] for x in yaw_log]).flatten()
        for lab, m in (("all", LV), ("driving vx>0.5", LV & (VX > 0.5)), ("near-spin |vx|<0.2", LV & (VX.abs() < 0.2))):
            m = m & (CW.abs() > 0.3)
            if m.any():
                ratio = (WZ[m] * CW[m].sign()).sum() / CW[m].abs().sum()
                log(f"action stats: actual yaw rate / commanded (clamped) omega, {lab}: {ratio:.2f} (n={int(m.sum())})")
    if succ_times:
        st = torch.tensor(succ_times)
        log(f"time to goal (successes): median {st.median():.1f} s, p90 {st.quantile(.9):.1f} s, n={len(st)}")
    out.close()
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
