# Copyright (c) 2022-2025, Fan Yang and Per Frivik, ETH Zurich.
# All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Navigation environment configuration.

This module provides the base environment configuration for navigation tasks
with visual perception using depth cameras.
"""

import math
import os
from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns, RayCasterCameraCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import navigation_template.mdp as mdp
# Imported directly (not via the `mdp.*` wildcard namespace) because
# `disable_backward_penalty_after_steps` is defined TWICE in this codebase -
# once in curriculums.py (operates on the reward term's weight, matches this
# fix's intent) and once in events.py (operates on an action-term attribute
# that Scout Mini's DifferentialDriveAction doesn't have - a silent no-op).
# `from .events import *` runs after `from .curriculums import *` in
# mdp/__init__.py, so `mdp.disable_backward_penalty_after_steps` was
# resolving to the broken one. Importing the module directly sidesteps the
# collision instead of relying on import order.
from navigation_template.mdp import curriculums as nav_curriculums
from navigation_template.mdp.custom_noise import DeltaTransformationNoiseCfg
from navigation_template.mdp.delay_manager import ObservationDelayManagerCfg
from navigation_template.assets import ISAACLAB_NAV_TASKS_ASSETS_DIR

##
# Pre-defined configs
##
from navigation_template.terrains import SCOUT_MINI_MAZE_TERRAIN_CFG  # isort: skip

# Constants
LEG_JOINT_NAMES = [".*HAA", ".*HFE", ".*KFE"]
LEG_BODY_NAMES = [".*HIP", ".*THIGH", ".*SHANK"]
WHEEL_JOINT_NAMES = [".*WHEEL"]
WHEEL_BODY_NAMES = [".*WHEEL_L"]
PLANNING_FREQ = 5.0  # Hz

##
# Scene definition
##


@configclass
class MySceneCfg(InteractiveSceneCfg):
    """Configuration for the terrain scene with a legged robot."""

    # ground terrain
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=SCOUT_MINI_MAZE_TERRAIN_CFG,
        max_init_terrain_level=0,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            restitution=0.1,
            static_friction=1.0,
            dynamic_friction=0.8,
            compliant_contact_stiffness=5e5,
            compliant_contact_damping=300.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
            project_uvw=True,
            texture_scale=(0.25, 0.25),
        ),
        debug_vis=False,
    )
    # robots
    robot: ArticulationCfg = MISSING

    raycast_camera = RayCasterCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        mesh_prim_paths=["/World/ground"],
        update_period=0,
        offset=RayCasterCameraCfg.OffsetCfg(
            pos=(0.4761, 0.0035, 0.1055), rot=(0.9848078, 0.0, 0.1736482, 0.0), convention="world"  # 20 degrees
        ),
        data_types=["distance_to_image_plane"],
        debug_vis=False,
        max_distance=11.0,
        # NOTE: upstream builds this via `PinholeCameraPatternCfg.from_ros_camera_info(
        # fx=72.7025, fy=72.7025, cx=94.4457, cy=62.5424, width=192, height=120,
        # downsample_factor=3)` - that classmethod does not exist in this server's
        # installed IsaacLab v2.1.1 (confirmed by grepping the source; a real
        # version mismatch between what this repo was written against and what's
        # installed here, not something to silently paper over). Reproduced the
        # identical result using the classmethod that IS available
        # (`from_intrinsic_matrix`) by pre-applying the same fx/fy/cx/cy /= 3,
        # width/height //= 3 scaling `from_ros_camera_info`'s docstring/behavior
        # implies (downsample_factor scales the raycast resolution down from the
        # real camera_info sample's resolution, not a separate post-process step -
        # confirmed since PinholeCameraPatternCfg's width/height fields are the
        # actual raycasting resolution). Values below are 72.7025/3, 94.4457/3,
        # 62.5424/3, 192//3, 120//3 - unchanged from upstream, not re-derived.
        pattern_cfg=patterns.PinholeCameraPatternCfg.from_intrinsic_matrix(
            intrinsic_matrix=[24.234166666666667, 0.0, 31.4819, 0.0, 24.234166666666667, 20.847466666666666, 0.0, 0.0, 1.0],
            width=64,
            height=40,
        ),
    )

    height_scanner_critic = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        # attach_yaw_only=True,
        ray_alignment='yaw',
        pattern_cfg=patterns.GridPatternCfg(resolution=0.2, size=[10.0, 10.0]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )

    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    # lights
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


##
# MDP settings
##


@configclass
class CommandsCfg:
    """Command specifications for the MDP."""

    robot_goal = mdp.RobotNavigationGoalCommandCfg(
        asset_name="robot",
        # Large value to disable automatic resampling - goals only change on episode reset
        # Note: math.inf doesn't work with PyTorch's uniform_(), so we use 1e9 (~31 years)
        resampling_time_range=(1e9, 1e9),
        debug_vis=True,
    )


@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    velocity_command = mdp.PerceptiveNavigationSE2ActionCfg(
        asset_name="robot",
        low_level_position_action=mdp.JointPositionActionCfg(
            asset_name="robot", joint_names=[".*HAA", ".*HFE", ".*KFE"], scale=0.5, use_default_offset=True
        ),
        low_level_velocity_action=mdp.JointVelocityActionCfg(
            asset_name="robot", joint_names=[".*WHEEL"], scale=5.0, use_default_offset=True
        ),
        low_level_decimation=4,
        low_level_policy_file=os.path.join(
            ISAACLAB_NAV_TASKS_ASSETS_DIR, "Policies", "locomotion", "aow_d", "policy_blind_3_1.pt"
        ),
        observation_group="low_level_policy",
        policy_scaling=[1.5, 1.0, 1.0],
        use_raw_actions=True,
        policy_distr_type="gaussian",
    )


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        base_lin_vel = ObsTerm(
            func=mdp.base_lin_vel_delayed, noise=Unoise(n_min=-0.2, n_max=0.2)
        )
        base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel_delayed, noise=Unoise(n_min=-0.1, n_max=0.1)
        )
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity_delayed, noise=Unoise(n_min=-0.1, n_max=0.1)
        )
        last_action = ObsTerm(func=mdp.last_action)
        target_position = ObsTerm(
            func=mdp.generated_commands_reshaped_delayed,
            params={"command_name": "robot_goal", "flatten": True},
            noise=DeltaTransformationNoiseCfg(rotation=0.1, translation=0.5, noise_prob=0.1, remove_dist=False),
        )
        depth_image = ObsTerm(
            func=mdp.depth_image_noisy_delayed, params={"sensor_cfg": SceneEntityCfg("raycast_camera")}
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        """Observations for critic group."""

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        last_action = ObsTerm(func=mdp.last_action)
        target_position = ObsTerm(
            func=mdp.generated_commands_reshaped, params={"command_name": "robot_goal", "flatten": True}
        )
        time_normalized = ObsTerm(func=mdp.time_normalized, params={"command_name": "robot_goal"})
        height_scan_critic = ObsTerm(
            func=mdp.height_scan_feat, params={"sensor_cfg": SceneEntityCfg("height_scanner_critic")}
        )
        depth_image = ObsTerm(func=mdp.depth_image_prefect, params={"sensor_cfg": SceneEntityCfg("raycast_camera")})

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class LowLevelPolicyCfg(ObsGroup):
        """Observations for low-level policy."""

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.1, n_max=0.1))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.1, n_max=0.1))
        velocity_commands = ObsTerm(func=mdp.generated_actions, params={"action_name": "velocity_command"})
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.2, n_max=0.2))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-1.5, n_max=1.5))
        actions = ObsTerm(func=mdp.last_low_level_action, params={"action_term": "velocity_command"})

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class MetricsCfg(ObsGroup):
        """Observations for metrics tracking."""

        in_goal = ObsTerm(func=mdp.in_goal)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    # Observation groups
    metrics: MetricsCfg = MetricsCfg()
    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()
    low_level_policy: LowLevelPolicyCfg = LowLevelPolicyCfg()

@configclass
class EventCfg:
    """Configuration for events."""

    # Startup events
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.8, 1.2),
            "dynamic_friction_range": (0.7, 1.0),
            "restitution_range": (0.0, 0.1),
            "num_buckets": 64,
        },
    )

    # Reset events
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.0, 0.0), "y": (-0.0, 0.0), "yaw": (-math.pi, math.pi)},
            "velocity_range": {"x": (-0.0, 0.0), "y": (-0.0, 0.0), "z": (-0.0, 0.0)},
        },
    )

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={"position_range": (0.5, 1.5), "velocity_range": (0.0, 0.0)},
    )

    randomize_camera_height = EventTerm(
        func=mdp.randomize_camera_height,
        mode="reset",
        params={
            "height_range": 0.1,
            "roll_angle_range": 5.0,
            "pitch_angle_range": 5.0,
            "yaw_angle_range": 5.0,
            "asset_cfg": SceneEntityCfg("raycast_camera"),
        },
    )

    randomize_action_scale = EventTerm(
        func=mdp.randomize_action_scale,
        mode="reset",
        params={
            "scale_range_x": (0.8, 1.2),
            "scale_range_y": (0.6, 1.0),
            "scale_range_theta": (0.8, 1.2),
            "scale_range_xb": 0.1,
            "scale_range_yb": 0.2,
            "scale_range_thetab": 0.1,
            "action_term": "velocity_command",
        },
    )

    reset_delay_buffer = EventTerm(
        func=mdp.reset_and_randomize_delay_buffer,
        mode="reset",
    )

    randomize_low_pass_filter_alpha = EventTerm(
        func=mdp.randomize_low_pass_filter_alpha,
        mode="reset",
        params={
            "alpha_range": (0.4, 0.9),
            "action_term": "velocity_command",
            "per_dimension": True,
            "alpha_range_vx": (0.4, 0.9),
            "alpha_range_vy": (0.4, 0.9),
            "alpha_range_omega": (0.4, 0.9),
        },
    )

    # Interval events
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(0.2, 5.0),
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}},
    )

@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    # Penalties
    joint_acc_l2_joint = RewTerm(
        func=mdp.joint_acc_l2,
        weight=-1e-7,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES + WHEEL_JOINT_NAMES)},
    )

    lateral_movement = RewTerm(func=mdp.lateral_movement, weight=-0.1)
    # Was -1e-5 - confirmed via tensorboard (Episode_Reward/rot_movement flat
    # at -0.000001 across all 3000 logged training iterations) that this was
    # numerically inert throughout the actual training run, not just in
    # theory. Raised 1000x to -0.01. Note: this term reads the robot's
    # ACTUAL (already-clamped) angular velocity, so it can only shape
    # behavior once the raw action is back within the clip range - it can't
    # by itself pull back a raw action that's already saturating the clamp
    # (gradient through a saturated clip is zero). See action_l2 below for
    # the term that actually addresses that.
    rot_movement = RewTerm(func=mdp.rot_movement, weight=-0.01)
    action_rate_l1 = RewTerm(func=mdp.action_rate_l1, weight=-0.1)
    # NEW (2026-08-21, v4): targets the "runs fast all of a sudden, jerks,
    # almost flying, flips" complaint specifically - action_rate_l1 (L1,
    # linear) has been unchanged at -0.1 since before v1 and this symptom
    # has persisted regardless, because L1 treats a rare spike as merely
    # proportional to typical variation (measured on a real Gazebo v2 run:
    # p95/median of |dv|+|dom| is only ~12x). action_l2 (magnitude, not
    # rate) isn't the right lever either - confirmed via literature (CAPS,
    # ICRA 2021) that magnitude penalties suppress ALL large actions
    # uniformly, smooth or not, unlike rate/jerk penalties which target
    # abruptness specifically - and reducing it risks worsening this exact
    # symptom, not fixing it.
    # Stock isaaclab.envs.mdp.rewards.action_rate_l2 (L2, squares the
    # step-to-step delta) gives a much sharper tail/typical separation on
    # the SAME real data: p95/median of (dv^2+dom^2) is ~104x, max/median
    # ~668x - exactly the asymmetry needed to hit rare violent spikes hard
    # while leaving ordinary smooth movement barely touched (avoiding the
    # hesitancy overshoot v3's action_l2-adjacent changes caused).
    # Weight -0.05 calibrated to this project's own measured deltas (not
    # copied from any paper - real IsaacLab locomotion configs use ~-1e-4,
    # but that's joint-space deltas at a totally different raw scale, not
    # transferable): median contribution ~-0.003 (negligible), p95 ~-0.33,
    # at the observed real max (42.0) ~-2.1 - a single extreme spike costs
    # roughly as much as 40+ ordinary steps combined.
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.05)
    # NEW: penalizes the RAW pre-clip action magnitude directly
    # (env.action_manager.action, same source action_rate_l1 already reads),
    # not the post-clamp physical outcome - so it has real gradient even
    # when the raw output is already saturating the deployment clip, unlike
    # rot_movement above. Root-cause fix for the confirmed saturation: a
    # live IsaacLab play.py diagnostic on the actual training checkpoint
    # showed raw_omega exceeding the 2.523 rad/s clamp on 83% of steps
    # (mean 5.49, max 14.03), with zero training-time pressure pushing back
    # against it (this term was previously entirely absent from the reward
    # config - only action_rate_l1, a step-to-step CHANGE penalty that a
    # smooth/sustained high output barely triggers, existed). Uses IsaacLab's
    # standard built-in mdp.action_l2 (isaaclab.envs.mdp.rewards.action_l2,
    # sum(action_manager.action**2)) - already available via the existing
    # `from isaaclab.envs.mdp import *` wildcard import, no new function
    # needed. Weight -0.001 is a starting point (squared raw omega values up
    # to ~196 at the observed max make this scale very differently from the
    # L1 rate term) - intended to be validated/tuned via a short training
    # run, not treated as final.
    # Was -0.001. Raised 10x based on real reconciled data (2026-08-19), not
    # a round-number guess: tensorboard's own logged Episode_Reward/action_l2
    # (last-third avg of the reward_fix_full run, -0.01318) divided by the
    # old weight gives the REAL empirical mean(v^2+omega^2) ~= 13.18 - about
    # 6x larger than an earlier back-of-envelope estimate (~2.16) that used
    # the MEDIAN of a subset filtered to only NON-saturating samples (22.6%
    # of steps), which badly undersold the true population mean by excluding
    # the 77.4% majority that saturates (up to omega=8.72). At the real
    # magnitude (~13.18), even weight=-0.001 already produced a contribution
    # roughly on par with action_rate_l1's own (-0.013 vs -0.065) - not as
    # negligible as first thought, just not dominant enough to outweigh the
    # incentive to finish episodes fast (reach_goal_xy_tight's gated payoff,
    # episode_termination's -50). Solving for a genuinely assertive
    # contribution (~10x the old one, ~-0.13): new_weight * 13.18 ~= -0.13
    # -> new_weight ~= -0.01. (raw magnitude will likely drop once the
    # policy responds to the stronger penalty - that's the intended effect,
    # not a flaw in this derivation.)
    # REVERTED to v1's original -0.001 (2026-08-23, v5 test): building v5 as
    # v1's exact baseline (3000 iter, max_linear_velocity=3.0, this weight)
    # plus ONLY action_rate_l2 added - the -0.01 strengthening was v1->v2's
    # OTHER change, never isolated, and live testing today showed v2
    # performed far worse than v1 despite it - not touching it again here to
    # keep this a clean single-variable test.
    # v6 (2026-08-24): REPLACED with action_curvature - see mdp/rewards.py for
    # the full derivation (real wheeled-robot precedent + our own data
    # calibration). action_l2 disabled, not deleted, in case a later test
    # wants both together.
    # action_l2 = RewTerm(func=mdp.action_l2, weight=-0.001)
    action_curvature = RewTerm(func=mdp.action_curvature, weight=-0.075)
    episode_termination = RewTerm(func=mdp.is_terminated, weight=-50.0)

    # REVERTED to v2 settings (2026-08-21): the reward_fix_v3 retrain that
    # added these two terms showed a real, confirmed regression vs v1/v2 -
    # 5-7x more base_contact/large_pitch_angle terminations from early in
    # training onward (not a training-length artifact - checked at equal
    # iteration count too), lower success_rate and mean_reward. Root cause
    # not yet isolated: v3 changed time_penalty AND progress_to_goal
    # together, so which one (or the combination) drove the recklessness
    # is still unknown - see chat log 2026-08-21 for the full comparison.
    # Disabled rather than deleted so either can be re-enabled individually
    # for an isolated follow-up test. Supporting code (previous_distance_to_goal
    # tracking in goal_commands.py, progress_to_goal() in rewards.py) is left
    # in place, harmless when unused.
    # time_penalty = RewTerm(func=mdp.is_alive, weight=-0.01)
    # progress_to_goal = RewTerm(func=mdp.progress_to_goal, weight=0.2, params={"command_name": "robot_goal"})

    # Goal rewards
    reach_goal_xy_soft = RewTerm(
        func=mdp.reach_goal_xyz,
        weight=0.25,
        params={"command_name": "robot_goal", "sigmoid": 2.5, "T_r": 1.0, "probability": 0.01, "flat": False, "ratio": False},
    )
    reach_goal_xy_tight = RewTerm(
        func=mdp.reach_goal_xyz,
        weight=1.5,
        params={"command_name": "robot_goal", "sigmoid": 0.25, "T_r": 0.1, "probability": 0.01, "flat": True, "ratio": False},
    )

    # Backward movement penalty. Was weight=-0.0 (a hard no-op every step,
    # confirmed via tensorboard - Episode_Reward/backward_movement_penalty
    # was flat at exactly 0.000000 across all 3000 logged training
    # iterations) despite the CurriculumCfg below appearing to manage it -
    # that curriculum was silently broken (see the nav_curriculums import
    # comment above). curriculums.py's own docstring states the actual
    # intended design: penalty ON early ("helps with early training by
    # preventing backward movement"), then relaxed later ("removes the
    # constraint later to allow more natural movement patterns") - i.e.
    # exactly the compromise needed given Scout Mini's skid-steer turning may
    # genuinely require some reversing (scrub resistance, no free-castering
    # wheels). Restored to a real starting weight, -0.1, matching
    # lateral_movement's already-functioning scale (same [0,1] output
    # range) - now actually enforced for the first `num_steps` of training
    # (see CurriculumCfg fix below), not permanently off.
    backward_movement_penalty = RewTerm(func=mdp.backward_movement_penalty, weight=-0.1)


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=mdp.time_out_navigation, time_out=True, params={"distance_threshold": 0.5})
    base_contact = DoneTerm(
        func=mdp.illegal_contact_navigation,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=["base", ".*HIP", ".*THIGH"]), "threshold": 1.0},
    )
    large_pitch_angle = DoneTerm(func=mdp.large_angle_termination_navigation, params={"threshold": 40})
    early_termination = DoneTerm(func=mdp.at_goal_navigation, time_out=True, params={"distance_threshold": 0.5})
    # Terrain fall termination (robot fell off terrain or into deep pit)
    terrain_fall = DoneTerm(
        func=mdp.terrain_fall,
        time_out=True,
        params={"fall_height_threshold": -2.0},
    )


@configclass
class CurriculumCfg:
    """Curriculum terms for the MDP."""

    # Fixed to call curriculums.py's implementation directly (via the
    # nav_curriculums import above), not the broken mdp.* version - see the
    # import comment and the backward_movement_penalty RewTerm comment above
    # for the full story. Params updated to match curriculums.py's actual
    # signature (term_name, num_steps) - the old params dict
    # (disable_after_steps, action_term) matched the WRONG function's
    # signature, which is how this was silently broken in the first place.
    disable_backward_penalty = CurrTerm(
        func=nav_curriculums.disable_backward_penalty_after_steps,
        params={"term_name": "backward_movement_penalty", "num_steps": 500},
    )

##
# Environment configuration
##


@configclass
class NavigationEnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for the navigation environment with velocity-tracking."""

    # Scene settings
    scene: MySceneCfg = MySceneCfg(num_envs=2048, env_spacing=2.5, replicate_physics=False)
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    # MDP settings
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()
    # Observation delay configuration
    delay_cfg: ObservationDelayManagerCfg = ObservationDelayManagerCfg()

    def __post_init__(self):
        """Post initialization."""
        # Simulation settings: low_level_policy runs at 50Hz
        self.sim.dt = 0.005
        self.is_finite_horizon = True
        self.low_level_decimation = 4
        self.decimation = int((1 / self.sim.dt) / PLANNING_FREQ)
        self.episode_length_s = 60.0
        self.sim.render_interval = self.low_level_decimation
        self.sim.disable_contact_processing = True
        self.sim.physics_material = self.scene.terrain.physics_material

        # Update sensor periods
        if self.scene.height_scanner_critic is not None:
            self.scene.height_scanner_critic.update_period = self.decimation * self.sim.dt
        if self.scene.raycast_camera is not None:
            self.scene.raycast_camera.update_period = self.decimation * self.sim.dt
        if self.scene.contact_forces is not None:
            self.scene.contact_forces.update_period = self.sim.dt
            self.scene.contact_forces.history_length = self.decimation

        # Terrain curriculum settings
        self.scene.terrain.max_init_terrain_level = 10
        self.scene.terrain.terrain_generator.difficulty_range = [0.5, 1.0]
        self.scene.terrain.terrain_generator.curriculum = False
