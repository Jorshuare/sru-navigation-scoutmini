# Copyright (c) 2026, Joshua Ogunlade.
# SPDX-License-Identifier: MIT
#
# Task registration. Follows the `Isaac-Nav-PPO-<Robot>[-Dev|-Play]-v0` naming pattern of
# sru-navigation-sim (e.g. Isaac-Nav-PPO-B2W-v0). Only the Scout Mini is registered.
#
# Tasks used in the paper:
#   V5SteerFix                     SRU-3.0: maze / non-maze / pit terrain, 3.0 m/s cap        (from scratch)
#   V5SteerFixLin12                SRU-1.2: as SRU-3.0 with the forward speed capped at 1.2 m/s (warm start)
#   V5SteerFixLin12IndoorPersistBack     indoor stage 1: indoor terrain mix, reverse cap 0.3 m/s (warm start)
#   V5SteerFixLin12IndoorEasyPersistBack indoor stage 2: easy rooms, route-constrained goals     (warm start)
#   V5SteerFixLin12IndoorDetourPersistBack indoor stage 3 = SRU-Indoor: detour rooms             (warm start)
#   V5SteerFixPlainLSTM / MemoryFree / Transformer   memory baselines on the SRU-3.0 task
#   V5SteerFixTGS                  SRU-3.0 task with the PhysX TGS solver (platform ablation)

import gymnasium as gym

from navigation_template.env_config.navigation_env import NavigationEnv
from navigation_template.env_config import scout_mini_env_cfg
from navigation_template.agent_config import agents

##
# Register Gym environments.
##

gym.register(
    id="Isaac-Nav-PPO-ScoutMini-v0",
    entry_point=NavigationEnv,
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": scout_mini_env_cfg.ScoutMiniNavigationEnvCfg,
        "rsl_rl_cfg_entry_point": agents.rsl_rl_cfg.ScoutMiniNavPPORunnerCfg,
    },
)

gym.register(
    id="Isaac-Nav-PPO-ScoutMini-Dev-v0",
    entry_point=NavigationEnv,
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": scout_mini_env_cfg.ScoutMiniNavigationEnvCfg_DEV,
        "rsl_rl_cfg_entry_point": agents.rsl_rl_cfg.ScoutMiniNavPPORunnerDevCfg,
    },
)

gym.register(
    id="Isaac-Nav-PPO-ScoutMini-Play-v0",
    entry_point=NavigationEnv,
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": scout_mini_env_cfg.ScoutMiniNavigationEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": agents.rsl_rl_cfg.ScoutMiniNavPPORunnerCfg,
    },
)

gym.register(
    id="Isaac-Nav-PPO-ScoutMini-V5SteerFix-v0",
    entry_point=NavigationEnv,
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": scout_mini_env_cfg.ScoutMiniNavigationV5SteerFixEnvCfg,
        "rsl_rl_cfg_entry_point": agents.rsl_rl_cfg.ScoutMiniNavPPORunnerCfg,
    },
)

gym.register(
    id="Isaac-Nav-PPO-ScoutMini-V5SteerFixPlainLSTM-v0",
    entry_point=NavigationEnv,
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": scout_mini_env_cfg.ScoutMiniNavigationV5SteerFixEnvCfg,
        "rsl_rl_cfg_entry_point": agents.rsl_rl_cfg.ScoutMiniNavPPORunnerPlainLSTMCfg,
    },
)

gym.register(
    id="Isaac-Nav-PPO-ScoutMini-V5SteerFixMemoryFree-v0",
    entry_point=NavigationEnv,
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": scout_mini_env_cfg.ScoutMiniNavigationV5SteerFixEnvCfg,
        "rsl_rl_cfg_entry_point": agents.rsl_rl_cfg.ScoutMiniNavPPORunnerMemoryFreeCfg,
    },
)

gym.register(
    id="Isaac-Nav-PPO-ScoutMini-V5SteerFixTransformer-v0",
    entry_point=NavigationEnv,
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": scout_mini_env_cfg.ScoutMiniNavigationV5SteerFixEnvCfg,
        "rsl_rl_cfg_entry_point": agents.rsl_rl_cfg.ScoutMiniNavPPORunnerTransformerCfg,
    },
)

gym.register(
    id="Isaac-Nav-PPO-ScoutMini-V5SteerFixTGS-v0",
    entry_point=NavigationEnv,
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": scout_mini_env_cfg.ScoutMiniNavigationV5SteerFixTGSEnvCfg,
        "rsl_rl_cfg_entry_point": agents.rsl_rl_cfg.ScoutMiniNavPPORunnerCfg,
    },
)

gym.register(
    id="Isaac-Nav-PPO-ScoutMini-V5SteerFixLin12-v0",
    entry_point=NavigationEnv,
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": scout_mini_env_cfg.ScoutMiniNavigationV5SteerFixLin12EnvCfg,
        "rsl_rl_cfg_entry_point": agents.rsl_rl_cfg.ScoutMiniNavPPORunnerCfg,
    },
)

gym.register(
    id="Isaac-Nav-PPO-ScoutMini-V5SteerFixLin12Indoor-v0",
    entry_point=NavigationEnv,
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": scout_mini_env_cfg.ScoutMiniNavigationV5SteerFixLin12IndoorEnvCfg,
        "rsl_rl_cfg_entry_point": agents.rsl_rl_cfg.ScoutMiniNavPPORunnerCfg,
    },
)

gym.register(
    id="Isaac-Nav-PPO-ScoutMini-V5SteerFixLin12IndoorPersistBack-v0",
    entry_point=NavigationEnv,
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": scout_mini_env_cfg.ScoutMiniNavigationV5SteerFixLin12IndoorPersistBackEnvCfg,
        "rsl_rl_cfg_entry_point": agents.rsl_rl_cfg.ScoutMiniNavPPORunnerCfg,
    },
)

gym.register(
    id="Isaac-Nav-PPO-ScoutMini-V5SteerFixLin12IndoorEasyPersistBack-v0",
    entry_point=NavigationEnv,
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": scout_mini_env_cfg.ScoutMiniNavigationV5SteerFixLin12IndoorEasyPersistBackEnvCfg,
        "rsl_rl_cfg_entry_point": agents.rsl_rl_cfg.ScoutMiniNavPPORunnerCfg,
    },
)

gym.register(
    id="Isaac-Nav-PPO-ScoutMini-V5SteerFixLin12IndoorDetourPersistBack-v0",
    entry_point=NavigationEnv,
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": scout_mini_env_cfg.ScoutMiniNavigationV5SteerFixLin12IndoorDetourPersistBackEnvCfg,
        "rsl_rl_cfg_entry_point": agents.rsl_rl_cfg.ScoutMiniNavPPORunnerCfg,
    },
)
