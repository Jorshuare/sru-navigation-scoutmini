# Copyright (c) 2026, Joshua.
# SPDX-License-Identifier: MIT
#
# PPO runner configurations. Mirrors
# `sru-navigation-sim`'s B2WNavPPORunnerCfg structure/network sizing (same SRU
# architecture, same depth/height feature dims - those are tied to the shared VAE/
# heightscan encoders' fixed output shapes, not robot-specific, so unchanged).


from isaaclab.utils import configclass

from navigation_template.agent_config.rl_cfg import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
)


@configclass
class ScoutMiniNavPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """PPO runner configuration for Scout Mini navigation."""

    num_steps_per_env = 16
    max_iterations = 15000
    save_interval = 500
    logger = "tensorboard"
    seed = 60
    wandb_project = "isaaclab_nav_scout_mini"
    experiment_name = "scout_mini_navigation_ppo"
    empirical_normalization = False
    reward_shifting_value = 0.05
    policy = RslRlPpoActorCriticCfg(
        class_name="ActorCriticSRU",
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        rnn_hidden_size=512,
        rnn_type="lstm_sru",
        rnn_num_layers=1,
        dropout=0.2,
        num_cameras=1,
        image_input_dims=(64, 5, 8),  # depth image: 64 channels * 5 * 8 = 2560 - fixed by the VAE encoder, robot-agnostic
        height_input_dims=(64, 7, 7),  # encoded height_scan_critic: 64*7*7 = 3136 - fixed by the heightscan encoder
    )
    algorithm = RslRlPpoAlgorithmCfg(
        class_name="PPO",
        value_loss_coef=0.02,
        use_clipped_value_loss=True,
        clip_param=0.2,
        value_clip_param=0.2,
        # B2W's original value.
        entropy_coef=0.00375,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.995,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class ScoutMiniNavPPORunnerPlainLSTMCfg(ScoutMiniNavPPORunnerCfg):
    """SRU ablation (2026-10-15, paper reviewer critique): identical to
    ScoutMiniNavPPORunnerCfg (same R1 reward, same encoder, same hyperparameters)
    except rnn_type="lstm" - a plain nn.LSTM memory cell in place of LSTM_SRU's
    spatial-transform gating, via the rnn_type branch added to MemorySRU/
    ActorCriticSRU. Everything else (CNN+attention encoder, MLP sizes, PPO
    hyperparameters) is bit-for-bit the same, so any success-rate gap is
    attributable to the memory cell alone."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "scout_mini_navigation_ppo_plain_lstm_ablation"
        self.policy.rnn_type = "lstm"
        # wandb's installed protobuf stubs conflict with ~/.local's protobuf runtime
        # (TypeError: Descriptors cannot be created directly) - sidestep it, same as
        # ScoutMiniNavPPORunnerDevCfg's smoke-test config.
        self.logger = "tensorboard"


@configclass
class ScoutMiniNavPPORunnerMemoryFreeCfg(ScoutMiniNavPPORunnerCfg):
    """Memory-free baseline A3 (2026-10-29, paper revision): identical to
    ScoutMiniNavPPORunnerCfg except rnn_type="mlp" - the recurrent cell is replaced
    by a feed-forward layer of the same width (FeedForwardCell), so the policy sees
    only the current step. Encoder, heads, reward and PPO settings unchanged."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "scout_mini_navigation_ppo_memory_free_ablation"
        self.policy.rnn_type = "mlp"
        self.logger = "tensorboard"


@configclass
class ScoutMiniNavPPORunnerTransformerCfg(ScoutMiniNavPPORunnerCfg):
    """Transformer baseline A6 (2026-10-29, paper revision): identical to
    ScoutMiniNavPPORunnerCfg except rnn_type="transformer" - the recurrent cell is
    replaced by a 32-step sliding-window transformer (WindowTransformerCell, 2 pre-LN
    layers, 4 heads, d_model 128). Encoder, heads, reward and PPO settings unchanged."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "scout_mini_navigation_ppo_transformer_ablation"
        self.policy.rnn_type = "transformer"
        self.logger = "tensorboard"


@configclass
class ScoutMiniNavPPORunnerDevCfg(ScoutMiniNavPPORunnerCfg):
    """Development/smoke-test configuration: tiny iteration count, local logging."""

    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 3  # Stage 2 checkpoint is "runs end-to-end", not "learns"
        self.save_interval = 1
        self.experiment_name = "scout_mini_navigation_ppo_dev"
        self.logger = "tensorboard"
