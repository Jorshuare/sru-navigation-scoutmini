#  Copyright 2021 ETH Zurich, NVIDIA CORPORATION
#  Created by Fan Yang, Per Frivik, Robotic Systems Lab, ETH Zurich 2025
#  SPDX-License-Identifier: BSD-3-Clause

"""Actor-Critic module with SRU (Structured Recurrent Unit) memory and attention.

Architecture follows the paper: Self-attention → Cross-attention → SRU → MLP with TC-Dropout.
Attention is applied in batched mode (outside RNN loop) for efficiency.
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
import torch.utils.checkpoint
from torch.distributions import Normal

from rsl_rl.networks.sru_memory import LSTM_SRU, CrossAttentionFuseModule
from rsl_rl.utils import unpad_trajectories


class ActorCriticSRU(nn.Module):
    """Actor-Critic network with SRU memory and cross-attention for image processing.

    This module is designed for visual navigation tasks where the actor receives
    image observations and the critic receives both image and height map observations.

    Args:
        num_actor_obs: Total dimension of actor observations.
        num_critic_obs: Total dimension of critic observations.
        num_actions: Number of action dimensions.
        actor_hidden_dims: List of hidden layer dimensions for actor MLP.
        critic_hidden_dims: List of hidden layer dimensions for critic MLP.
        activation: Activation function name.
        init_noise_std: Initial standard deviation for action noise.
        image_input_dims: Tuple of (C, H, W) for image input.
        height_input_dims: Tuple of (C, H, W) for height map input.
        rnn_type: Type of RNN (currently only 'lstm' supported).
        dropout: Dropout probability.
        rnn_hidden_size: Hidden size of the RNN.
        rnn_num_layers: Number of RNN layers.
        time_embed_dim: Dimension of time embedding for critic.
        num_cameras: Number of cameras (1 or 2).
    """

    is_recurrent = True

    def __init__(
        self,
        num_actor_obs: int,
        num_critic_obs: int,
        num_actions: int,
        actor_hidden_dims: Optional[list[int]] = None,
        critic_hidden_dims: Optional[list[int]] = None,
        activation: str = "elu",
        init_noise_std: float = 1.0,
        image_input_dims: tuple[int, int, int] = (64, 5, 8),
        height_input_dims: tuple[int, int, int] = (64, 7, 7),
        rnn_type: str = "lstm_sru",
        dropout: float = 0.2,
        rnn_hidden_size: int = 256,
        rnn_num_layers: int = 1,
        time_embed_dim: int = 8,
        num_cameras: int = 1,
        **kwargs,
    ):
        if kwargs:
            print(f"[ActorCriticSRU] Warning: got unexpected arguments, which will be ignored: {list(kwargs.keys())}")
        # rnn_type selects the memory cell: "lstm_sru" (SRU, default), or the baselines used in the paper:
        # "lstm" (plain LSTM), "mlp" (memory-free), "transformer" (32-step sliding-window transformer).
        if rnn_type not in ("lstm_sru", "lstm", "mlp", "transformer"):
            print(f"[ActorCriticSRU] Warning: rnn_type='{rnn_type}' is not supported, falling back to 'lstm_sru'.")
            rnn_type = "lstm_sru"
        super().__init__()

        # Handle mutable default arguments
        if actor_hidden_dims is None:
            actor_hidden_dims = [256, 256, 256]
        if critic_hidden_dims is None:
            critic_hidden_dims = [256, 256, 256]

        self.image_input_dims = image_input_dims
        self.height_input_dims = height_input_dims
        self.num_cameras = num_cameras

        # Compute the total number of features from image and height inputs.
        self.num_image_features = image_input_dims[0] * image_input_dims[1] * image_input_dims[2]
        self.num_height_features = height_input_dims[0] * height_input_dims[1] * height_input_dims[2]

        self.num_actor_obs = num_actor_obs
        self.num_critic_obs = num_critic_obs

        # For actor: proprioceptive data + image data
        # For critic: proprioceptive data + height data + image data + time data
        self.actor_proprioceptive_input_dim = num_actor_obs - self.num_image_features * self.num_cameras
        self.critic_proprioceptive_input_dim = (
            num_critic_obs - self.num_height_features - self.num_image_features * self.num_cameras - 1
        )

        assert self.actor_proprioceptive_input_dim == self.critic_proprioceptive_input_dim, (
            "Actor and Critic proprioceptive input dims must match"
        )

        # MLP input dimensions (after attention: image_features + proprioceptive)
        self.mlp_input_dim_actor = self.actor_proprioceptive_input_dim + image_input_dims[0]
        self.mlp_input_dim_critic = (
            self.critic_proprioceptive_input_dim + height_input_dims[0] + image_input_dims[0]
        )

        # Attention modules (applied in batch, outside RNN loop)
        # spatial_dims = (D, H, W) where D=num_cameras for image, D=1 for height
        self.attn_image_net = CrossAttentionFuseModule(
            image_dim=image_input_dims[0],
            info_dim=self.actor_proprioceptive_input_dim,
            num_heads=4,
            spatial_dims=(num_cameras, image_input_dims[1], image_input_dims[2]),
        )
        self.attn_height_net = CrossAttentionFuseModule(
            image_dim=height_input_dims[0],
            info_dim=self.critic_proprioceptive_input_dim,
            num_heads=4,
            spatial_dims=(1, height_input_dims[1], height_input_dims[2]),
        )
        self.attn_critic_image_net = CrossAttentionFuseModule(
            image_dim=image_input_dims[0],
            info_dim=self.critic_proprioceptive_input_dim,
            num_heads=4,
            spatial_dims=(num_cameras, image_input_dims[1], image_input_dims[2]),
        )

        # RNN memory modules (plain LSTM_SRU without attention)
        self.memory_a = MemorySRU(
            input_size=self.mlp_input_dim_actor,
            num_layers=rnn_num_layers,
            hidden_size=rnn_hidden_size,
            rnn_type=rnn_type,
        )
        self.memory_c = MemorySRU(
            input_size=self.mlp_input_dim_critic,
            num_layers=rnn_num_layers,
            hidden_size=rnn_hidden_size,
            rnn_type=rnn_type,
        )

        # Time embedding layer for critic
        self.time_layer = nn.Linear(1, time_embed_dim)

        # Policy network (Actor)
        self.linear_dropout_actor = LinearConstDropout(
            rnn_hidden_size, actor_hidden_dims[0], dropout_p=dropout, activation_name=activation
        )
        actor_layers = []
        for layer_index in range(len(actor_hidden_dims)):
            if layer_index == len(actor_hidden_dims) - 1:
                actor_layers.append(nn.Linear(actor_hidden_dims[layer_index], num_actions))
            else:
                actor_layers.append(nn.Linear(actor_hidden_dims[layer_index], actor_hidden_dims[layer_index + 1]))
                actor_layers.append(get_activation(activation))
        self.actor = nn.Sequential(*actor_layers)

        # Value network (Critic)
        self.linear_dropout_critic = LinearConstDropout(
            rnn_hidden_size + time_embed_dim, critic_hidden_dims[0], dropout_p=dropout, activation_name=activation
        )
        critic_layers = []
        for layer_index in range(len(critic_hidden_dims)):
            if layer_index == len(critic_hidden_dims) - 1:
                critic_layers.append(nn.Linear(critic_hidden_dims[layer_index], 1))
            else:
                critic_layers.append(nn.Linear(critic_hidden_dims[layer_index], critic_hidden_dims[layer_index + 1]))
                critic_layers.append(get_activation(activation))
        self.critic = nn.Sequential(*critic_layers)

        print(f"[ActorCriticSRU] Actor MLP: {self.actor}")
        print(f"[ActorCriticSRU] Critic MLP: {self.critic}")
        print(f"[ActorCriticSRU] Actor RNN: {self.memory_a}")
        print(f"[ActorCriticSRU] Critic RNN: {self.memory_c}")
        print(f"[ActorCriticSRU] Num cameras: {self.num_cameras}")
        # Action noise: using log_std parameter
        self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
        self.distribution = None
        Normal.set_default_validate_args(False)

    def get_actor_parameters(self):
        return (
            list(self.attn_image_net.parameters())
            + list(self.linear_dropout_actor.parameters())
            + list(self.actor.parameters())
            + list(self.memory_a.parameters())
            + [self.log_std]
        )

    def get_critic_parameters(self):
        return (
            list(self.attn_height_net.parameters())
            + list(self.attn_critic_image_net.parameters())
            + list(self.linear_dropout_critic.parameters())
            + list(self.time_layer.parameters())
            + list(self.critic.parameters())
            + list(self.memory_c.parameters())
        )

    @staticmethod
    def init_weights(sequential, scales):
        """Initialize all Linear layers in a sequential module using orthogonal initialization."""
        linear_modules = [module for module in sequential if isinstance(module, nn.Linear)]
        for idx, module in enumerate(linear_modules):
            torch.nn.init.orthogonal_(module.weight, gain=scales[idx])

    def reset(self, dones=None):
        """Reset the hidden states of both RNN memories."""
        self.memory_a.reset(dones)
        self.memory_c.reset(dones)

    def forward(self):
        raise NotImplementedError("Forward method not implemented.")

    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev

    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def _extract_image_observations(self, observations: torch.Tensor) -> list[torch.Tensor]:
        """Extract and reshape image observations based on number of cameras.

        Args:
            observations: Input observations tensor.

        Returns:
            List of reshaped image tensors.
        """
        if self.num_cameras == 2:
            image_obs_front = observations[..., -self.num_image_features * 2 : -self.num_image_features]
            image_obs_back = observations[..., -self.num_image_features :]
            return [
                image_obs_front.reshape(-1, *self.image_input_dims),
                image_obs_back.reshape(-1, *self.image_input_dims),
            ]
        elif self.num_cameras == 1:
            image_obs_single = observations[..., -self.num_image_features :]
            return [image_obs_single.reshape(-1, *self.image_input_dims)]
        else:
            raise ValueError(f"Unsupported num_cameras: {self.num_cameras}")

    def process_actor_input(self, observations: torch.Tensor, masks, hidden_states) -> torch.Tensor:
        """Process actor observations through attention and RNN.

        Architecture: Self-attention → Cross-attention → SRU → MLP
        Attention is applied in batched mode (all timesteps at once) for efficiency.

        Args:
            observations: Actor observations tensor.
            masks: Mask tensor for batch mode (None for inference).
            hidden_states: Hidden states from previous step.

        Returns:
            Combined features after RNN processing.
        """
        batch_mode = masks is not None

        # Split observations into proprioceptive and image parts
        other_obs = observations[..., : -self.num_image_features * self.num_cameras]
        image_list = self._extract_image_observations(observations)
        other_obs = other_obs.reshape(-1, self.actor_proprioceptive_input_dim)

        # Stack images if multiple cameras, otherwise use single image
        if self.num_cameras == 2:
            image_input = image_list  # List of tensors for multi-camera
        else:
            image_input = image_list[0]  # Single tensor

        # Batched attention (process all timesteps at once)
        image_features = self.attn_image_net(image_input, other_obs)

        # Reshape for batch mode
        if batch_mode:
            seq_len, batch_size, _ = observations.size()
            image_features = image_features.view(seq_len, batch_size, -1)
            other_obs = other_obs.view(seq_len, batch_size, -1)

        # Concatenate image features with proprioceptive observations
        combined_features = torch.cat([image_features, other_obs], dim=-1)

        # RNN processing
        combined_features = self.memory_a(combined_features, masks, hidden_states)

        return combined_features.squeeze(0)

    def process_critic_input(self, observations: torch.Tensor, masks, hidden_states) -> torch.Tensor:
        """Process critic observations through attention and RNN.

        Architecture: Self-attention → Cross-attention → SRU → MLP
        Attention is applied in batched mode (all timesteps at once) for efficiency.

        Args:
            observations: Critic observations tensor.
            masks: Mask tensor for batch mode (None for inference).
            hidden_states: Hidden states from previous step.

        Returns:
            Combined features after RNN processing with time embedding.
        """
        batch_mode = masks is not None

        # Calculate offsets for observation slicing
        time_offset = self.num_height_features + self.num_image_features * self.num_cameras + 1
        height_start = self.num_image_features * self.num_cameras

        # Split observations into proprioceptive, time, height, and image parts
        other_obs = observations[..., :-time_offset]
        time_obs = observations[..., -time_offset].unsqueeze(-1)
        height_obs = observations[..., -(height_start + self.num_height_features) : -height_start]
        image_list = self._extract_image_observations(observations)

        # Reshape tensors
        other_obs = other_obs.reshape(-1, self.critic_proprioceptive_input_dim)
        height_obs = height_obs.reshape(-1, *self.height_input_dims)

        # Stack images if multiple cameras, otherwise use single image
        if self.num_cameras == 2:
            image_input = image_list  # List of tensors for multi-camera
        else:
            image_input = image_list[0]  # Single tensor

        # Batched attention (process all timesteps at once)
        height_features = self.attn_height_net(height_obs, other_obs)
        image_features = self.attn_critic_image_net(image_input, other_obs)

        # Reshape for batch mode
        if batch_mode:
            seq_len, batch_size, _ = observations.size()
            height_features = height_features.view(seq_len, batch_size, -1)
            image_features = image_features.view(seq_len, batch_size, -1)
            other_obs = other_obs.view(seq_len, batch_size, -1)

        # Time embedding for the critic
        time_embed = self.time_layer(time_obs)

        # Concatenate height, image, and proprioceptive features
        combined_features = torch.cat([height_features, image_features, other_obs], dim=-1)

        # RNN processing
        combined_features = self.memory_c(combined_features, masks, hidden_states)

        if batch_mode:
            time_embed = unpad_trajectories(time_embed, masks)

        # Concatenate time embedding with combined features
        return torch.cat([combined_features.squeeze(0), time_embed], dim=-1)

    def update_distribution(self, combined_features):
        """Update the action distribution based on actor output."""
        mean = self.actor(combined_features)
        std = self.log_std.exp().expand_as(mean)
        self.distribution = Normal(mean, std)

    def act(self, observations, masks=None, hidden_states=None, dropout_masks=None):
        """Sample actions from the policy."""
        combined_features = self.process_actor_input(observations, masks, hidden_states)
        combined_features = self.linear_dropout_actor(combined_features, dropout_masks)
        self.update_distribution(combined_features)
        return self.distribution.sample()

    def get_actions_log_prob(self, actions):
        """Get log probability of actions under current distribution."""
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observations, masks=None, hidden_states=None, dropout_masks=None):
        """Get deterministic actions for inference."""
        combined_features = self.process_actor_input(observations, masks, hidden_states)
        combined_features = self.linear_dropout_actor(combined_features, dropout_masks)
        actions_mean = self.actor(combined_features)
        return actions_mean

    def evaluate(self, critic_observations, masks=None, hidden_states=None, dropout_masks=None):
        """Evaluate state values."""
        combined_features = self.process_critic_input(critic_observations, masks, hidden_states)
        combined_features = self.linear_dropout_critic(combined_features, dropout_masks)
        value = self.critic(combined_features)
        return value

    def get_hidden_states(self):
        """Get current hidden states from actor and critic memories."""
        return self.memory_a.hidden_states, self.memory_c.hidden_states

    def get_dropout_masks(self):
        """Get current dropout masks."""
        return self.linear_dropout_actor.get_dropout_mask(), self.linear_dropout_critic.get_dropout_mask()

    def reset_dropout_masks(self):
        """Reset dropout masks for new episode."""
        self.linear_dropout_actor.reset_dropout_mask()
        self.linear_dropout_critic.reset_dropout_mask()

    def export_jit(self, path: str, filename: str = "policy.pt", normalizer=None):
        """Export policy as a JIT-scripted module for inference.

        The exported module includes the complete actor pipeline:
        CrossAttention → MemorySRU → LinearDropout → Actor MLP

        Uses specialized exporters for single vs dual camera configurations
        to avoid runtime branching and .item() calls for optimal performance.

        Args:
            path: Directory path to save the exported model.
            filename: Name of the exported file. Defaults to "policy.pt".
            normalizer: Optional normalizer module for observations.
        """
        import os

        # Select optimized exporter based on camera count
        if self.num_cameras == 2:
            exporter = _ActorCriticSRUExporterDualCam(
                attn_image_net=self.attn_image_net,
                memory_a=self.memory_a,
                linear_dropout_actor=self.linear_dropout_actor,
                actor=self.actor,
                image_input_dims=self.image_input_dims,
                num_image_features=self.num_image_features,
                actor_proprioceptive_input_dim=self.actor_proprioceptive_input_dim,
                normalizer=normalizer,
            )
        else:
            exporter = _ActorCriticSRUExporterSingleCam(
                attn_image_net=self.attn_image_net,
                memory_a=self.memory_a,
                linear_dropout_actor=self.linear_dropout_actor,
                actor=self.actor,
                image_input_dims=self.image_input_dims,
                num_image_features=self.num_image_features,
                actor_proprioceptive_input_dim=self.actor_proprioceptive_input_dim,
                normalizer=normalizer,
            )

        exporter.eval()
        exporter.to("cpu")

        os.makedirs(path, exist_ok=True)
        filepath = os.path.join(path, filename)
        scripted = torch.jit.script(exporter)
        scripted.save(filepath)
        print(f"[ActorCriticSRU] Exported JIT policy ({self.num_cameras} camera) to: {filepath}")

    def export_onnx(self, path: str, filename: str = "policy.onnx", normalizer=None):
        """Export policy as an ONNX model for inference.

        The exported module includes the complete actor pipeline:
        CrossAttention → MemorySRU → LinearDropout → Actor MLP

        For recurrent networks, hidden states are exposed as explicit inputs and outputs
        since ONNX doesn't support stateful ops.

        Uses specialized exporters for single vs dual camera configurations.

        The ONNX model has the following interface:
            Inputs:
                - obs: Observation tensor of shape (1, num_actor_obs)
                - h_in: Hidden state tensor of shape (num_layers, 1, hidden_size)
                - c_in: Cell state tensor of shape (num_layers, 1, hidden_size)
            Outputs:
                - actions: Action tensor of shape (1, num_actions)
                - h_out: Updated hidden state
                - c_out: Updated cell state

        Args:
            path: Directory path to save the exported model.
            filename: Name of the exported file. Defaults to "policy.onnx".
            normalizer: Optional normalizer module for observations.
        """
        import os

        rnn = self.memory_a.rnn

        # Select optimized exporter based on camera count
        if self.num_cameras == 2:
            exporter = _ActorCriticSRUONNXExporterDualCam(
                attn_image_net=self.attn_image_net,
                memory_a=self.memory_a,
                linear_dropout_actor=self.linear_dropout_actor,
                actor=self.actor,
                image_input_dims=self.image_input_dims,
                num_image_features=self.num_image_features,
                actor_proprioceptive_input_dim=self.actor_proprioceptive_input_dim,
                normalizer=normalizer,
            )
        else:
            exporter = _ActorCriticSRUONNXExporterSingleCam(
                attn_image_net=self.attn_image_net,
                memory_a=self.memory_a,
                linear_dropout_actor=self.linear_dropout_actor,
                actor=self.actor,
                image_input_dims=self.image_input_dims,
                num_image_features=self.num_image_features,
                actor_proprioceptive_input_dim=self.actor_proprioceptive_input_dim,
                normalizer=normalizer,
            )

        exporter.eval()
        exporter.to("cpu")

        os.makedirs(path, exist_ok=True)
        filepath = os.path.join(path, filename)

        # Create dummy inputs
        dummy_obs = torch.zeros(1, self.num_actor_obs)
        dummy_hidden = torch.zeros(rnn.num_layers, 1, rnn.hidden_size)
        dummy_cell = torch.zeros(rnn.num_layers, 1, rnn.hidden_size)
        dummy_inputs = (dummy_obs, dummy_hidden, dummy_cell)

        input_names = ["obs", "h_in", "c_in"]
        output_names = ["actions", "h_out", "c_out"]
        dynamic_axes = {
            "obs": {0: "batch_size"},
            "h_in": {1: "batch_size"},
            "c_in": {1: "batch_size"},
            "actions": {0: "batch_size"},
            "h_out": {1: "batch_size"},
            "c_out": {1: "batch_size"},
        }

        # Export to ONNX
        torch.onnx.export(
            exporter,
            dummy_inputs,
            filepath,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=17,
            do_constant_folding=True,
        )
        print(f"[ActorCriticSRU] Exported ONNX policy ({self.num_cameras} camera) to: {filepath}")
        print(f"  - Input 'obs': shape (1, {self.num_actor_obs})")
        print(f"  - Input 'h_in': shape ({rnn.num_layers}, 1, {rnn.hidden_size})")
        print(f"  - Input 'c_in': shape ({rnn.num_layers}, 1, {rnn.hidden_size})")
        print(f"  - Output 'actions', 'h_out', 'c_out'")
        print(f"  - Note: Initialize h_in/c_in to zeros at episode start")


class _ActorCriticSRUExporterSingleCam(nn.Module):
    """JIT-exportable wrapper for ActorCriticSRU with single camera (optimized)."""

    __constants__ = ['num_image_features', 'actor_proprioceptive_input_dim', 'image_c', 'image_h', 'image_w']

    def __init__(
        self,
        attn_image_net,
        memory_a,
        linear_dropout_actor,
        actor,
        image_input_dims: tuple,
        num_image_features: int,
        actor_proprioceptive_input_dim: int,
        normalizer=None,
    ):
        super().__init__()
        import copy

        self.attn_image_net = copy.deepcopy(attn_image_net)
        self.rnn = copy.deepcopy(memory_a.rnn)
        self.linear = copy.deepcopy(linear_dropout_actor.linear)
        self.activation = copy.deepcopy(linear_dropout_actor.activation)
        self.actor = copy.deepcopy(actor)
        self.normalizer = copy.deepcopy(normalizer) if normalizer else nn.Identity()

        # Store dimensions as constants (declared in __constants__ for JIT)
        self.num_image_features = num_image_features
        self.actor_proprioceptive_input_dim = actor_proprioceptive_input_dim
        self.image_c = image_input_dims[0]
        self.image_h = image_input_dims[1]
        self.image_w = image_input_dims[2]

        # Register hidden state buffers for LSTM_SRU
        self.register_buffer(
            "hidden_state",
            torch.zeros(self.rnn.num_layers, 1, self.rnn.hidden_size)
        )
        self.register_buffer(
            "cell_state",
            torch.zeros(self.rnn.num_layers, 1, self.rnn.hidden_size)
        )

    def forward(self, observations: torch.Tensor, reset: bool = False) -> torch.Tensor:
        # Reset hidden states if requested (new episode)
        if reset:
            self.hidden_state.zero_()
            self.cell_state.zero_()

        observations = self.normalizer(observations)

        # Split observations into proprioceptive and image parts
        other_obs = observations[..., :-self.num_image_features]
        other_obs = other_obs.reshape(-1, self.actor_proprioceptive_input_dim)

        # Extract and reshape single camera image
        image_obs = observations[..., -self.num_image_features:]
        image_obs = image_obs.reshape(-1, self.image_c, self.image_h, self.image_w)

        # Attention processing
        image_features = self.attn_image_net(image_obs, other_obs)

        # Concatenate image features with proprioceptive observations
        combined_features = torch.cat([image_features, other_obs], dim=-1)

        # RNN processing
        combined_features, (h, c) = self.rnn(
            combined_features.unsqueeze(0),
            (self.hidden_state, self.cell_state)
        )
        self.hidden_state[:] = h
        self.cell_state[:] = c

        combined_features = combined_features.squeeze(0)

        # Linear + activation (no dropout during inference)
        combined_features = self.activation(self.linear(combined_features))

        # Actor MLP
        return self.actor(combined_features)

    @torch.jit.export
    def reset(self):
        """Reset hidden states for new episode."""
        self.hidden_state.zero_()
        self.cell_state.zero_()


class _ActorCriticSRUExporterDualCam(nn.Module):
    """JIT-exportable wrapper for ActorCriticSRU with dual cameras (optimized)."""

    __constants__ = ['num_image_features', 'actor_proprioceptive_input_dim', 'image_c', 'image_h', 'image_w']

    def __init__(
        self,
        attn_image_net,
        memory_a,
        linear_dropout_actor,
        actor,
        image_input_dims: tuple,
        num_image_features: int,
        actor_proprioceptive_input_dim: int,
        normalizer=None,
    ):
        super().__init__()
        import copy

        self.attn_image_net = copy.deepcopy(attn_image_net)
        self.rnn = copy.deepcopy(memory_a.rnn)
        self.linear = copy.deepcopy(linear_dropout_actor.linear)
        self.activation = copy.deepcopy(linear_dropout_actor.activation)
        self.actor = copy.deepcopy(actor)
        self.normalizer = copy.deepcopy(normalizer) if normalizer else nn.Identity()

        # Store dimensions as constants (declared in __constants__ for JIT)
        self.num_image_features = num_image_features
        self.actor_proprioceptive_input_dim = actor_proprioceptive_input_dim
        self.image_c = image_input_dims[0]
        self.image_h = image_input_dims[1]
        self.image_w = image_input_dims[2]

        # Register hidden state buffers for LSTM_SRU
        self.register_buffer(
            "hidden_state",
            torch.zeros(self.rnn.num_layers, 1, self.rnn.hidden_size)
        )
        self.register_buffer(
            "cell_state",
            torch.zeros(self.rnn.num_layers, 1, self.rnn.hidden_size)
        )

    def forward(self, observations: torch.Tensor, reset: bool = False) -> torch.Tensor:
        # Reset hidden states if requested (new episode)
        if reset:
            self.hidden_state.zero_()
            self.cell_state.zero_()

        observations = self.normalizer(observations)

        # Split observations into proprioceptive and image parts (2 cameras)
        other_obs = observations[..., :-self.num_image_features * 2]
        other_obs = other_obs.reshape(-1, self.actor_proprioceptive_input_dim)

        # Extract and reshape dual camera images
        image_obs_front = observations[..., -self.num_image_features * 2: -self.num_image_features]
        image_obs_back = observations[..., -self.num_image_features:]
        image_list: List[torch.Tensor] = [
            image_obs_front.reshape(-1, self.image_c, self.image_h, self.image_w),
            image_obs_back.reshape(-1, self.image_c, self.image_h, self.image_w),
        ]

        # Attention processing
        image_features = self.attn_image_net(image_list, other_obs)

        # Concatenate image features with proprioceptive observations
        combined_features = torch.cat([image_features, other_obs], dim=-1)

        # RNN processing
        combined_features, (h, c) = self.rnn(
            combined_features.unsqueeze(0),
            (self.hidden_state, self.cell_state)
        )
        self.hidden_state[:] = h
        self.cell_state[:] = c

        combined_features = combined_features.squeeze(0)

        # Linear + activation (no dropout during inference)
        combined_features = self.activation(self.linear(combined_features))

        # Actor MLP
        return self.actor(combined_features)

    @torch.jit.export
    def reset(self):
        """Reset hidden states for new episode."""
        self.hidden_state.zero_()
        self.cell_state.zero_()


def get_activation(act_name: str) -> nn.Module:
    """Get activation function by name."""
    if act_name == "elu":
        return nn.ELU(inplace=True)
    elif act_name == "celu":
        return nn.CELU(inplace=True)
    elif act_name == "selu":
        return nn.SELU(inplace=True)
    elif act_name == "relu":
        return nn.ReLU(inplace=True)
    elif act_name == "lrelu":
        return nn.LeakyReLU(inplace=True)
    elif act_name == "tanh":
        return nn.Tanh()
    elif act_name == "sigmoid":
        return nn.Sigmoid()
    else:
        raise ValueError(f"Invalid activation function: {act_name}")


class FeedForwardCell(nn.Module):
    """Memory-free stand-in for the recurrent cell.

    Same forward(x, (h, c)) -> (out, (h, c)) interface and shapes as nn.LSTM, so
    MemorySRU, PPO and the rollout storage are unchanged. Each step's output depends
    only on that step's input: out = tanh(W x + b), tanh to match the range of an
    LSTM's h. The (h, c) pair is all zeros, carried only to fill the storage slots.
    """

    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.fc = nn.Linear(input_size, hidden_size)

    def forward(self, x, hidden_states=None):
        if hidden_states is None:
            h = torch.zeros(self.num_layers, x.shape[1], self.hidden_size, device=x.device, dtype=x.dtype)
            hidden_states = (h, h.clone())
        return torch.tanh(self.fc(x)), hidden_states


class WindowTransformerCell(nn.Module):
    """Sliding-window transformer in place of the recurrent cell.

    The output at step t attends over the last `context` inputs (t-context+1 .. t); the
    current step is the last token and its output is used. Pre-LayerNorm encoder layers
    (norm_first) for stable RL training (Parisotto et al. 2020), learned embedding per
    window slot (slot = age of the token), output projected to hidden_size with tanh to
    match the range of an LSTM's h.

    Same forward(x, state) -> (out, state) interface as nn.LSTM. The state is
    (buffer, valid): the previous context-1 inputs, shape (context-1, B, input_size),
    and a 1/0 flag per slot, shape (context-1, B, 1). Empty slots (start of episode)
    are masked out of attention; the current token is always valid.
    """

    def __init__(self, input_size: int, hidden_size: int, context: int = 32, d_model: int = 128,
                 num_layers: int = 2, num_heads: int = 4, ff_dim: int = 256):
        super().__init__()
        self.input_size = input_size
        self.context = context
        self.in_proj = nn.Linear(input_size, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(context, d_model))
        nn.init.normal_(self.pos_embed, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=num_heads, dim_feedforward=ff_dim, dropout=0.0,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, hidden_size)

    def forward(self, x, hidden_states=None):
        T, B, _ = x.shape
        if hidden_states is None:
            buf = torch.zeros(self.context - 1, B, self.input_size, device=x.device, dtype=x.dtype)
            hidden_states = (buf, torch.zeros(self.context - 1, B, 1, device=x.device, dtype=x.dtype))
        buf, valid = hidden_states
        seq = torch.cat([buf, x], dim=0)                                      # (context-1+T, B, in)
        seq_valid = torch.cat([valid, torch.ones(T, B, 1, device=x.device, dtype=x.dtype)], dim=0)
        # one window of `context` tokens per output step: (T, B, context, in)
        win = seq.unfold(0, self.context, 1).permute(0, 1, 3, 2)
        win_valid = seq_valid.unfold(0, self.context, 1).squeeze(2)          # (T, B, context)
        tokens = self.in_proj(win.reshape(T * B, self.context, -1)) + self.pos_embed
        pad_mask = win_valid.reshape(T * B, self.context) < 0.5               # True = ignore
        z = tokens
        for layer in self.encoder.layers:
            if torch.is_grad_enabled():
                # PPO update: ~10k windows per mini-batch; keep only layer inputs, recompute the
                # rest in backward (same result, fits next to the simulator in GPU memory)
                z = torch.utils.checkpoint.checkpoint(layer, z, None, pad_mask, use_reentrant=False)
            else:
                z = layer(z, src_key_padding_mask=pad_mask)
        z = z[:, -1]                                                          # current-step token
        out = torch.tanh(self.out_proj(self.out_norm(z))).view(T, B, -1)
        new_state = (seq[-(self.context - 1):].detach(), seq_valid[-(self.context - 1):])
        return out, new_state


class MemorySRU(torch.nn.Module):
    """Memory module using plain LSTM_SRU (without attention).

    Attention is applied externally in batched mode for efficiency.

    Args:
        input_size: Size of input features (after attention + proprioceptive).
        num_layers: Number of RNN layers.
        hidden_size: Hidden state size.
    """

    def __init__(self, input_size: int, num_layers: int = 1, hidden_size: int = 256, rnn_type: str = "lstm_sru"):
        super().__init__()
        print(f"[MemorySRU] Init: input_size={input_size}, num_layers={num_layers}, hidden_size={hidden_size}, "
              f"rnn_type={rnn_type}")

        # rnn_type="lstm" (2026-10-15, SRU ablation): a plain nn.LSTM has the exact
        # same forward(x, (h,c)) -> (out, (h,c)) interface as LSTM_SRU (same shapes,
        # same stateless-call default), so it drops in here unchanged - only the
        # recurrent cell's gating math differs, nothing else in the architecture.
        if rnn_type == "lstm":
            self.rnn = nn.LSTM(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
            )
        elif rnn_type == "mlp":
            # rnn_type="mlp" (2026-10-29, memory-free baseline A3): same slot, no recurrence.
            self.rnn = FeedForwardCell(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
            )
        elif rnn_type == "transformer":
            # rnn_type="transformer" (2026-10-29, transformer baseline A6): 32-step sliding window.
            self.rnn = WindowTransformerCell(
                input_size=input_size,
                hidden_size=hidden_size,
                context=32,
            )
        else:
            self.rnn = LSTM_SRU(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
            )
        self.hidden_states = None
        # A transformer's state is its past inputs: on reset clear it, never copy another env's history.
        self.zero_reset = rnn_type == "transformer"

    def forward(self, input_features, masks=None, hidden_states=None):
        """Forward pass through the memory module.

        Args:
            input_features: Combined features tensor (after attention).
            masks: Mask tensor for batch mode (None for inference).
            hidden_states: Hidden states from previous step.

        Returns:
            RNN output tensor.
        """
        batch_mode = masks is not None
        if batch_mode:
            # In batch mode, hidden states must be provided.
            if hidden_states is None:
                raise ValueError("Hidden states not passed to memory module during policy update")
            out, _ = self.rnn(input_features, hidden_states)
            out = unpad_trajectories(out, masks)
        else:
            # In inference mode, use (or initialize) the module's hidden state.
            out, self.hidden_states = self.rnn(input_features.unsqueeze(0), self.hidden_states)
        return out

    def reset(self, dones, use_random_init=True):
        """Reset hidden states for terminated episodes.

        Memory-optimized: only operates on terminated environments instead of
        cloning the entire hidden state tensor.
        """
        if self.hidden_states is None:
            return

        done_mask = dones == 1
        if not done_mask.any():
            return

        done_indices = done_mask.nonzero(as_tuple=True)[0]
        num_done = done_indices.size(0)
        batch_size = dones.size(0)

        for hidden_state in self.hidden_states:
            if use_random_init and not self.zero_reset:
                # Sample random indices from entire batch (preserves original semantics)
                random_indices = torch.randint(0, batch_size, (num_done,), device=hidden_state.device)
                # Clone only the selected states to avoid in-place modification issues
                hidden_state[..., done_indices, :] = hidden_state[..., random_indices, :].clone()
            else:
                # Use zero initialization
                hidden_state[..., done_indices, :] = 0.0


class SimpleConsistentDropout(nn.Module):
    """Dropout that maintains consistent masks across a trajectory."""

    def __init__(self, p: float):
        super().__init__()
        self.p = p
        self.scale_factor = 1.0 / (1.0 - p)

    def forward(self, x, dropout_masks=None):
        if self.training:
            if dropout_masks is None:
                # Pre-scale the mask to avoid chained multiplications
                dropout_masks = torch.empty_like(x).bernoulli_(1 - self.p).mul_(self.scale_factor)
            out = x * dropout_masks
            return out, dropout_masks
        else:
            return x, None


class LinearConstDropout(nn.Module):
    """Linear layer with activation and consistent dropout.

    Combines a Linear layer, an activation, and consistent dropout that
    maintains the same mask across a trajectory.
    """

    def __init__(self, in_features: int, out_features: int, dropout_p: float, activation_name: str):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.activation = get_activation(activation_name)
        self.dropout = SimpleConsistentDropout(p=dropout_p)
        self.dropout_masks = None

    def forward(self, x, dropout_masks=None):
        x = self.linear(x)
        x = self.activation(x)
        if dropout_masks is None:
            x, self.dropout_masks = self.dropout(x, dropout_masks=self.dropout_masks)
        else:
            x, _ = self.dropout(x, dropout_masks)
        return x

    def get_dropout_mask(self):
        return self.dropout_masks

    def reset_dropout_mask(self):
        self.dropout_masks = None


class _ActorCriticSRUONNXExporterSingleCam(nn.Module):
    """ONNX-exportable wrapper for ActorCriticSRU with single camera.

    Hidden states are explicit inputs/outputs since ONNX doesn't support stateful ops.
    Positional encodings are lazily cached on first forward pass.
    """

    def __init__(
        self,
        attn_image_net,
        memory_a,
        linear_dropout_actor,
        actor,
        image_input_dims: tuple,
        num_image_features: int,
        actor_proprioceptive_input_dim: int,
        normalizer=None,
    ):
        super().__init__()
        import copy

        self.attn_image_net = copy.deepcopy(attn_image_net)
        self.rnn = copy.deepcopy(memory_a.rnn)
        self.linear = copy.deepcopy(linear_dropout_actor.linear)
        self.activation = copy.deepcopy(linear_dropout_actor.activation)
        self.actor = copy.deepcopy(actor)
        self.normalizer = copy.deepcopy(normalizer) if normalizer else nn.Identity()

        # Store dimensions
        self.num_image_features = num_image_features
        self.actor_proprioceptive_input_dim = actor_proprioceptive_input_dim
        self.image_c = image_input_dims[0]
        self.image_h = image_input_dims[1]
        self.image_w = image_input_dims[2]

    def forward(
        self, observations: torch.Tensor, hidden_state: torch.Tensor, cell_state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass with explicit hidden state I/O."""
        observations = self.normalizer(observations)

        # Split observations into proprioceptive and image parts
        other_obs = observations[..., :-self.num_image_features]
        other_obs = other_obs.reshape(-1, self.actor_proprioceptive_input_dim)

        # Extract and reshape single camera image, add depth dimension
        image_obs = observations[..., -self.num_image_features:]
        image_obs = image_obs.reshape(-1, self.image_c, self.image_h, self.image_w)
        image_obs = image_obs.unsqueeze(2)  # (B, C, 1, H, W)

        # Attention processing (positional encoding cached on first call)
        image_features = self.attn_image_net(image_obs, other_obs)

        # Concatenate image features with proprioceptive observations
        combined_features = torch.cat([image_features, other_obs], dim=-1)

        # RNN processing with explicit state I/O
        combined_features, (h_out, c_out) = self.rnn(
            combined_features.unsqueeze(0),
            (hidden_state, cell_state)
        )
        combined_features = combined_features.squeeze(0)

        # Linear + activation (no dropout during inference)
        combined_features = self.activation(self.linear(combined_features))

        # Actor MLP
        actions = self.actor(combined_features)
        return actions, h_out, c_out


class _ActorCriticSRUONNXExporterDualCam(nn.Module):
    """ONNX-exportable wrapper for ActorCriticSRU with dual cameras.

    Hidden states are explicit inputs/outputs since ONNX doesn't support stateful ops.
    Positional encodings are lazily cached on first forward pass.
    """

    def __init__(
        self,
        attn_image_net,
        memory_a,
        linear_dropout_actor,
        actor,
        image_input_dims: tuple,
        num_image_features: int,
        actor_proprioceptive_input_dim: int,
        normalizer=None,
    ):
        super().__init__()
        import copy

        self.attn_image_net = copy.deepcopy(attn_image_net)
        self.rnn = copy.deepcopy(memory_a.rnn)
        self.linear = copy.deepcopy(linear_dropout_actor.linear)
        self.activation = copy.deepcopy(linear_dropout_actor.activation)
        self.actor = copy.deepcopy(actor)
        self.normalizer = copy.deepcopy(normalizer) if normalizer else nn.Identity()

        # Store dimensions
        self.num_image_features = num_image_features
        self.actor_proprioceptive_input_dim = actor_proprioceptive_input_dim
        self.image_c = image_input_dims[0]
        self.image_h = image_input_dims[1]
        self.image_w = image_input_dims[2]

    def forward(
        self, observations: torch.Tensor, hidden_state: torch.Tensor, cell_state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass with explicit hidden state I/O."""
        observations = self.normalizer(observations)

        # Split observations into proprioceptive and image parts (2 cameras)
        other_obs = observations[..., :-self.num_image_features * 2]
        other_obs = other_obs.reshape(-1, self.actor_proprioceptive_input_dim)

        # Extract and reshape dual camera images, then stack along depth dimension
        image_obs_front = observations[..., -self.num_image_features * 2: -self.num_image_features]
        image_obs_back = observations[..., -self.num_image_features:]
        image_front = image_obs_front.reshape(-1, self.image_c, self.image_h, self.image_w)
        image_back = image_obs_back.reshape(-1, self.image_c, self.image_h, self.image_w)
        # Stack along depth dimension: (B, C, 2, H, W)
        image_stacked = torch.stack([image_front, image_back], dim=2)

        # Attention processing (positional encoding cached on first call)
        image_features = self.attn_image_net(image_stacked, other_obs)

        # Concatenate image features with proprioceptive observations
        combined_features = torch.cat([image_features, other_obs], dim=-1)

        # RNN processing with explicit state I/O
        combined_features, (h_out, c_out) = self.rnn(
            combined_features.unsqueeze(0),
            (hidden_state, cell_state)
        )
        combined_features = combined_features.squeeze(0)

        # Linear + activation (no dropout during inference)
        combined_features = self.activation(self.linear(combined_features))

        # Actor MLP
        actions = self.actor(combined_features)
        return actions, h_out, c_out
