# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Beta
from transformers import PretrainedConfig
from transformers.feature_extraction_utils import BatchFeature

from gr00t.model.action_head.action_encoder import (
    SinusoidalPositionalEncoding,
    swish,
)

from .cross_attention_dit_MoSS import MODALITIES, MoSSDiT, SelfAttentionTransformer, _has_modality


# -----------------------------------------------------------------------------
# Encoders / Decoders (Shared)
# -----------------------------------------------------------------------------
class CategorySpecificLinear(nn.Module):
    def __init__(self, num_categories, input_dim, hidden_dim):
        super().__init__()
        self.num_categories = num_categories
        self.W = nn.Parameter(0.02 * torch.randn(num_categories, input_dim, hidden_dim))
        self.b = nn.Parameter(torch.zeros(num_categories, hidden_dim))

    def forward(self, x, cat_ids):
        selected_W = self.W[cat_ids]
        selected_b = self.b[cat_ids]
        return torch.bmm(x, selected_W) + selected_b.unsqueeze(1)


class CategorySpecificMLP(nn.Module):
    def __init__(self, num_categories, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.layer1 = CategorySpecificLinear(num_categories, input_dim, hidden_dim)
        self.layer2 = CategorySpecificLinear(num_categories, hidden_dim, output_dim)

    def forward(self, x, cat_ids):
        hidden = F.relu(self.layer1(x, cat_ids))
        return self.layer2(hidden, cat_ids)


class MultiEmbodimentActionEncoder(nn.Module):
    def __init__(self, action_dim, hidden_size, num_embodiments):
        super().__init__()
        self.W1 = CategorySpecificLinear(num_embodiments, action_dim, hidden_size)
        self.W2 = CategorySpecificLinear(num_embodiments, 2 * hidden_size, hidden_size)
        self.W3 = CategorySpecificLinear(num_embodiments, hidden_size, hidden_size)
        self.pos_encoding = SinusoidalPositionalEncoding(hidden_size)

    def forward(self, actions, timesteps, cat_ids):
        B, T, _ = actions.shape
        if timesteps.dim() == 1:
            timesteps = timesteps.unsqueeze(1).expand(-1, T)

        a_emb = self.W1(actions, cat_ids)
        tau_emb = self.pos_encoding(timesteps).to(dtype=a_emb.dtype)
        x = torch.cat([a_emb, tau_emb], dim=-1)
        x = swish(self.W2(x, cat_ids))
        return self.W3(x, cat_ids)


class MultiEmbodimentModalityEncoder(nn.Module):
    """Generic Encoder for Tactile or Torque"""

    def __init__(self, input_dim, hidden_size, num_embodiments):
        super().__init__()
        self.W1 = CategorySpecificLinear(num_embodiments, input_dim, hidden_size)
        self.W2 = CategorySpecificLinear(num_embodiments, 2 * hidden_size, hidden_size)
        self.W3 = CategorySpecificLinear(num_embodiments, hidden_size, hidden_size)
        self.pos_encoding = SinusoidalPositionalEncoding(hidden_size)

    def forward(self, inputs, timesteps, cat_ids):
        B, T, _ = inputs.shape
        if timesteps.dim() == 1:
            timesteps = timesteps.unsqueeze(1).expand(-1, T)

        t_emb = self.W1(inputs, cat_ids)
        tau_emb = self.pos_encoding(timesteps).to(dtype=t_emb.dtype)
        x = torch.cat([t_emb, tau_emb], dim=-1)
        x = swish(self.W2(x, cat_ids))
        return self.W3(x, cat_ids)


class ModalityDecoder(nn.Module):
    """Generic Decoder"""

    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.w1 = nn.Linear(input_dim, hidden_dim)
        self.w2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        return self.w2(F.relu(self.w1(x)))


@dataclass
class FlowmatchingActionMoSSHeadConfig(PretrainedConfig):
    # Common Configs
    add_pos_embed: bool = field(default=True)
    diffusion_model_cfg: dict = field(default=None)
    input_embedding_dim: int = field(default=1536)
    backbone_embedding_dim: int = field(default=1536)
    hidden_size: int = field(default=1024)
    max_seq_len: int = field(default=1024)
    action_dim: int = field(default=None)
    action_horizon: int = field(default=None)

    # Noise Config
    noise_beta_alpha: float = field(default=1.5)
    noise_beta_beta: float = field(default=1.0)
    noise_s: float = field(default=0.999)
    num_timestep_buckets: int = field(default=1000)
    num_inference_timesteps: int = field(default=None)

    # Embodiment
    max_num_embodiments: int = field(default=32)
    max_state_dim: int = 64

    # Tuning
    tune_projector: bool = field(default=True)
    tune_diffusion_model: bool = field(default=True)

    # Vision Tokens
    num_target_vision_tokens: int = field(default=32)
    use_vlln: bool = field(default=True)
    vl_self_attention_cfg: dict = field(default=None)

    # Unified Mode Control
    prediction_mode: str = field(default="base")

    # Modality Specifics
    max_tactile_dim: int = 30
    max_torque_dim: int = 7
    max_rlforce_dim: int = 6
    tactile_loss_weight: float = 0.1
    torque_loss_weight: float = 0.1
    rlforce_loss_weight: float = 0.1
    history_seq_len: int = field(default=16)
    future_seq_len: int = field(default=16)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for key, value in kwargs.items():
            setattr(self, key, value)


# -----------------------------------------------------------------------------
# Main Unified Head Class
# -----------------------------------------------------------------------------
class FlowmatchingActionMoSSHead(nn.Module):
    config_class = FlowmatchingActionMoSSHeadConfig
    supports_gradient_checkpointing = True

    def __init__(self, config: FlowmatchingActionMoSSHeadConfig):
        super().__init__()
        self.config = config
        self.prediction_mode = config.prediction_mode
        self.hidden_size = config.hidden_size
        self.input_embedding_dim = config.input_embedding_dim
        self.action_dim = config.action_dim
        self.action_horizon = config.action_horizon
        self.num_inference_timesteps = config.num_inference_timesteps
        self.num_timestep_buckets = config.num_timestep_buckets
        self.future_seq_len = config.future_seq_len
        self.modalities = [m for m in MODALITIES if _has_modality(self.prediction_mode, m)]

        # 1. Initialize Unified DiT Model
        self.model = MoSSDiT(prediction_mode=self.prediction_mode, **config.diffusion_model_cfg)

        # 2. Common Encoders/Decoders
        self.state_encoder = CategorySpecificMLP(
            config.max_num_embodiments, config.max_state_dim, self.hidden_size, self.input_embedding_dim
        )
        self.action_encoder = MultiEmbodimentActionEncoder(
            config.action_dim, self.input_embedding_dim, config.max_num_embodiments
        )
        self.action_decoder = CategorySpecificMLP(
            config.max_num_embodiments, self.hidden_size, self.hidden_size, self.action_dim
        )
        self.future_tokens = nn.Embedding(config.num_target_vision_tokens, self.input_embedding_dim)
        nn.init.normal_(self.future_tokens.weight, mean=0.0, std=0.02)

        # 3. Sensory streams: history (condition) encoder, noisy-future encoder, decoder
        for name in self.modalities:
            dim = getattr(config, f"max_{name}_dim")
            cond_encoder = CategorySpecificMLP(
                config.max_num_embodiments, dim, self.hidden_size, self.input_embedding_dim
            )
            diffusion_encoder = MultiEmbodimentModalityEncoder(
                dim, self.input_embedding_dim, config.max_num_embodiments
            )
            decoder = ModalityDecoder(self.hidden_size, self.hidden_size, dim)
            setattr(self, f"{name}_cond_encoder", cond_encoder)
            setattr(self, f"{name}_diffusion_encoder", diffusion_encoder)
            setattr(self, f"{name}_decoder", decoder)

        # 4. Shared Utilities
        self.vlln = nn.LayerNorm(config.backbone_embedding_dim) if config.use_vlln else nn.Identity()
        self.vl_self_attention = (
            SelfAttentionTransformer(**config.vl_self_attention_cfg) if config.use_vlln else nn.Identity()
        )

        if config.add_pos_embed:
            self.position_embedding = nn.Embedding(config.max_seq_len, self.input_embedding_dim)
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)

        self.beta_dist = Beta(config.noise_beta_alpha, config.noise_beta_beta)

        # Initial Parameter Setup
        if self.prediction_mode == "base":
            self.set_trainable_parameters_base(config.tune_projector, config.tune_diffusion_model)
        else:
            self.set_trainable_parameters(
                training_stage="stage1_alignment",
                tune_projector=config.tune_projector,
                tune_diffusion_model=config.tune_diffusion_model,
            )

    # -------------------------------------------------------------------------
    # Parameter Control
    # -------------------------------------------------------------------------
    def set_trainable_parameters_base(self, tune_projector, tune_diffusion_model):
        """Logic for Base Model (Simpler)"""
        self.tune_projector = tune_projector
        self.tune_diffusion_model = tune_diffusion_model
        for p in self.parameters():
            p.requires_grad = True

        if not tune_projector:
            self.state_encoder.requires_grad_(False)
            self.action_encoder.requires_grad_(False)
            self.action_decoder.requires_grad_(False)
            if self.config.add_pos_embed:
                self.position_embedding.requires_grad_(False)

        if not tune_diffusion_model:
            self.model.requires_grad_(False)

    def set_trainable_parameters(
        self, training_stage="stage1_alignment", tune_projector=True, tune_diffusion_model=True
    ):
        """Logic for Joint Models (Stage 1, 2)"""
        if self.prediction_mode == "base":
            return self.set_trainable_parameters_base(tune_projector, tune_diffusion_model)

        self.current_stage = training_stage
        self.tune_projector = tune_projector
        self.tune_diffusion_model = tune_diffusion_model

        for p in self.parameters():
            p.requires_grad = True

        if training_stage == "frozen":
            for p in self.parameters():
                p.requires_grad = False
            return

        # Stage 1: Freeze Action, Train Modalities
        if training_stage == "stage1_alignment":
            self.state_encoder.requires_grad_(False)
            self.action_encoder.requires_grad_(False)
            self.action_decoder.requires_grad_(False)
            self.future_tokens.requires_grad_(False)
            if self.config.add_pos_embed:
                self.position_embedding.requires_grad_(False)  # action PE

            # Freeze pretrained VL adapter: stage 1 trains only the new sensory streams
            self.vlln.requires_grad_(False)
            self.vl_self_attention.requires_grad_(False)

            # Freeze Action parts in DiT
            if hasattr(self.model, "transformer_blocks"):
                for block in self.model.transformer_blocks:
                    if hasattr(block, "block_action"):
                        block.block_action.requires_grad_(False)

            # Freeze Output Action related parameters
            if hasattr(self.model, "action_timestep_encoder"):
                self.model.action_timestep_encoder.requires_grad_(False)
            if hasattr(self.model, "norm_out_action"):
                self.model.norm_out_action.requires_grad_(False)
            if hasattr(self.model, "proj_out_1_action"):
                self.model.proj_out_1_action.requires_grad_(False)
            if hasattr(self.model, "proj_out_2_action"):
                self.model.proj_out_2_action.requires_grad_(False)

        # Stage 2: Train All
        elif training_stage == "stage2_joint":
            if not tune_projector:
                self.state_encoder.requires_grad_(False)
                self.action_encoder.requires_grad_(False)
                self.action_decoder.requires_grad_(False)

            if not tune_diffusion_model:
                self.model.requires_grad_(False)

    def set_frozen_modules_to_eval_mode(self):
        if not self.training:
            return

        # Base Mode Eval
        if self.prediction_mode == "base":
            if not self.tune_projector:
                self.state_encoder.eval()
                self.action_encoder.eval()
                self.action_decoder.eval()
                if self.config.add_pos_embed:
                    self.position_embedding.eval()
            if not self.tune_diffusion_model:
                self.model.eval()
            return

        # Joint Mode Stage 1 Eval
        if hasattr(self, "current_stage") and self.current_stage == "stage1_alignment":
            self.state_encoder.eval()
            self.action_encoder.eval()
            self.action_decoder.eval()
            self.vlln.eval()
            self.vl_self_attention.eval()  # disable its dropout while frozen

            if hasattr(self.model, "action_timestep_encoder"):
                self.model.action_timestep_encoder.eval()
            if hasattr(self.model, "norm_out_action"):
                self.model.norm_out_action.eval()

            if hasattr(self.model, "transformer_blocks"):
                for block in self.model.transformer_blocks:
                    if hasattr(block, "block_action"):
                        block.block_action.eval()

    # -------------------------------------------------------------------------
    # Helper Methods
    # -------------------------------------------------------------------------
    def sample_time(self, batch_size, device, dtype):
        sample = self.beta_dist.sample([batch_size]).to(device, dtype=dtype)
        return (self.config.noise_s - sample) / self.config.noise_s

    def prepare_input(self, batch: dict) -> BatchFeature:
        return BatchFeature(data=batch)

    def process_backbone_output(self, backbone_output: BatchFeature) -> BatchFeature:
        backbone_features = backbone_output["backbone_features"]
        backbone_features = self.vlln(backbone_features)
        backbone_features = self.vl_self_attention(backbone_features)
        backbone_output["backbone_features"] = backbone_features
        return backbone_output

    # -------------------------------------------------------------------------
    # Forward (Training)
    # -------------------------------------------------------------------------
    def forward(
        self,
        backbone_output: BatchFeature,
        action_input: BatchFeature,
        **sensory_inputs,
    ) -> BatchFeature:
        """`sensory_inputs` holds `<modality>_history_input` and `<modality>_future_input` per enabled stream."""
        history_inputs = {name: sensory_inputs[f"{name}_history_input"] for name in self.modalities}
        future_inputs = {name: sensory_inputs[f"{name}_future_input"] for name in self.modalities}

        self.set_frozen_modules_to_eval_mode()
        backbone_output = self.process_backbone_output(backbone_output)
        vl_embs = backbone_output.backbone_features
        device = vl_embs.device
        embodiment_id = action_input.embodiment_id

        # Time Sampling
        B = vl_embs.shape[0]
        t = self.sample_time(B, device, vl_embs.dtype)
        t = t[:, None, None]
        t_discretized = (t[:, 0, 0] * self.num_timestep_buckets).long()

        # 1. Action stream: [State, Future, Action]
        state_features = self.state_encoder(action_input.state, embodiment_id)
        future_tokens = self.future_tokens.weight.unsqueeze(0).expand(B, -1, -1)

        actions = action_input.action
        actions_noise = torch.randn_like(actions)
        noisy_action = (1 - t) * actions_noise + t * actions
        vel_action = actions - actions_noise
        action_features = self.action_encoder(noisy_action, t_discretized, embodiment_id)
        action_stream = torch.cat([state_features, future_tokens, action_features], dim=1)

        # 2. Sensory streams: [History (condition), Noisy future]
        conds, streams, targets = {}, {}, {}
        for name in self.modalities:
            cond_encoder = getattr(self, f"{name}_cond_encoder")
            diffusion_encoder = getattr(self, f"{name}_diffusion_encoder")
            history = history_inputs[name][name]
            future = future_inputs[name][name]

            cond = cond_encoder(history, embodiment_id)
            noise = torch.randn_like(future)
            noisy = (1 - t) * noise + t * future
            feat = diffusion_encoder(noisy, t_discretized, embodiment_id)
            targets[name] = future - noise  # flow-matching velocity
            conds[name] = cond
            streams[name] = torch.cat([cond, feat], dim=1)

        # 3. Add Positional Embeddings
        if self.config.add_pos_embed:
            pos_ids_action = torch.arange(action_stream.shape[1], device=device)
            action_stream = action_stream + self.position_embedding(pos_ids_action).unsqueeze(0)

        # 4. Model Forward
        model_outs = self.model(
            action_hidden_states=action_stream,
            **{f"{name}_hidden_states": stream for name, stream in streams.items()},
            encoder_hidden_states=vl_embs,
            timestep=t_discretized,
            encoder_attention_mask=backbone_output.backbone_attention_mask,
            return_all_hidden_states=False,
        )
        # Output order: action, then the enabled modalities in MODALITIES order
        if self.prediction_mode == "base":
            outs = {"action": model_outs}
        else:
            outs = dict(zip(["action", *self.modalities], model_outs))

        # 5. Loss Calculation
        total_loss = 0.0
        log_metrics = {}

        pred_actions = self.action_decoder(outs["action"], embodiment_id)
        pred_actions = pred_actions[:, -self.action_horizon :]
        action_mask = action_input.action_mask
        action_loss = (
            F.mse_loss(pred_actions, vel_action, reduction="none") * action_mask
        ).sum() / action_mask.sum()

        # Stage 1 freezes the action expert: only the sensory losses are used, with weight 1
        is_action_training = any(p.requires_grad for p in self.action_decoder.parameters())
        if is_action_training:
            total_loss += action_loss
            log_metrics["action_loss"] = action_loss

        for name in self.modalities:
            pred = getattr(self, f"{name}_decoder")(outs[name][:, conds[name].size(1) :])

            mask = getattr(future_inputs[name], f"{name}_mask", torch.ones_like(pred))
            loss = (F.mse_loss(pred, targets[name], reduction="none") * mask).sum() / mask.sum()

            weight = getattr(self.config, f"{name}_loss_weight") if is_action_training else 1.0
            total_loss += weight * loss
            log_metrics[f"{name}_loss"] = weight * loss

        log_metrics["loss"] = total_loss
        return BatchFeature(data=log_metrics)

    # -------------------------------------------------------------------------
    # Inference (Get Action)
    # -------------------------------------------------------------------------
    @torch.no_grad()
    def get_action(
        self,
        backbone_output: BatchFeature,
        action_input: BatchFeature,
        **sensory_inputs,
    ) -> BatchFeature:
        """`sensory_inputs` holds the history as `<modality>_input` per enabled stream."""
        history_inputs = {name: sensory_inputs[f"{name}_input"] for name in self.modalities}

        backbone_output = self.process_backbone_output(backbone_output)
        vl_embs = backbone_output.backbone_features
        device = vl_embs.device
        B = vl_embs.shape[0]
        embodiment_id = action_input.embodiment_id

        # 1. Conditioning
        state_features = self.state_encoder(action_input.state, embodiment_id)
        future_tokens = self.future_tokens.weight.unsqueeze(0).expand(B, -1, -1)

        conds = {}
        for name in self.modalities:
            cond_encoder = getattr(self, f"{name}_cond_encoder")
            history = history_inputs[name][name]
            if history.dim() == 2:
                history = history.unsqueeze(0)
            conds[name] = cond_encoder(history, embodiment_id)

        # 2. Initialize Noise
        noise_kwargs = dict(device=device, dtype=vl_embs.dtype)
        actions = torch.randn(B, self.action_horizon, self.action_dim, **noise_kwargs)
        samples = {}
        for name in self.modalities:
            shape = (B, self.future_seq_len, getattr(self.config, f"max_{name}_dim"))
            samples[name] = torch.randn(*shape, **noise_kwargs)

        # 3. Denoising Loop
        num_steps = self.num_inference_timesteps
        dt = 1.0 / num_steps

        for i in range(num_steps):
            t_cont = i / num_steps
            t_discrete = int(t_cont * self.num_timestep_buckets)
            t_tensor = torch.full((B,), t_discrete, device=device)

            action_feat = self.action_encoder(actions, t_tensor, embodiment_id)
            action_stream = torch.cat([state_features, future_tokens, action_feat], dim=1)

            streams = {}
            for name in self.modalities:
                diffusion_encoder = getattr(self, f"{name}_diffusion_encoder")
                feat = diffusion_encoder(samples[name], t_tensor, embodiment_id)
                streams[name] = torch.cat([conds[name], feat], dim=1)

            if self.config.add_pos_embed:
                pos_ids = torch.arange(action_stream.shape[1], device=device)
                action_stream = action_stream + self.position_embedding(pos_ids).unsqueeze(0)

            model_outs = self.model(
                action_hidden_states=action_stream,
                **{f"{name}_hidden_states": stream for name, stream in streams.items()},
                encoder_hidden_states=vl_embs,
                timestep=t_tensor,
                encoder_attention_mask=backbone_output.backbone_attention_mask,
            )
            if self.prediction_mode == "base":
                outs = {"action": model_outs}
            else:
                outs = dict(zip(["action", *self.modalities], model_outs))

            # Decode velocities and integrate
            actions = actions + dt * self.action_decoder(outs["action"], embodiment_id)[:, -self.action_horizon :]
            for name in self.modalities:
                velocity = getattr(self, f"{name}_decoder")(outs[name][:, conds[name].size(1) :])
                samples[name] = samples[name] + dt * velocity

        result = {"action_pred": actions}
        for name in self.modalities:
            result[f"{name}_pred"] = samples[name]

        return BatchFeature(data=result)

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype
