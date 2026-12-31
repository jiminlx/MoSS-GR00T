# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Optional

import torch
import torch.nn.functional as F
from diffusers import ConfigMixin, ModelMixin
from diffusers.configuration_utils import register_to_config
from diffusers.models.attention import Attention, FeedForward
from diffusers.models.embeddings import (
    SinusoidalPositionalEmbedding,
    TimestepEmbedding,
    Timesteps,
)
from torch import nn

MODALITIES = ("tactile", "torque", "rlforce")


def _has_modality(prediction_mode: str, modality: str) -> bool:
    """True if `modality` is one of the '_'-separated parts of `prediction_mode`."""
    return f"_{modality}_" in f"_{prediction_mode}_"


class TimestepEncoder(nn.Module):
    def __init__(self, embedding_dim, compute_dtype=torch.float32):
        super().__init__()
        self.time_proj = Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=1)
        self.timestep_embedder = TimestepEmbedding(in_channels=256, time_embed_dim=embedding_dim)

    def forward(self, timesteps):
        dtype = next(self.parameters()).dtype
        timesteps_proj = self.time_proj(timesteps).to(dtype)
        timesteps_emb = self.timestep_embedder(timesteps_proj)
        return timesteps_emb


class AdaLayerNorm(nn.Module):
    def __init__(self, embedding_dim: int, norm_elementwise_affine: bool = False, norm_eps: float = 1e-5):
        super().__init__()
        output_dim = embedding_dim * 2
        self.silu = nn.SiLU()
        self.linear = nn.Linear(embedding_dim, output_dim)
        self.norm = nn.LayerNorm(output_dim // 2, norm_eps, norm_elementwise_affine)

    def forward(self, x: torch.Tensor, temb: Optional[torch.Tensor] = None) -> torch.Tensor:
        temb = self.linear(self.silu(temb))
        scale, shift = temb.chunk(2, dim=1)
        x = self.norm(x) * (1 + scale[:, None]) + shift[:, None]
        return x


class BasicTransformerBlock(nn.Module):
    """Standard Transformer Block used for Base mode and as sub-block in Joint mode."""

    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        dropout=0.0,
        cross_attention_dim: Optional[int] = None,
        activation_fn: str = "geglu",
        attention_bias: bool = False,
        upcast_attention: bool = False,
        norm_elementwise_affine: bool = True,
        norm_type: str = "layer_norm",
        norm_eps: float = 1e-5,
        final_dropout: bool = False,
        attention_type: str = "default",
        positional_embeddings: Optional[str] = None,
        num_positional_embeddings: Optional[int] = None,
        ff_inner_dim: Optional[int] = None,
        ff_bias: bool = True,
        attention_out_bias: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.num_attention_heads = num_attention_heads
        self.attention_head_dim = attention_head_dim
        self.norm_type = norm_type

        if positional_embeddings == "sinusoidal":
            self.pos_embed = SinusoidalPositionalEmbedding(dim, max_seq_length=num_positional_embeddings)
        else:
            self.pos_embed = None

        # 1. Norm & Attn
        if norm_type == "ada_norm":
            self.norm1 = AdaLayerNorm(dim)
        else:
            self.norm1 = nn.LayerNorm(dim, elementwise_affine=norm_elementwise_affine, eps=norm_eps)

        self.attn1 = Attention(
            query_dim=dim,
            heads=num_attention_heads,
            dim_head=attention_head_dim,
            dropout=dropout,
            bias=attention_bias,
            cross_attention_dim=cross_attention_dim,
            upcast_attention=upcast_attention,
            out_bias=attention_out_bias,
        )

        # 2. Norm & FF
        self.norm3 = nn.LayerNorm(dim, norm_eps, norm_elementwise_affine)
        self.ff = FeedForward(
            dim,
            dropout=dropout,
            activation_fn=activation_fn,
            final_dropout=final_dropout,
            inner_dim=ff_inner_dim,
            bias=ff_bias,
        )
        self.final_dropout = nn.Dropout(dropout) if final_dropout else None

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        temb: Optional[torch.LongTensor] = None,
    ) -> torch.Tensor:

        # Self-Attention
        if self.norm_type == "ada_norm":
            norm_hidden_states = self.norm1(hidden_states, temb)
        else:
            norm_hidden_states = self.norm1(hidden_states)

        if self.pos_embed is not None:
            norm_hidden_states = self.pos_embed(norm_hidden_states)

        attn_output = self.attn1(
            norm_hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            attention_mask=attention_mask,
        )
        if self.final_dropout:
            attn_output = self.final_dropout(attn_output)

        hidden_states = attn_output + hidden_states

        # Feed-forward
        norm_hidden_states = self.norm3(hidden_states)
        ff_output = self.ff(norm_hidden_states)
        hidden_states = ff_output + hidden_states

        return hidden_states


class MoSSJointTransformerBlock(nn.Module):
    """
    One DiT layer with a sub-block per stream (action + each enabled sensory modality).
    Cross-attention layers process the streams separately; self-attention layers attend jointly.
    """

    def __init__(
        self,
        prediction_mode: str,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        dropout=0.0,
        cross_attention_dim: Optional[int] = None,
        activation_fn: str = "geglu",
        attention_bias: bool = False,
        upcast_attention: bool = False,
        norm_elementwise_affine: bool = True,
        norm_type: str = "ada_norm",
        norm_eps: float = 1e-5,
        final_dropout: bool = False,
        positional_embeddings: Optional[str] = None,
        num_positional_embeddings: Optional[int] = None,
    ):
        super().__init__()
        self.prediction_mode = prediction_mode
        self.num_heads = num_attention_heads
        self.head_dim = attention_head_dim

        # Common kwargs for sub-blocks
        block_kwargs = {
            "dim": dim,
            "num_attention_heads": num_attention_heads,
            "attention_head_dim": attention_head_dim,
            "dropout": dropout,
            "cross_attention_dim": cross_attention_dim,
            "activation_fn": activation_fn,
            "attention_bias": attention_bias,
            "upcast_attention": upcast_attention,
            "norm_elementwise_affine": norm_elementwise_affine,
            "norm_type": norm_type,
            "norm_eps": norm_eps,
            "final_dropout": final_dropout,
            "positional_embeddings": positional_embeddings,
            "num_positional_embeddings": num_positional_embeddings,
        }

        # One sub-block per stream; the action block receives the pretrained weights
        self.streams = ["action"] + [m for m in MODALITIES if _has_modality(prediction_mode, m)]
        for name in self.streams:
            setattr(self, f"block_{name}", BasicTransformerBlock(**block_kwargs))

    def _joint_attention(
        self,
        hidden_states_map: dict,  # {'action': h, 'tactile': h, ...}
        temb_map: dict,  # {'action': temb, ...}
    ) -> dict:

        keys = self.streams
        blocks = [getattr(self, f"block_{k}") for k in keys]
        hidden_states = [hidden_states_map[k] for k in keys]
        tembs = [temb_map[k] for k in keys]

        batch_size = hidden_states[0].shape[0]
        seq_lens = [h.shape[1] for h in hidden_states]

        # 1. Norm
        normed_states = []
        pos_offset = 0

        for h, temb, block in zip(hidden_states, tembs, blocks):
            if block.norm_type == "ada_norm":
                normed_h = block.norm1(h, temb)
            else:
                normed_h = block.norm1(h)

            if block.pos_embed is not None:
                seq_len = normed_h.shape[1]
                # Instead of starting at 0, start after previous modality's range
                pe = block.pos_embed.pe[:, pos_offset : pos_offset + seq_len, :]
                normed_h = normed_h + pe.to(dtype=normed_h.dtype)
                pos_offset += seq_len

            normed_states.append(normed_h)

        # 2. Projections
        qs, ks, vs = [], [], []

        for h, block, key_name in zip(normed_states, blocks, keys):
            query = block.attn1.to_q(h)
            key = block.attn1.to_k(h)
            value = block.attn1.to_v(h)

            # Reshape
            query = query.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
            key = key.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
            value = value.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)

            qs.append(query)
            ks.append(key)
            vs.append(value)

        # 3. Concatenate
        joint_q = torch.cat(qs, dim=2)
        joint_k = torch.cat(ks, dim=2)
        joint_v = torch.cat(vs, dim=2)

        # 4. Attention
        joint_out = F.scaled_dot_product_attention(joint_q, joint_k, joint_v, is_causal=False)
        joint_out = joint_out.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.head_dim)

        # 5. Split & Output Projection
        outputs = {}
        start_idx = 0

        for idx, (h, block, key_name) in enumerate(zip(hidden_states, blocks, keys)):
            length = seq_lens[idx]
            end_idx = start_idx + length

            my_out = joint_out[:, start_idx:end_idx, :]
            my_out = block.attn1.to_out[0](my_out)
            my_out = block.attn1.to_out[1](my_out)

            h = my_out + h  # Residual 1

            # FF
            norm_h = block.norm3(h)
            ff_out = block.ff(norm_h)
            h = ff_out + h  # Residual 2

            outputs[key_name] = h
            start_idx = end_idx

        return outputs

    def forward(
        self,
        hidden_states: dict,
        tembs: dict,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        is_cross_attention: bool = False,
    ) -> dict:
        """`hidden_states` and `tembs` map stream name -> tensor; returns the same mapping."""
        if is_cross_attention:
            return {
                name: getattr(self, f"block_{name}")(
                    hidden_states[name], encoder_hidden_states=encoder_hidden_states, temb=tembs[name]
                )
                for name in self.streams
            }
        return self._joint_attention(hidden_states, tembs)


class MoSSDiT(ModelMixin, ConfigMixin):
    _supports_gradient_checkpointing = True

    @register_to_config
    def __init__(
        self,
        prediction_mode: str = "base",  # 'base', 'tactile', 'torque', 'tactile_torque'
        num_attention_heads: int = 8,
        attention_head_dim: int = 64,
        output_dim: int = 1024,  # Action dim (or input embedding dim)
        num_layers: int = 12,
        dropout: float = 0.1,
        attention_bias: bool = True,
        activation_fn: str = "gelu-approximate",
        num_embeds_ada_norm: Optional[int] = 1000,
        upcast_attention: bool = False,
        norm_type: str = "ada_norm",
        norm_elementwise_affine: bool = False,
        norm_eps: float = 1e-5,
        max_num_positional_embeddings: int = 512,
        compute_dtype=torch.float32,
        final_dropout: bool = True,
        positional_embeddings: Optional[str] = "sinusoidal",
        interleave_self_attention=False,
        cross_attention_dim: Optional[int] = None,
    ):
        super().__init__()
        self.prediction_mode = prediction_mode
        self.attention_head_dim = attention_head_dim
        self.inner_dim = self.config.num_attention_heads * self.config.attention_head_dim
        self.gradient_checkpointing = False

        self.streams = ["action"] + [m for m in MODALITIES if _has_modality(prediction_mode, m)]

        # 1. Timestep Encoders (one per stream)
        for name in self.streams:
            setattr(
                self,
                f"{name}_timestep_encoder",
                TimestepEncoder(self.inner_dim, compute_dtype=self.config.compute_dtype),
            )

        # 2. Transformer Blocks
        all_blocks = []
        for idx in range(self.config.num_layers):
            use_self_attn = idx % 2 == 1 and self.config.interleave_self_attention
            curr_cross_attention_dim = self.config.cross_attention_dim if not use_self_attn else None

            # Common arguments
            block_args = dict(
                dim=self.inner_dim,
                num_attention_heads=self.config.num_attention_heads,
                attention_head_dim=self.config.attention_head_dim,
                dropout=self.config.dropout,
                activation_fn=self.config.activation_fn,
                attention_bias=self.config.attention_bias,
                upcast_attention=self.config.upcast_attention,
                norm_type=norm_type,
                norm_elementwise_affine=self.config.norm_elementwise_affine,
                norm_eps=self.config.norm_eps,
                positional_embeddings=positional_embeddings,
                num_positional_embeddings=self.config.max_num_positional_embeddings,
                final_dropout=final_dropout,
                cross_attention_dim=curr_cross_attention_dim,
            )

            if prediction_mode == "base":
                all_blocks.append(BasicTransformerBlock(**block_args))
            else:
                all_blocks.append(MoSSJointTransformerBlock(prediction_mode=prediction_mode, **block_args))

        self.transformer_blocks = nn.ModuleList(all_blocks)

        # 3. Output Heads (one per stream)
        for name in self.streams:
            setattr(self, f"norm_out_{name}", nn.LayerNorm(self.inner_dim, elementwise_affine=False, eps=1e-6))
            setattr(self, f"proj_out_1_{name}", nn.Linear(self.inner_dim, 2 * self.inner_dim))
            setattr(self, f"proj_out_2_{name}", nn.Linear(self.inner_dim, self.config.output_dim))

    def forward(
        self,
        action_hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: Optional[torch.LongTensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        return_all_hidden_states: bool = False,
        **sensory_hidden_states: Optional[torch.Tensor],
    ):
        """
        Sensory streams are passed as `<modality>_hidden_states=...` keyword arguments.
        Returns the action output, or a tuple (action, *enabled modalities) in MODALITIES order.
        """
        # 1. Encode Timesteps
        tembs = {name: getattr(self, f"{name}_timestep_encoder")(timestep) for name in self.streams}

        # 2. Collect streams
        hidden_states = {"action": action_hidden_states.contiguous()}
        for name in self.streams[1:]:
            hidden_states[name] = sensory_hidden_states[f"{name}_hidden_states"].contiguous()
        all_hidden_states = [hidden_states["action"]]

        # 3. Transformer Loops: odd layers are (joint) self-attention, even layers cross-attend to VL
        for idx, block in enumerate(self.transformer_blocks):
            is_self_attn_layer = idx % 2 == 1 and self.config.interleave_self_attention
            layer_encoder_hidden_states = None if is_self_attn_layer else encoder_hidden_states

            if self.prediction_mode == "base":
                hidden_states["action"] = block(
                    hidden_states=hidden_states["action"],
                    attention_mask=None,
                    encoder_hidden_states=layer_encoder_hidden_states,
                    encoder_attention_mask=None,
                    temb=tembs["action"],
                )
            else:
                hidden_states = block(
                    hidden_states,
                    tembs,
                    encoder_hidden_states=layer_encoder_hidden_states,
                    is_cross_attention=not is_self_attn_layer,
                )

            if return_all_hidden_states:
                all_hidden_states.append(hidden_states["action"])

        # 4. Output Projections
        outputs = []
        for name in self.streams:
            shift, scale = getattr(self, f"proj_out_1_{name}")(F.silu(tembs[name])).chunk(2, dim=1)
            out = getattr(self, f"norm_out_{name}")(hidden_states[name]) * (1 + scale[:, None]) + shift[:, None]
            outputs.append(getattr(self, f"proj_out_2_{name}")(out))

        if return_all_hidden_states:
            return tuple(outputs), all_hidden_states
        if len(outputs) == 1:
            return outputs[0]
        return tuple(outputs)


class SelfAttentionTransformer(ModelMixin, ConfigMixin):
    _supports_gradient_checkpointing = True

    @register_to_config
    def __init__(
        self,
        num_attention_heads: int = 8,
        attention_head_dim: int = 64,
        output_dim: int = 26,
        num_layers: int = 12,
        dropout: float = 0.1,
        attention_bias: bool = True,
        activation_fn: str = "gelu-approximate",
        num_embeds_ada_norm: Optional[int] = 1000,
        upcast_attention: bool = False,
        max_num_positional_embeddings: int = 512,
        compute_dtype=torch.float32,
        final_dropout: bool = True,
        positional_embeddings: Optional[str] = "sinusoidal",
        interleave_self_attention=False,
    ):
        super().__init__()
        self.attention_head_dim = attention_head_dim
        self.inner_dim = self.config.num_attention_heads * self.config.attention_head_dim
        self.gradient_checkpointing = False

        self.transformer_blocks = nn.ModuleList(
            [
                BasicTransformerBlock(
                    self.inner_dim,
                    self.config.num_attention_heads,
                    self.config.attention_head_dim,
                    dropout=self.config.dropout,
                    activation_fn=self.config.activation_fn,
                    attention_bias=self.config.attention_bias,
                    upcast_attention=self.config.upcast_attention,
                    positional_embeddings=positional_embeddings,
                    num_positional_embeddings=self.config.max_num_positional_embeddings,
                    final_dropout=final_dropout,
                )
                for _ in range(self.config.num_layers)
            ]
        )

    def forward(self, hidden_states: torch.Tensor, return_all_hidden_states: bool = False):
        hidden_states = hidden_states.contiguous()
        all_hidden_states = [hidden_states]

        for block in self.transformer_blocks:
            hidden_states = block(hidden_states)
            all_hidden_states.append(hidden_states)

        if return_all_hidden_states:
            return hidden_states, all_hidden_states
        else:
            return hidden_states
