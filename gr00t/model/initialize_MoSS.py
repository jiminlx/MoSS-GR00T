# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math

import torch
import torch.nn as nn

# -----------------------------------------------------------------------------
# 1. Helper Initialization Functions
# -----------------------------------------------------------------------------


def _init_category_specific_linear(mod, kaiming=True, std=0.02):
    """Initializes CategorySpecificLinear layers."""
    W = mod.W  # [C, I, O]
    with torch.no_grad():
        for c in range(W.shape[0]):
            if kaiming:
                nn.init.kaiming_uniform_(W[c], a=math.sqrt(5))
            else:
                nn.init.normal_(W[c], mean=0.0, std=std)
        nn.init.zeros_(mod.b)
    # Ensure FP32 for stability
    mod.W.data = mod.W.data.float()
    mod.b.data = mod.b.data.float()


def _init_weights_xavier(m):
    """Standard Xavier Initialization."""
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif m.__class__.__name__ == "CategorySpecificLinear":
        _init_category_specific_linear(m, kaiming=False, std=0.02)


def _init_weights_small_noise(m, std=1e-4):
    """Initialize with very small noise (near zero)."""
    if isinstance(m, nn.Linear):
        nn.init.normal_(m.weight, mean=0.0, std=std)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif m.__class__.__name__ == "CategorySpecificLinear":
        _init_category_specific_linear(m, kaiming=False, std=std)


def _init_weights_zero(m):
    """Initialize to pure zero."""
    if isinstance(m, nn.Linear):
        nn.init.constant_(m.weight, 0)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif m.__class__.__name__ == "CategorySpecificLinear":
        nn.init.constant_(m.W, 0)
        nn.init.constant_(m.b, 0)


# -----------------------------------------------------------------------------
# 2. Component Specific Initializers
# -----------------------------------------------------------------------------


def _init_mlp_encoder(encoder_module):
    """Initializes Condition/Diffusion Encoders (MLP structure)."""
    # 1. Initialize all layers with Xavier first
    encoder_module.apply(_init_weights_xavier)

    # 2. Zero-out the last layer to ensure zero output initially
    # Case A: MultiEmbodimentEncoder (has W1, W2, W3) -> Zero W3
    if hasattr(encoder_module, "W3"):
        _init_weights_small_noise(encoder_module.W3, std=1e-5)

    # Case B: CategorySpecificMLP (has layer1, layer2) -> Zero layer2
    elif hasattr(encoder_module, "layer2"):
        _init_weights_small_noise(encoder_module.layer2, std=1e-5)


def _init_prediction_decoder(decoder_module):
    """Initializes Projection Decoders (Linear -> ReLU -> Linear)."""
    # w1: Kaiming Uniform
    nn.init.kaiming_uniform_(decoder_module.w1.weight, a=math.sqrt(5))
    nn.init.zeros_(decoder_module.w1.bias)

    # w2: Zero Initialization (To start with 0 loss impact)
    nn.init.zeros_(decoder_module.w2.weight)
    nn.init.zeros_(decoder_module.w2.bias)

    # Force FP32
    for p in decoder_module.parameters():
        p.data = p.data.float()


# -----------------------------------------------------------------------------
# 3. Main Reset Function
# -----------------------------------------------------------------------------


def force_reset_new_modalities_to_zero_MoSS(model):
    """
    Initialize the sensory streams added on top of the pretrained action expert.

    Every stream starts with near-zero tokens and zero outputs, so that training starts
    close to the behaviour of the pretrained action expert:
      - encoders: Xavier, last layer near zero (std 1e-5)
      - decoders: last layer zero
      - DiT sub-blocks: Xavier inside, zero at both residual exits
      - DiT output projections: near zero (std 1e-5)
    """
    head = model.action_head
    dit = head.model
    print(f"[Force Reset] Starting Zero-Initialization for mode: {model.prediction_mode.upper()}")

    for name in head.modalities:
        _init_mlp_encoder(getattr(head, f"{name}_cond_encoder"))
        _init_mlp_encoder(getattr(head, f"{name}_diffusion_encoder"))
        _init_prediction_decoder(getattr(head, f"{name}_decoder"))
        getattr(dit, f"{name}_timestep_encoder").apply(_init_weights_xavier)

    for block in dit.transformer_blocks:
        for name in head.modalities:
            sub_block = getattr(block, f"block_{name}")
            sub_block.apply(_init_weights_xavier)
            # Residual exits: attention output projection and the last feed-forward layer
            _init_weights_zero(sub_block.attn1.to_out[0])
            _init_weights_zero([m for m in sub_block.modules() if isinstance(m, nn.Linear)][-1])

    for name in head.modalities:
        _init_weights_small_noise(getattr(dit, f"proj_out_1_{name}"), std=1e-5)
        _init_weights_small_noise(getattr(dit, f"proj_out_2_{name}"), std=1e-5)

    print("[Force Reset] Complete.")


# -----------------------------------------------------------------------------
# 4. Verification Function
# -----------------------------------------------------------------------------


@torch.no_grad()
def verify_zero_initialization_MoSS(model):
    """Check that freshly initialized stream encoders and decoders output (near) zero."""
    head = model.action_head
    B, T = 2, 10
    timesteps = torch.zeros(B, device=head.device)
    cat_ids = torch.zeros(B, dtype=torch.long, device=head.device)

    for name in head.modalities:
        dim = getattr(head.config, f"max_{name}_dim")
        enc_max = (
            getattr(head, f"{name}_diffusion_encoder")(
                torch.randn(B, T, dim, device=head.device), timesteps, cat_ids
            )
            .abs()
            .max()
            .item()
        )
        dec_max = (
            getattr(head, f"{name}_decoder")(torch.randn(B, T, head.hidden_size, device=head.device))
            .abs()
            .max()
            .item()
        )
        print(
            f"[Verification] {name}: encoder max {enc_max:.6f} ({'PASS' if enc_max < 1e-3 else 'FAIL'}), "
            f"decoder max {dec_max:.6f} ({'PASS' if dec_max < 1e-4 else 'FAIL'})"
        )
