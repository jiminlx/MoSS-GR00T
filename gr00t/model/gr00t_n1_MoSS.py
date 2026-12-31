# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass, field

import numpy as np
import torch
import tree
from huggingface_hub import snapshot_download
from huggingface_hub.errors import HFValidationError, RepositoryNotFoundError
from transformers import AutoConfig, AutoModel, PretrainedConfig, PreTrainedModel
from transformers.feature_extraction_utils import BatchFeature

# Unified Action Head Import
from .action_head.flow_matching_action_head_MoSS import (
    FlowmatchingActionMoSSHead,
    FlowmatchingActionMoSSHeadConfig,
)
from .backbone import EagleBackbone
from .initialize_MoSS import force_reset_new_modalities_to_zero_MoSS, verify_zero_initialization_MoSS

# Weight Mapping & Initialization functions
from .weight_mapping import load_mapped_action_head_weights

BACKBONE_FEATURE_KEY = "backbone_features"
ACTION_KEY = "action_pred"
LOSS_KEY = "loss"
ERROR_MSG = "Error: unexpected input/output"
N_COLOR_CHANNELS = 3


# -----------------------------------------------------------------------------
# MoSS Config
# -----------------------------------------------------------------------------
@dataclass
class GR00T_N1_5_Config(PretrainedConfig):
    model_type = "gr00t_n1_5"
    backbone_cfg: dict = field(default=None, init=False, metadata={"help": "Backbone configuration."})
    action_head_cfg: dict = field(default=None, init=False, metadata={"help": "Action head configuration."})
    action_horizon: int = field(default=None, init=False, metadata={"help": "Action horizon."})
    action_dim: int = field(default=None, init=False, metadata={"help": "Action dimension."})
    compute_dtype: str = field(default="float32", metadata={"help": "Compute dtype."})
    prediction_mode: str = field(
        default="base", metadata={"help": "Mode: 'base', 'tactile', 'torque', 'tactile_torque', 'rlforce'"}
    )

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for key, value in kwargs.items():
            setattr(self, key, value)


# -----------------------------------------------------------------------------
# MoSS Model Class
# -----------------------------------------------------------------------------
class GR00T_N1_MoSS(PreTrainedModel):
    supports_gradient_checkpointing = True
    config_class = GR00T_N1_5_Config

    def __init__(
        self,
        config: GR00T_N1_5_Config,
        local_model_path: str = None,
    ):
        assert isinstance(config.backbone_cfg, dict)
        assert isinstance(config.action_head_cfg, dict)

        super().__init__(config)
        self.local_model_path = local_model_path
        self.prediction_mode = config.prediction_mode

        self.backbone = EagleBackbone(**config.backbone_cfg)

        print(f"[GR00T_MoSS] Initializing Unified Head in mode: {self.prediction_mode}")
        config.action_head_cfg["prediction_mode"] = self.prediction_mode

        ah_cfg = FlowmatchingActionMoSSHeadConfig(**config.action_head_cfg)
        self.action_head = FlowmatchingActionMoSSHead(ah_cfg)
        self.history_seq_len = ah_cfg.history_seq_len

        self.action_horizon = config.action_horizon
        self.action_dim = config.action_dim
        self.compute_dtype = config.compute_dtype

    def validate_inputs(self, inputs):
        # Common validations
        detected_error = False
        error_msg = ERROR_MSG

        if "action" in inputs:
            action = inputs["action"]
            if not (
                isinstance(action, torch.Tensor)
                and len(action.shape) == 3
                and action.shape[1] == self.action_horizon
                and action.shape[2] == self.action_dim
            ):
                error_msg += f"\nAction error: {action.shape if hasattr(action, 'shape') else type(action)}"
                detected_error = True

        if "video" in inputs:
            video = inputs["video"]
            if not (
                isinstance(video, np.ndarray)
                and video.dtype == np.uint8
                and len(video.shape) == 6
                and video.shape[3] == N_COLOR_CHANNELS
            ):
                error_msg += f"\nVideo error: {video.shape if hasattr(video, 'shape') else type(video)}"
                detected_error = True

        if "tactile" in self.prediction_mode and "tactile" in inputs:
            tactile = inputs["tactile"]
            if isinstance(tactile, (tuple, list)):
                tactile = tactile[0]
            if not (
                isinstance(tactile, (torch.Tensor, np.ndarray))
                and (tactile.shape[-1] == 30 or tactile.shape[-1] == 6)
            ):
                error_msg += f"\nTactile error: {tactile.shape if hasattr(tactile, 'shape') else type(tactile)}"
                detected_error = True

        if "torque" in self.prediction_mode and "torque" in inputs:
            torque = inputs["torque"]
            if not (
                isinstance(torque, (torch.Tensor, np.ndarray)) and (torque.shape[-1] == 6 or torque.shape[-1] == 7)
            ):
                error_msg += f"\nTorque error: {torque.shape if hasattr(torque, 'shape') else type(torque)}"
                detected_error = True

        if "rlforce" in self.prediction_mode and "rlforce" in inputs:
            rlforce = inputs["rlforce"]
            if not (isinstance(rlforce, torch.Tensor) and rlforce.shape[-1] == 6):
                error_msg += f"\nRLForce error: {rlforce.shape if hasattr(rlforce, 'shape') else type(rlforce)}"
                detected_error = True

        if detected_error:
            raise ValueError(error_msg)

    def validate_data(self, action_head_outputs, backbone_outputs, is_training):
        # (Validation logic kept identical)
        if not isinstance(backbone_outputs, BatchFeature) or BACKBONE_FEATURE_KEY not in backbone_outputs:
            raise ValueError(f"{ERROR_MSG}\nBackbone output invalid")

        has_loss = LOSS_KEY in action_head_outputs and is_training
        has_action = (
            ACTION_KEY in action_head_outputs
            and action_head_outputs[ACTION_KEY].shape[1] == self.action_horizon
            and action_head_outputs[ACTION_KEY].shape[2] == self.action_dim
        )

        if not isinstance(action_head_outputs, BatchFeature) or not (has_loss or has_action):
            raise ValueError(f"{ERROR_MSG}\nAction head output invalid")

    def _split_history_future(self, inputs, key, n_tokens_key, hist_len=16):
        """Helper to split modality into history and future."""
        data = inputs[key]
        mask = inputs[f"{key}_mask"]
        n_tokens = inputs[n_tokens_key]

        T = data.shape[1]
        assert T >= hist_len, f"{key} length {T} < hist_len {hist_len}"

        hist_data = data[:, :hist_len, ...]
        hist_mask = mask[:, :hist_len, ...]

        fut_data = data[:, hist_len:, ...]
        fut_mask = mask[:, hist_len:, ...]

        if torch.is_tensor(n_tokens) and n_tokens.ndim > 0:
            n_tokens_hist = torch.clamp(n_tokens, max=hist_len)
            n_tokens_fut = torch.clamp(n_tokens - hist_len, min=0)
        else:
            n_tokens_hist = hist_len
            n_tokens_fut = T - hist_len

        return (hist_data, hist_mask, n_tokens_hist), (fut_data, fut_mask, n_tokens_fut)

    def _split_modalities(self, inputs: dict):
        """Split every enabled sensory modality into its history and future parts."""
        hist_updates, fut_updates = {}, {}
        for name in self.action_head.modalities:
            hist_len = self.history_seq_len
            n_key = f"n_{name}_tokens"
            (h, h_mask, h_n), (f, f_mask, f_n) = self._split_history_future(inputs, name, n_key, hist_len=hist_len)
            hist_updates.update({name: h, f"{name}_mask": h_mask, n_key: h_n})
            fut_updates.update({name: f, f"{name}_mask": f_mask, n_key: f_n})
        return hist_updates, fut_updates

    def forward(self, inputs: dict) -> BatchFeature:
        hist_updates, fut_updates = self._split_modalities(inputs)
        inputs_hist = inputs.copy()
        inputs_hist.update(hist_updates)
        inputs_fut = inputs.copy()
        inputs_fut.update(fut_updates)

        # prepare_input returns (backbone, action, *enabled modalities)
        prepared_hist = self.prepare_input(inputs_hist)
        prepared_fut = self.prepare_input(inputs_fut)
        backbone_inputs, action_inputs = prepared_hist[:2]
        backbone_outputs = self.backbone(backbone_inputs)

        kwargs = {}
        for idx, name in enumerate(self.action_head.modalities, start=2):
            kwargs[f"{name}_history_input"] = prepared_hist[idx]
            kwargs[f"{name}_future_input"] = prepared_fut[idx]
        action_head_outputs = self.action_head(backbone_outputs, action_inputs, **kwargs)

        self.validate_data(action_head_outputs, backbone_outputs, is_training=True)
        return action_head_outputs

    def get_action(self, inputs: dict) -> BatchFeature:
        # The data transform emits history + future for every modality. Inference conditions
        # on the history only, exactly as forward() does.
        if self.action_head.modalities:
            hist_updates, _ = self._split_modalities(inputs)
            inputs = {**inputs, **hist_updates}

        prepared = self.prepare_input(inputs)
        backbone_inputs, action_inputs = prepared[:2]
        backbone_outputs = self.backbone(backbone_inputs)

        kwargs = {f"{name}_input": prepared[idx] for idx, name in enumerate(self.action_head.modalities, start=2)}
        action_head_outputs = self.action_head.get_action(backbone_outputs, action_inputs, **kwargs)

        self.validate_data(action_head_outputs, backbone_outputs, is_training=False)
        return action_head_outputs

    def prepare_input(self, inputs):
        self.validate_inputs(inputs)

        backbone_inputs = self.backbone.prepare_input(inputs)
        action_inputs = self.action_head.prepare_input(inputs)

        # Helper for device movement
        def to_device(x):
            if isinstance(x, torch.Tensor):
                if torch.is_floating_point(x):
                    return x.to(self.device, dtype=self.action_head.dtype)  # Use Model Dtype
                return x.to(self.device)
            if isinstance(x, np.ndarray):
                t = torch.from_numpy(x)
                if torch.is_floating_point(t):
                    return t.to(self.device, dtype=self.action_head.dtype)
                return t.to(self.device)
            if isinstance(x, (int, float, np.floating, np.integer)):
                t = torch.tensor(x)
                if torch.is_floating_point(t):
                    return t.to(self.device, dtype=self.action_head.dtype)
                return t.to(self.device)
            return x

        backbone_inputs = tree.map_structure(to_device, backbone_inputs)
        action_inputs = tree.map_structure(to_device, action_inputs)

        # Standardize Action Inputs Dimensions
        if isinstance(action_inputs, BatchFeature):
            if "state" in action_inputs:
                s = action_inputs["state"]
                if isinstance(s, torch.Tensor):
                    if s.dim() == 2:
                        s = s.unsqueeze(0)
                    elif s.dim() == 1:
                        s = s.unsqueeze(0).unsqueeze(0)
                    action_inputs["state"] = s

            if "state_mask" in action_inputs:
                m = action_inputs["state_mask"]
                if isinstance(m, torch.Tensor) and m.dim() == 2:
                    action_inputs["state_mask"] = m.unsqueeze(0)

            if "embodiment_id" in action_inputs:
                eid = action_inputs["embodiment_id"]
                if not isinstance(eid, torch.Tensor):
                    eid = torch.tensor(eid)
                if eid.dim() == 0:
                    eid = eid.unsqueeze(0)
                action_inputs["embodiment_id"] = eid.to(self.device, dtype=torch.long)

        # One entry per enabled modality, with its tensor moved to the device as float32
        results = [backbone_inputs, action_inputs]
        for name in self.action_head.modalities:
            modality_inputs = tree.map_structure(to_device, self.action_head.prepare_input(inputs))
            if name in modality_inputs:
                t = modality_inputs[name]
                if isinstance(t, (list, tuple)) and len(t) > 0:
                    t = t[0] if isinstance(t[0], torch.Tensor) else torch.tensor(t[0], dtype=torch.float32)
                    t = t.unsqueeze(0)
                elif isinstance(t, np.ndarray):
                    t = torch.from_numpy(t)
                if isinstance(t, torch.Tensor):
                    modality_inputs[name] = t.to(self.device, dtype=torch.float32)
            results.append(modality_inputs)

        return tuple(results)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str, **kwargs):
        # Extract training flags
        tune_visual = kwargs.pop("tune_visual", False)
        tune_llm = kwargs.pop("tune_llm", False)
        tune_projector = kwargs.pop("tune_projector", True)
        tune_diffusion_model = kwargs.pop("tune_diffusion_model", True)
        inference_mode = kwargs.pop("inference_mode", False)

        print(f"Loading pretrained dual brain from {pretrained_model_name_or_path}")

        try:
            local_model_path = snapshot_download(pretrained_model_name_or_path, repo_type="model")
        except (HFValidationError, RepositoryNotFoundError):
            print(f"Loading from local path: {pretrained_model_name_or_path}")
            local_model_path = pretrained_model_name_or_path

        # Super loads the model with the config
        pretrained_model, loading_info = super().from_pretrained(
            local_model_path, local_model_path=local_model_path, output_loading_info=True, **kwargs
        )

        # Mode-specific initialization
        mode = pretrained_model.prediction_mode
        print(f"Mode: {mode}")

        # The base GR00T checkpoint has no MoSS-specific action-head keys, so they show up
        # as missing: map the pretrained action expert into the action stream and
        # zero-initialize the new sensory streams. A MoSS checkpoint (e.g. a stage-1
        # checkpoint used to start stage 2) already contains them and is loaded as is.
        from_base_checkpoint = any(k.startswith("action_head.") for k in loading_info["missing_keys"])
        if not inference_mode and from_base_checkpoint:
            print("Loading mapped action head weights")
            load_mapped_action_head_weights(pretrained_model, local_model_path)
            if mode != "base":
                force_reset_new_modalities_to_zero_MoSS(pretrained_model)
                verify_zero_initialization_MoSS(pretrained_model)

        # Set Trainable Parameters
        pretrained_model.backbone.set_trainable_parameters(tune_visual=tune_visual, tune_llm=tune_llm)

        # Handle 'base' mode separately for set_trainable_parameters
        if mode == "base":
            pretrained_model.action_head.set_trainable_parameters_base(
                tune_projector=tune_projector, tune_diffusion_model=tune_diffusion_model
            )
        else:
            stage_name = "frozen" if inference_mode else "stage1_alignment"
            pretrained_model.action_head.set_trainable_parameters(
                training_stage=stage_name, tune_projector=tune_projector, tune_diffusion_model=tune_diffusion_model
            )

        return pretrained_model


# Register
AutoConfig.register("gr00t_n1_5", GR00T_N1_5_Config)
AutoModel.register(GR00T_N1_5_Config, GR00T_N1_MoSS)
