import glob
import os

import torch
from safetensors.torch import load_file

from .action_head.cross_attention_dit_MoSS import MODALITIES


def load_mapped_action_head_weights(model, model_path_or_dict):
    """
    Load the pretrained GR00T action-head weights into the action stream of the MoSS DiT.
    Handles the key layout of both base mode and joint (multi-stream) mode.
    """
    print(f"Starting to load and map Action Head weights from: {model_path_or_dict}")

    # Base mode keeps the original key layout; joint mode nests blocks under `block_action`
    is_base_mode = getattr(model, "prediction_mode", "base") == "base"
    mode_str = "Base Mode (Direct Mapping)" if is_base_mode else "Joint Mode (Wrapper Mapping)"
    print(f" Detected Model Mode: {model.prediction_mode} -> Strategy: {mode_str}")

    # -------------------------------------------------------------------------
    # 1. Load checkpoint files
    # -------------------------------------------------------------------------
    pretrained_state_dict = {}

    if isinstance(model_path_or_dict, str):
        path = model_path_or_dict
        if os.path.isdir(path):
            print(f"Scanning weights in folder: {path}")
            files = sorted(glob.glob(os.path.join(path, "model-*.safetensors")))
            if not files:
                files = sorted(glob.glob(os.path.join(path, "pytorch_model*.bin")))

            if len(files) > 0:
                for file_path in files:
                    if file_path.endswith(".safetensors"):
                        pretrained_state_dict.update(load_file(file_path))
                    else:
                        pretrained_state_dict.update(torch.load(file_path, map_location="cpu"))
            else:
                single_safe = os.path.join(path, "model.safetensors")
                single_bin = os.path.join(path, "pytorch_model.bin")
                if os.path.exists(single_safe):
                    pretrained_state_dict.update(load_file(single_safe))
                elif os.path.exists(single_bin):
                    pretrained_state_dict.update(torch.load(single_bin, map_location="cpu"))
                else:
                    print(f"No weight files found in {path}")
                    return

        elif os.path.isfile(path):
            pretrained_state_dict = (
                load_file(path) if path.endswith(".safetensors") else torch.load(path, map_location="cpu")
            )

    elif isinstance(model_path_or_dict, dict):
        pretrained_state_dict = model_path_or_dict

    if not pretrained_state_dict:
        print("Pretrained state dict is empty. Skipping custom loading.")
        return

    # -------------------------------------------------------------------------
    # 2. Map keys to the MoSS DiT layout
    # -------------------------------------------------------------------------
    model_state_dict = model.state_dict()
    mapped_state_dict = {}
    loaded_keys = set()

    # Only action-head keys are remapped
    prefix = "action_head."

    for key, value in pretrained_state_dict.items():
        if not key.startswith(prefix):
            continue

        inner_key = key[len(prefix) :]  # "model.transformer_blocks..."
        new_key = None

        # === [Case 1] Timestep encoder ===
        # MoSSDiT always names it action_timestep_encoder
        if "model.timestep_encoder" in inner_key:
            new_key = key.replace("model.timestep_encoder", "model.action_timestep_encoder")

        # === [Case 2] Transformer blocks ===
        elif "model.transformer_blocks." in inner_key:
            if is_base_mode:
                # Base mode: transformer_blocks.0.attn1... (same as the pretrained layout)
                new_key = prefix + inner_key
            else:
                # Joint mode: transformer_blocks.0.block_action.attn1...
                parts = inner_key.split(".")
                try:
                    block_idx = parts.index("transformer_blocks")
                    # insert 'block_action' after the layer index
                    new_parts = parts[: block_idx + 2] + ["block_action"] + parts[block_idx + 2 :]
                    new_inner_key = ".".join(new_parts)
                    new_key = prefix + new_inner_key
                except (ValueError, IndexError):
                    pass

        # === [Case 3] Output layers ===
        elif "model.norm_out" in inner_key:
            new_key = key.replace("model.norm_out", "model.norm_out_action")
        elif "model.proj_out_1" in inner_key:
            new_key = key.replace("model.proj_out_1", "model.proj_out_1_action")
        elif "model.proj_out_2" in inner_key:
            new_key = key.replace("model.proj_out_2", "model.proj_out_2_action")

        # === [Case 4] Everything else ===
        else:
            new_key = key

        # === Keep only keys that exist with a matching shape ===
        if new_key and new_key in model_state_dict:
            if value.shape == model_state_dict[new_key].shape:
                mapped_state_dict[new_key] = value
                loaded_keys.add(new_key)
            else:
                print(f"Shape mismatch for {new_key}: Src {value.shape} vs Dest {model_state_dict[new_key].shape}")

    # -------------------------------------------------------------------------
    # 3. Load into the model
    # -------------------------------------------------------------------------
    model.load_state_dict(mapped_state_dict, strict=False)
    print(
        f"Successfully mapped and loaded {len(loaded_keys)} keys into Action Branch ({model.prediction_mode} mode)."
    )

    # -------------------------------------------------------------------------
    # 4. Integrity Check
    # -------------------------------------------------------------------------
    print("\nVerifying Action Branch Integrity...")

    missing_action_params = []

    for current_key in model_state_dict.keys():
        key_wo_prefix = current_key[len(prefix) :] if current_key.startswith(prefix) else current_key
        is_action_related = (
            ("action" in key_wo_prefix) or ("state_encoder" in current_key) or current_key.startswith(prefix)
        )

        is_sensory = any(name in current_key for name in MODALITIES)
        if is_action_related and not is_sensory:
            if current_key not in loaded_keys:
                missing_action_params.append(current_key)

    if len(missing_action_params) > 0:
        print(f"WARNING: Found {len(missing_action_params)} Action-related parameters that were NOT loaded!")
        for i, k in enumerate(missing_action_params):
            if i < 5:
                print(f"    - {k}")
            else:
                print(f"    - ... and {len(missing_action_params) - 5} more.")
                break
    else:
        print("Perfect! All detected action-related parameters have been successfully loaded.")
