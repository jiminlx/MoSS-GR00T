# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Literal

import torch
import tyro
from transformers import TrainingArguments

from gr00t.data.dataset import LeRobotMixtureDataset, LeRobotSingleDataset
from gr00t.data.schema import EmbodimentTag
from gr00t.experiment.data_config import load_data_config
from gr00t.experiment.runner import TrainRunner
from gr00t.model.action_head.cross_attention_dit_MoSS import MODALITIES
from gr00t.model.gr00t_n1_MoSS import GR00T_N1_5_Config, GR00T_N1_MoSS
from gr00t.model.transforms import EMBODIMENT_TAG_MAPPING
from gr00t.utils.peft import get_lora_model


@dataclass
class ArgsConfig:
    # Dataset parameters
    dataset_path: List[str]
    """Path to the dataset directory or directories, we assume all datasets have the same data config"""

    output_dir: str = "/tmp/gr00t"
    """Directory to save model checkpoints."""

    data_config: str = "fourier_gr1_arms_only"
    """Data configuration to use for training."""

    # Training parameters
    batch_size: int = 32
    """Batch size per GPU for training."""

    num_gpus: int = 1
    """Number of GPUs to use for training."""

    save_steps: int = 1000
    """Number of steps between saving checkpoints."""

    # Model parameters
    base_model_path: str = "nvidia/GR00T-N1.5-3B"
    """Path or HuggingFace model ID for the base model."""

    tune_llm: bool = False
    """Whether to fine-tune the language model backbone."""

    tune_visual: bool = False
    """Whether to fine-tune the vision tower."""

    tune_projector: bool = True
    """Whether to fine-tune the projector."""

    tune_diffusion_model: bool = True
    """Whether to fine-tune the diffusion model."""

    stage2_resume: bool = False
    """Skip stage 1 and resume stage 2 from the latest checkpoint in <output_dir>/stage2_joint."""

    skip_stage1: bool = False
    """Skip stage 1 and train stage 2 only: single-stage training from the base model, or stage 2
    from a stage-1 checkpoint given as --base-model-path."""

    # Advanced training parameters
    learning_rate: float = 1e-4
    """Learning rate for training."""

    weight_decay: float = 1e-5
    """Weight decay for AdamW optimizer."""

    warmup_steps: int = 3000
    """Number of linear warmup steps (applied to each training stage's schedule)."""

    lora_rank: int = 0
    """Rank for the LORA model. If 0, no LORA will be used."""

    lora_alpha: int = 16
    """Alpha value for the LORA model."""

    lora_dropout: float = 0.1
    """Dropout rate for the LORA model."""

    lora_full_model: bool = False
    """Whether to use the full model for LORA. If False, only the action head will be trained."""

    dataloader_num_workers: int = 12
    """Number of workers for data loading per GPU."""

    gradient_accumulation_steps: int = 1
    """Gradient accumulation steps for training."""

    dataloader_prefetch_factor: int = 4
    """Prefetch factor for data loading."""

    report_to: Literal["wandb", "tensorboard", "azure_ml"] = "wandb"
    """Where to report training metrics."""

    run_name: str = None

    # Data loading parameters
    embodiment_tag: Literal[tuple(EMBODIMENT_TAG_MAPPING.keys())] = "oxe_droid"
    """Embodiment tag to use for training."""

    video_backend: Literal["torchcodec", "decord", "torchvision_av"] = "torchcodec"
    """Video backend to use for training."""

    # Mixture dataset parameters
    balance_dataset_weights: bool = True
    """Used in LeRobotMixtureDataset."""

    balance_trajectory_weights: bool = True
    """Used in LeRobotMixtureDataset."""

    # Sensory stream parameters
    tactile_loss_weight: float = 0.1
    """Weight of the tactile prediction loss in stage 2."""

    torque_loss_weight: float = 0.1
    """Weight of the torque prediction loss in stage 2."""

    rlforce_loss_weight: float = 0.1
    """Weight of the RLBench force prediction loss in stage 2."""

    stage1_step: int = 20000
    """Number of steps for stage 1 (sensory streams only; all steps of `base` mode)."""

    stage2_step: int = 40000
    """Number of steps for stage 2 (joint training)."""

    prediction_mode: Literal["base", "tactile", "torque", "tactile_torque", "rlforce"] = "base"
    """Sensory streams to add: `base` is plain GR00T fine-tuning."""

    modality_cond_len: int = 16
    """Number of history (conditioning) steps of each sensory stream."""

    modality_fut_len: int = 16
    """Number of future (prediction) steps of each sensory stream."""


#####################################################################################
# Training helpers
#####################################################################################
def make_training_args(config: ArgsConfig, output_dir: str, run_name: str, max_steps: int) -> TrainingArguments:
    """Both stages share the same recipe: AdamW, cosine schedule with linear warmup."""
    return TrainingArguments(
        output_dir=output_dir,
        run_name=f"{config.run_name}_{run_name}" if config.run_name else f"gr00t_{run_name}",
        max_steps=max_steps,
        learning_rate=config.learning_rate,
        warmup_steps=config.warmup_steps,
        lr_scheduler_type="cosine",
        per_device_train_batch_size=config.batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        dataloader_num_workers=config.dataloader_num_workers,
        dataloader_prefetch_factor=config.dataloader_prefetch_factor,
        dataloader_pin_memory=True,
        remove_unused_columns=False,  # keep the multi-modal input fields
        bf16=True,
        tf32=True,
        optim="adamw_torch",
        adam_beta1=0.95,
        adam_beta2=0.999,
        adam_epsilon=1e-8,
        weight_decay=config.weight_decay,
        save_strategy="steps",
        save_steps=config.save_steps,
        save_total_limit=2,
        logging_steps=10.0,
        report_to=config.report_to,
        overwrite_output_dir=True,
        ddp_find_unused_parameters=False,
        seed=42,
    )


def create_stage2_optimizer(model, lr, weight_decay):
    """AdamW over every trainable parameter, with one learning rate and weight decay."""
    params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW(params, lr=lr, betas=(0.95, 0.999), eps=1e-8, weight_decay=weight_decay)


#####################################################################################
# main training function
#####################################################################################


def main(config: ArgsConfig):
    """Main training function."""
    print(f"\n=== Running in Mode: {config.prediction_mode.upper()} ===\n")

    # ------------ step 1: load dataset ------------
    embodiment_tag = EmbodimentTag(config.embodiment_tag)

    # 1.1 modality configs and transforms
    data_config_cls = load_data_config(
        config.data_config,
        modality_cond_len=config.modality_cond_len,
        modality_fut_len=config.modality_fut_len,
    )
    modality_configs = data_config_cls.modality_config()
    transforms = data_config_cls.transform()

    # 1.2 data loader: we will use either single dataset or mixture dataset
    if len(config.dataset_path) == 1:
        train_dataset = LeRobotSingleDataset(
            dataset_path=config.dataset_path[0],
            modality_configs=modality_configs,
            transforms=transforms,
            embodiment_tag=embodiment_tag,
            video_backend=config.video_backend,
        )
    else:
        single_datasets = []
        for p in config.dataset_path:
            assert os.path.exists(p), f"Dataset path {p} does not exist"
            dataset = LeRobotSingleDataset(
                dataset_path=p,
                modality_configs=modality_configs,
                transforms=transforms,
                embodiment_tag=embodiment_tag,
                video_backend=config.video_backend,
            )
            single_datasets.append(dataset)

        train_dataset = LeRobotMixtureDataset(
            data_mixture=[(dataset, 1.0) for dataset in single_datasets],
            mode="train",
            balance_dataset_weights=config.balance_dataset_weights,
            balance_trajectory_weights=config.balance_trajectory_weights,
            seed=42,
            metadata_config={
                "percentile_mixing_method": "weighted_average",
            },
        )
        print(f"Loaded {len(single_datasets)} datasets, with {config.dataset_path} ")

    # ------------ step 2: load model ------------
    model_config = GR00T_N1_5_Config.from_pretrained(config.base_model_path)
    model_config.prediction_mode = config.prediction_mode
    model_config.compute_dtype = "bfloat16"

    if hasattr(model_config, "action_head_cfg"):
        for name in MODALITIES:
            model_config.action_head_cfg[f"{name}_loss_weight"] = getattr(config, f"{name}_loss_weight")

        model_config.action_head_cfg["history_seq_len"] = config.modality_cond_len
        model_config.action_head_cfg["future_seq_len"] = config.modality_fut_len

        if "diffusion_model_cfg" in model_config.action_head_cfg:
            model_config.action_head_cfg["diffusion_model_cfg"]["positional_embeddings"] = None

    model = GR00T_N1_MoSS.from_pretrained(
        pretrained_model_name_or_path=config.base_model_path,
        config=model_config,
        tune_llm=config.tune_llm,
        tune_visual=config.tune_visual,
        tune_projector=config.tune_projector,
        tune_diffusion_model=config.tune_diffusion_model,
    )

    model.compute_dtype = "bfloat16"

    if config.lora_rank > 0:
        model = get_lora_model(
            model,
            rank=config.lora_rank,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            action_head_only=not config.lora_full_model,
        )

    # =========================================================================
    # [STAGE 1] Alignment Training (Action Frozen)
    # =========================================================================
    run_stage1 = (not config.stage2_resume) and (not config.skip_stage1)

    if not run_stage1:
        if config.skip_stage1:
            print("Skipping Stage 1: skip_stage1=True")
        else:
            print("Skipping Stage 1: stage2_resume=True")
    else:
        print("\n" + "=" * 50)
        print(f"STARTING STAGE 1: ALIGNMENT (Action Stream Frozen) (Mode: {config.prediction_mode})")
        print("=" * 50)

        model.action_head.set_trainable_parameters(training_stage="stage1_alignment")

        if config.prediction_mode != "base":
            stage1_output_dir = os.path.join(config.output_dir, "stage1_alignment")
        else:  # base mode: no stage training
            stage1_output_dir = config.output_dir

        training_args_stage1 = make_training_args(config, stage1_output_dir, "stage1", config.stage1_step)

        trainer_stage1 = TrainRunner(
            train_dataset=train_dataset,
            model=model,
            training_args=training_args_stage1,
        )
        trainer_stage1.train()

        trainer_stage1.trainer.save_model(output_dir=stage1_output_dir, _internal_call=True)
        print("Stage 1 Training Completed & Saved.")

        if config.prediction_mode != "base":
            print("Cleaning up Stage 1 memory...")
            del trainer_stage1
            import gc

            gc.collect()
            torch.cuda.empty_cache()
            print("Memory cleaned.")

    # =========================================================================
    # [STAGE 2] Joint Fine-tuning (All Unfrozen)
    # Runs when: prediction_mode != "base"
    # =========================================================================
    run_stage2 = config.prediction_mode != "base"

    if run_stage2:
        print("\n" + "=" * 50)
        print(f"STARTING STAGE 2: JOINT FINE-TUNING (DiT Unfrozen) (Mode: {config.prediction_mode})")
        print("=" * 50)

        model.action_head.set_trainable_parameters(training_stage="stage2_joint")
        custom_optimizer = create_stage2_optimizer(model, config.learning_rate, config.weight_decay)

        stage2_output_dir = os.path.join(config.output_dir, "stage2_joint")
        training_args_stage2 = make_training_args(config, stage2_output_dir, "stage2", config.stage2_step)

        # Resume only when a stage-2 checkpoint already exists
        _has_stage2_ckpt = os.path.isdir(stage2_output_dir) and any(
            d.startswith("checkpoint-") for d in os.listdir(stage2_output_dir)
        )
        if not _has_stage2_ckpt:
            config.stage2_resume = False

        print(f"Resume: {config.stage2_resume}")

        trainer_stage2 = TrainRunner(
            train_dataset=train_dataset,
            model=model,
            training_args=training_args_stage2,
            optimizers=(custom_optimizer, None),
            resume_from_checkpoint=config.stage2_resume,
        )
        trainer_stage2.train()

        trainer_stage2.trainer.save_model(output_dir=stage2_output_dir, _internal_call=True)
        print("Stage 2 Training Completed.")

    else:
        print("Mode is 'base', skipping Stage 2 Joint Training.")


if __name__ == "__main__":
    # Parse arguments using tyro
    config = tyro.cli(ArgsConfig)

    # Print the tyro config
    print("\n" + "=" * 50)
    print("GR00T FINE-TUNING CONFIGURATION:")
    print("=" * 50)
    for key, value in vars(config).items():
        print(f"{key}: {value}")
    print("=" * 50 + "\n")

    available_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1

    assert config.num_gpus <= available_gpus, (
        f"Number of GPUs requested ({config.num_gpus}) is greater than the available GPUs ({available_gpus})"
    )
    assert config.num_gpus > 0, "Number of GPUs must be greater than 0"
    print(f"Using {config.num_gpus} GPUs")

    if config.num_gpus == 1:
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        main(config)
    else:
        if os.environ.get("IS_TORCHRUN", "0") == "1":
            main(config)
        else:
            script_path = Path(__file__).absolute()
            if "CUDA_VISIBLE_DEVICES" in os.environ:
                del os.environ["CUDA_VISIBLE_DEVICES"]

            raw_args_list = sys.argv[1:]
            cmd = [
                "torchrun",
                "--standalone",
                f"--nproc_per_node={config.num_gpus}",
                "--nnodes=1",
                str(script_path),
                *raw_args_list,
            ]

            print("Running torchrun command: ", cmd)
            env = os.environ.copy()
            env["IS_TORCHRUN"] = "1"
            sys.exit(subprocess.run(cmd, env=env).returncode)
