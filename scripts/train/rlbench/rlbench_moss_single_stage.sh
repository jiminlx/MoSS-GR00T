#!/bin/bash
#SBATCH --nodes=1
#SBATCH --gpus=1
# MoSS (force stream) on RLBench, single-stage: 60k joint training, no stage 1.
#
# Run from the repository root:  bash scripts/train/rlbench/rlbench_moss_single_stage.sh   (or: sbatch scripts/train/rlbench/rlbench_moss_single_stage.sh)
# Paper recipe: AdamW (beta 0.95/0.999), lr 1e-4, weight decay 1e-5, cosine decay,
# 3,000 warmup steps, batch size 32, lambda_phy 0.1 (all are the script defaults).
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"

DATASET_PATH="${DATASET_PATH:?set DATASET_PATH to the RLBench LeRobot dataset}"
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_ROOT/checkpoints/rlbench/moss_rlforce_single_stage}"
EMBODIMENT_TAG="${EMBODIMENT_TAG:-oxe_droid}"

python "$PROJECT_ROOT/scripts/gr00t_finetune_MoSS.py" \
    --dataset-path "$DATASET_PATH" \
    --output-dir "$OUTPUT_DIR" \
    --embodiment-tag "$EMBODIMENT_TAG" \
    --base-model-path nvidia/GR00T-N1.5-3B \
    --video-backend torchvision_av \
    --batch-size 32 \
    --num-gpus 1 \
    --save-steps 20000 \
    --data-config rlbench_joint_position_abs_RLForce_prediction \
    --prediction-mode rlforce \
    --modality-cond-len 16 \
    --modality-fut-len 16 \
    --run-name rlbench_moss_rlforce_single_stage \
    --skip-stage1 \
    --stage2-step 60000
