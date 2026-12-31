#!/bin/bash
#SBATCH --nodes=1
#SBATCH --gpus=1
# MoSS on DROID (Franka), single-stage: 60k joint training, no stage 1.
#
# Run from the repository root:  bash scripts/train/droid/droid_moss_single_stage.sh   (or: sbatch scripts/train/droid/droid_moss_single_stage.sh)
# Paper recipe: AdamW (beta 0.95/0.999), lr 1e-4, weight decay 1e-5, cosine decay,
# 3,000 warmup steps, batch size 32, lambda_phy 0.1 (all are the script defaults).
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"

# MODALITY: tactile | torque | tactile_torque
MODALITY="${MODALITY:?set MODALITY to tactile, torque or tactile_torque}"
DATASET_PATH="${DATASET_PATH:?set DATASET_PATH to the DROID (Franka) LeRobot dataset}"
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_ROOT/checkpoints/droid/moss_single_stage_${MODALITY}}"
EMBODIMENT_TAG="${EMBODIMENT_TAG:-oxe_droid}"

case "$MODALITY" in
    tactile|torque) COND_LEN=16 ;;
    tactile_torque) COND_LEN=1 ;;
    *) echo "unknown MODALITY: $MODALITY" >&2; exit 1 ;;
esac

python "$PROJECT_ROOT/scripts/gr00t_finetune_MoSS.py" \
    --dataset-path "$DATASET_PATH" \
    --output-dir "$OUTPUT_DIR" \
    --embodiment-tag "$EMBODIMENT_TAG" \
    --base-model-path nvidia/GR00T-N1.5-3B \
    --video-backend torchvision_av \
    --batch-size 32 \
    --num-gpus 1 \
    --save-steps 20000 \
    --data-config "real_${MODALITY}_prediction_droid_joint" \
    --prediction-mode "$MODALITY" \
    --modality-cond-len "$COND_LEN" \
    --modality-fut-len 16 \
    --run-name "droid_moss_${MODALITY}_single_stage" \
    --skip-stage1 \
    --stage2-step 60000
