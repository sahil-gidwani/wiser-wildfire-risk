#!/bin/bash
#SBATCH --job-name=wiser-gpu
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --array=0-5
#SBATCH --output=logs/%x-%A_%a.out
# Three seeds each of the Tiny U-Net and the fire-only U-Net, one per array task.
# If the A100 queue is long, `--gres=gpu:t4:1` also works: the network is small.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source hprc/env.sh
RUNS=("unet 0" "unet 1" "unet 2" "unet_fire 0" "unet_fire 1" "unet_fire 2")
read -r MODEL SEED <<< "${RUNS[$SLURM_ARRAY_TASK_ID]}"
echo "model $MODEL, seed $SEED"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -m wiser.train --model "$MODEL" --seed "$SEED"
