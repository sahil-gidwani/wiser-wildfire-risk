#!/bin/bash
#SBATCH --job-name=wiser-cpu
#SBATCH --time=03:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --array=0-5
#SBATCH --output=logs/%x-%A_%a.out
# The baselines (no training) and three seeds of the gradient-boosted trees, one per array task.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source hprc/env.sh
RUNS=("persistence 0" "buffer_window 0" "buffer_tile 0" "trees 0" "trees 1" "trees 2")
read -r MODEL SEED <<< "${RUNS[$SLURM_ARRAY_TASK_ID]}"
echo "model $MODEL, seed $SEED"
python -m wiser.train --model "$MODEL" --seed "$SEED"
