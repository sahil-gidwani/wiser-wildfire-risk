#!/bin/bash
#SBATCH --job-name=wiser-data
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%j.out
# Convert the TFRecords, work out the input scaling and run the data checks.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source hprc/env.sh
python -m wiser.data
