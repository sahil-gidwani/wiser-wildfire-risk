#!/bin/bash
#SBATCH --job-name=wiser-eval
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --output=logs/%x-%j.out
# Experiments 2-4 and the figures (the random re-splits use all the cores), then the demo.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source hprc/env.sh
python -m wiser.evaluate
python -m wiser.demo
