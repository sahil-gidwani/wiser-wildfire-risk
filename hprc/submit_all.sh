#!/bin/bash
# Submit the whole pipeline, each step waiting for the one before it:
#   data -> (CPU models, GPU models) -> experiments, figures and demo.
# Skip steps whose outputs already exist with: SKIP_DATA=1 bash hprc/submit_all.sh
# Watch with `squeue -u $USER`; logs land in logs/.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
dep=""
if [ -z "${SKIP_DATA:-}" ]; then
    data=$(sbatch --parsable hprc/data.slurm)
    echo "data job $data"
    dep="--dependency=afterok:$data"
fi
cpu=$(sbatch --parsable $dep hprc/train_cpu.slurm)
gpu=$(sbatch --parsable $dep hprc/train_gpu.slurm)
echo "CPU models $cpu, GPU models $gpu"
eval=$(sbatch --parsable --dependency=afterok:$cpu:$gpu hprc/evaluate.slurm)
echo "experiments $eval"
