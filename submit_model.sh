#!/bin/bash
#SBATCH --job-name=S2S_model
#SBATCH --output=slurm_s2s_model_%j.out
#SBATCH --error=slurm_s2s_model_%j.err
#SBATCH --partition=vip_gpu_scx7exf
#SBATCH --gpus=2
#SBATCH --time=72:00:00

# Fresh base training, frozen 30 mm head fitting and paired swap validation.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [ ! -f run_pipeline.py ]; then
    echo "ERROR: submit from the project root"
    exit 2
fi
if [ "$#" -gt 1 ] || { [ "$#" -eq 1 ] && ! [[ "$1" =~ ^[1-9][0-9]*$ ]]; }; then
    echo "Usage: sbatch submit_model.sh [RUN_NUMBER]"
    exit 2
fi

module load miniforge3/24.1 compilers/cuda/11.8 cudnn/8.4.0.27_cuda11.x
source activate torch118
if [ "$#" -eq 1 ]; then
    python -u run_pipeline.py --stage infer --run "$1" --daily-event-30mm --probability-swap-30mm
else
    python -u run_pipeline.py --stage model --daily-event-30mm --probability-swap-30mm
fi
