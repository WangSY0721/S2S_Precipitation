#!/bin/bash
#SBATCH --job-name=S2S_model
#SBATCH --output=slurm_s2s_model_%j.out
#SBATCH --error=slurm_s2s_model_%j.err
#SBATCH --partition=vip_gpu_scx7exf
#SBATCH --gpus=2
#SBATCH --time=72:00:00

# Stage 1: checks, fresh training, and inference only.  Plotting is deliberately
# excluded so the resulting NetCDF can be reused by later plotting jobs.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [ ! -f run_pipeline.py ]; then
    echo "ERROR: submit from the project root"
    exit 2
fi

module load miniforge3/24.1 compilers/cuda/11.8 cudnn/8.4.0.27_cuda11.x
source activate torch118
python -u run_pipeline.py --stage model
