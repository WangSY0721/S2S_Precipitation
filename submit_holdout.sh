#!/bin/bash
#SBATCH --job-name=S2S_holdout
#SBATCH --output=slurm_s2s_holdout_%j.out
#SBATCH --error=slurm_s2s_holdout_%j.err
#SBATCH --partition=vip_gpu_scx7exf
#SBATCH --gpus=1
#SBATCH --time=12:00:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [ "$#" -ne 1 ] || ! [[ "$1" =~ ^[1-9][0-9]*$ ]]; then
    echo "Usage: sbatch submit_holdout.sh RUN_NUMBER"
    exit 2
fi

module load miniforge3/24.1 compilers/cuda/11.8 cudnn/8.4.0.27_cuda11.x
source activate torch118
python -u run_pipeline.py --stage infer --run "$1" --holdout-2022-2023
