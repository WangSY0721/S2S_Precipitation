#!/bin/bash
#SBATCH --job-name=S2S_gridcell_shares
#SBATCH --output=slurm_s2s_gridcell_shares_%j.out
#SBATCH --error=slurm_s2s_gridcell_shares_%j.err
#SBATCH --partition=vip_gpu_scx7exf
#SBATCH --gpus=1
#SBATCH --time=72:00:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [ "$#" -lt 1 ] || [ "$#" -gt 2 ] || ! [[ "$1" =~ ^[1-9][0-9]*$ ]] ||
   ! [[ "${2:-1}" =~ ^[1-9][0-9]*$ ]]; then
    echo "Usage: sbatch submit_gridcell_shares.sh RUN_NUMBER [TEMPORAL_EXPERIMENT]"
    exit 2
fi

module load miniforge3/24.1 compilers/cuda/11.8 cudnn/8.4.0.27_cuda11.x
source activate torch118
python -u run_pipeline.py --stage infer --run "$1" --gridcell-shares --temporal-experiment "${2:-1}"
