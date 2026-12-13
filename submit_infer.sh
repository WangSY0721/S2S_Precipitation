#!/bin/bash
#SBATCH --job-name=S2S_infer
#SBATCH --output=slurm_s2s_infer_%j.out
#SBATCH --error=slurm_s2s_infer_%j.err
#SBATCH --partition=vip_gpu_scx7exf
#SBATCH --gpus=1
#SBATCH --time=12:00:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [ ! -f run_pipeline.py ]; then
    echo "ERROR: submit from the project root"
    exit 2
fi
if [ "$#" -lt 1 ] || [ "$#" -gt 2 ] || ! [[ "$1" =~ ^[1-9][0-9]*$ ]] ||
   { [ "$#" -eq 2 ] && [ "$2" != "--postprocess-25mm" ]; }; then
    echo "Usage: sbatch submit_infer.sh RUN_NUMBER [--postprocess-25mm]"
    exit 2
fi
run="$1"
shift

module load miniforge3/24.1 compilers/cuda/11.8 cudnn/8.4.0.27_cuda11.x
source activate torch118
python -u run_pipeline.py --stage infer --run "$run" "$@"
