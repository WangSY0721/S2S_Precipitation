#!/bin/bash
#SBATCH --job-name=S2S_case_infer
#SBATCH --output=slurm_s2s_case_infer_%j.out
#SBATCH --error=slurm_s2s_case_infer_%j.err
#SBATCH --partition=vip_gpu_scx7exf
#SBATCH --gpus=1
#SBATCH --time=12:00:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [ ! -f infer_rainstorm_case.py ]; then
    echo "ERROR: submit from the project root"
    exit 2
fi
if [ "$#" -gt 1 ] || ! [[ "${1:-1}" =~ ^[1-9][0-9]*$ ]]; then
    echo "Usage: sbatch submit_rainstorm_case.sh [RUN_NUMBER]"
    exit 2
fi
export S2S_CASE_RUN_NUMBER="${1:-1}"
run_dir="results/$S2S_CASE_RUN_NUMBER"
for required in "$run_dir/models/best_candidate.pt" "$run_dir/models/normalization_params.npz"; do
    if [ ! -f "$required" ]; then
        echo "ERROR: missing training artifact: $required"
        exit 2
    fi
done

module load miniforge3/24.1 compilers/cuda/11.8 cudnn/8.4.0.27_cuda11.x
source activate torch118
python -c "import torch; assert torch.cuda.is_available(), 'CUDA is unavailable in the allocated GPU job'"
python -u infer_rainstorm_case.py
echo "[Complete] case inference: $run_dir/rainstorm_process/case_predictions_2023.nc"
echo "Next: python plot_rainstorm_process.py --run-dir $run_dir"
