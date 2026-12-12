#!/bin/bash
#SBATCH --job-name=S2S_plot
#SBATCH --output=slurm_s2s_plot_%j.out
#SBATCH --error=slurm_s2s_plot_%j.err
#SBATCH --partition=vip_gpu_scx7exf
# This cluster requires every job in vip_gpu_scx7exf to request 1--4 GPUs,
# even though the plotting program itself does not use CUDA.
#SBATCH --gpus=1
#SBATCH --time=04:00:00

# Stage 2: read an existing prediction NetCDF and regenerate all figures.
# No checkpoint is loaded and neither training nor inference is executed.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [ ! -f run_pipeline.py ] || [ ! -f plot_lead_adaptive_spatial.py ]; then
    echo "ERROR: submit from the project root"
    exit 2
fi
if [ "$#" -lt 1 ] || [ "$#" -gt 2 ] || ! [[ "$1" =~ ^[1-9][0-9]*$ ]]; then
    echo "Usage: sbatch submit_plot.sh RUN_NUMBER [CASE_INDEX]"
    exit 2
fi
if [ "$#" -eq 2 ] && ! [[ "$2" =~ ^[0-9]+$ ]]; then
    echo "ERROR: CASE_INDEX must be a non-negative integer"
    exit 2
fi

nc_file="results/$1/predictions/global_corrected.nc"
if [ ! -f "$nc_file" ]; then
    echo "ERROR: prediction file not found: $nc_file"
    exit 2
fi

module load miniforge3/24.1
source activate torch118
python -u run_pipeline.py --stage plot --run "$1"

spatial_command=(python -u plot_lead_adaptive_spatial.py "$nc_file"
                 --output-dir "results/$1/plots/spatial_distributions")
if [ "$#" -eq 2 ]; then
    spatial_command+=(--case-index "$2")
fi
"${spatial_command[@]}"
echo "[Complete] plot job for run $1"
