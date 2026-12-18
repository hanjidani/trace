#!/bin/bash
#SBATCH --job-name=trace_bench
#SBATCH --output=slurm_logs/trace_bench_%j.log
#SBATCH --error=slurm_logs/trace_bench_%j.log
#SBATCH --time=08:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8

set -euo pipefail


export CUDA_VISIBLE_DEVICES=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8

echo "=========================================="
echo "SLURM_JOB_ID = $SLURM_JOB_ID"
echo "SLURM_NODELIST = $SLURM_NODELIST"
echo "=========================================="
echo "--- TRACE BENCH ---"
echo "Job ID: $SLURM_JOB_ID"
echo "Running on: $(hostname)"
echo "Working Directory: $(pwd)"
echo "GPU: $CUDA_VISIBLE_DEVICES"
echo "-----------------------------"

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate newenv

PYTHON_EXEC=$(which python3)
echo "Using Python: $PYTHON_EXEC"

# Test GPU
$PYTHON_EXEC - <<'PY'
import torch
print("CUDA available:", torch.cuda.is_available())
print("Device count:", torch.cuda.device_count())
if torch.cuda.is_available():
    print("Device name:", torch.cuda.get_device_name(0))
PY

# Optional: install extra deps (idempotent)
pip install --no-input seaborn scipy pandas matplotlib PyYAML tqdm geomloss scikit-learn torch

mkdir -p slurm_logs
OUTROOT="trace_bench/reports/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUTROOT"

# Choose device automatically
if $PYTHON_EXEC - <<'PY'
import torch, sys
sys.exit(0 if torch.cuda.is_available() else 1)
PY
then
  DEVICE="cuda"
else
  DEVICE="cpu"
fi

echo "Using device: $DEVICE"

echo "Running Blobs-Shift..."
$PYTHON_EXEC -m trace_bench.run \
  --world blobs_shift \
  --grid trace_bench/configs/blobs.yaml \
  --use_sinkhorn --use_mmd \
  --q 0.90 \
  --sinkhorn_eps 0.05 \
  --iters 300 \
  --device "$DEVICE" \
  --output "$OUTROOT/blobs"

echo "Running Moons-Warp..."
$PYTHON_EXEC -m trace_bench.run \
  --world moons_warp \
  --grid trace_bench/configs/moons.yaml \
  --use_sinkhorn --use_mmd \
  --q 0.95 \
  --sinkhorn_eps 0.05 \
  --iters 300 \
  --device "$DEVICE" \
  --output "$OUTROOT/moons"

echo "--- TRACE Bench Finished ---"
echo "Reports saved under $OUTROOT"
