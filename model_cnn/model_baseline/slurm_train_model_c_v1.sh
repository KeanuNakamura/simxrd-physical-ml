#!/bin/bash
#SBATCH --job-name=XRD_Model_C
#SBATCH --partition=g2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --output=model_baseline/logs/model_c_%j.out
#SBATCH --error=model_baseline/logs/model_c_%j.err

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

PYTHON=/home3/cmi-lab/miniconda3/envs/pysimxrd/bin/python

echo "=== Model C Training Started ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Host: $(hostname)"
echo "Start: $(date)"

$PYTHON -u -m model_baseline.train_model_c_production_v1

echo "=== Model C Training Finished ==="
echo "End: $(date)"
