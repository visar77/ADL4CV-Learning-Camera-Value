#!/usr/bin/env bash
#SBATCH --job-name=fastgs-sync
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=none
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
exec "${FASTGS_SYNC_PYTHON:-python3}" -B -u ObjaverseRenderer/sync_reconstruction.py "$@"
