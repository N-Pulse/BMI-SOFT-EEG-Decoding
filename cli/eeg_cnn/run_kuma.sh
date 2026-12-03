#!/usr/bin/env bash
#SBATCH --job-name=eeg_cnn_kuma
#SBATCH --account=CHANGE_ME
#SBATCH --partition=l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/eeg_cnn/kuma_%x_%j.log
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=CHANGE_ME

# EPFL SCITAS Kuma preset (default partition: l40s; alternatives: h100, mig24gb).
# Submit from the repository root:
#   mkdir -p logs/eeg_cnn
#   BMIEEG_VENV=$HOME/venvs/bmieeg sbatch --account=<account> --mail-user=<you@epfl.ch> cli/eeg_cnn/run_kuma.sh
#
# Override partition or training flags on the command line:
#   sbatch --account=<account> --partition=h100 cli/eeg_cnn/run_kuma.sh --epochs 50 --batch-size 128

set -euo pipefail

export SCITAS_MODULES="${SCITAS_MODULES:-gcc python}"

if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
    BMIEEG_ROOT="${SLURM_SUBMIT_DIR}"
else
    BMIEEG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
fi
export BMIEEG_ROOT

# Default cache directory on Kuma fast scratch when available.
if [[ -z "${CACHE_DIR:-}" && -d "/scratch/${USER:-}" ]]; then
    export CACHE_DIR="/scratch/${USER}/bmieeg_cache"
fi

exec bash "${BMIEEG_ROOT}/cli/eeg_cnn/run.sh" "$@"
