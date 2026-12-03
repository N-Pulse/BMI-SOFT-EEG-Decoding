#!/usr/bin/env bash
#SBATCH --job-name=eeg_cnn
#SBATCH --account=CHANGE_ME
#SBATCH --partition=CHANGE_ME
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/eeg_cnn/%x_%j.log
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=CHANGE_ME

# Generic SLURM + local entry point for naive EEG TCNN training on cached pruned data.
# For EPFL SCITAS cluster presets, see run_kuma.sh and run_lyra.sh.
#
# Environment toggles (all optional):
#   SKIP_PRUNE=1|0        default 1 (uses cached data/dataset/eeg_board_v1/)
#   SKIP_TRAIN=1|0        default 0
#   DATASET_ROOT          override --dataset-root (default: data/dataset/eeg_board_v1)
#   CACHE_DIR             override --cache-dir (e.g. /scratch/$USER/bmieeg_cache)
#   OUTPUT_DIR            override --output-dir (default: artifacts/cnn)
#   NUM_WORKERS           DataLoader workers (default: 4 under SLURM, 0 locally)
#   TRAIN_ARGS            extra flags forwarded to scripts.CNN.train
# Any positional arguments ("$@") are also forwarded directly to scripts.CNN.train.

set -euo pipefail

# 0. Locate the repo root; under sbatch $0 is a spooled copy, so use SLURM_SUBMIT_DIR.
if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
    BMIEEG_ROOT="${SLURM_SUBMIT_DIR}"
else
    BMIEEG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
fi
export BMIEEG_ROOT
# shellcheck disable=SC1091
source "${BMIEEG_ROOT}/cli/common/env.sh"

setup_env
log "job: ${SLURM_JOB_ID:-local} on $(hostname) (partition=${SLURM_JOB_PARTITION:-local})"
detect_device

# 1. Stage 1: Prune (skipped by default when cached pruned .fif data already exists)
if [[ "${SKIP_PRUNE:-1}" == "1" ]]; then
    skip_stage "prune" "SKIP_PRUNE=1 (using cached pruned dataset)"
else
    run_stage "prune" ${BMIEEG_PYTHON} scripts/01_prune_dataset/prune_eeg.py
fi

# 2. Stage 2: Train & evaluate naive TCNN on cached pruned dataset
if [[ "${SKIP_TRAIN:-0}" == "1" ]]; then
    skip_stage "train" "SKIP_TRAIN=1"
else
    default_workers=0
    if [[ -n "${SLURM_JOB_ID:-}" ]]; then
        default_workers=4
    fi
    num_workers="${NUM_WORKERS:-${default_workers}}"

    train_cmd=(
        ${BMIEEG_PYTHON} -m scripts.CNN.train
        --num-workers "${num_workers}"
    )
    if [[ -n "${DATASET_ROOT:-}" ]]; then
        train_cmd+=(--dataset-root "${DATASET_ROOT}")
    fi
    if [[ -n "${CACHE_DIR:-}" ]]; then
        train_cmd+=(--cache-dir "${CACHE_DIR}")
    fi
    if [[ -n "${OUTPUT_DIR:-}" ]]; then
        train_cmd+=(--output-dir "${OUTPUT_DIR}")
    fi
    if [[ -n "${TRAIN_ARGS:-}" ]]; then
        # shellcheck disable=SC2206
        extra_args=(${TRAIN_ARGS})
        train_cmd+=("${extra_args[@]}")
    fi
    if [[ $# -gt 0 ]]; then
        train_cmd+=("$@")
    fi

    run_stage "train" "${train_cmd[@]}"
fi

log "pipeline finished"
