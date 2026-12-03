#!/usr/bin/env bash
# Shared helpers for batch pipelines (local and EPFL SCITAS Kuma/Lyra).
# Source it, do not execute it:
#   source "${BMIEEG_ROOT}/cli/common/env.sh"
#
# Environment variables (all optional):
#   BMIEEG_ROOT          repo root override (default: resolved from this file)
#   BMIEEG_VENV          path to a virtualenv to activate instead of poetry
#   SCITAS_MODULES       space-separated modules to load when `module` exists
#                        (e.g. "gcc python")
#   BMIEEG_CACHE_HOME    writable temp/cache dir for MNE and Matplotlib on compute nodes
#
# After setup_env, BMIEEG_PYTHON holds the command prefix to run python.

# 1. Repo root
_COMMON_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BMIEEG_ROOT="${BMIEEG_ROOT:-$(cd "${_COMMON_DIR}/../.." && pwd)}"
export BMIEEG_ROOT

# 2. Logging and stage banners
log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*"; }

# run_stage <name> <command...>: banner, run, report elapsed time.
# A failing command aborts the caller because of `set -e`.
run_stage() {
    local name="$1"
    shift
    local start=$SECONDS
    printf '\n========== STAGE: %s ==========\n' "${name}"
    log "start: $*"
    "$@"
    log "done: ${name} ($((SECONDS - start))s)"
}

skip_stage() {
    printf '\n========== STAGE: %s (skipped: %s) ==========\n' "$1" "$2"
}

# 3. Environment
setup_env() {
    cd "${BMIEEG_ROOT}"

    # Optional SCITAS module loading (never fails if `module` is not installed locally).
    if [[ -n "${SCITAS_MODULES:-}" ]] && type module >/dev/null 2>&1; then
        log "loading modules: ${SCITAS_MODULES}"
        # shellcheck disable=SC2086
        module load ${SCITAS_MODULES}
    fi

    # Select Python environment: explicit BMIEEG_VENV -> local .venv -> poetry -> python3.
    if [[ -n "${BMIEEG_VENV:-}" ]]; then
        # shellcheck disable=SC1091
        source "${BMIEEG_VENV}/bin/activate"
        BMIEEG_PYTHON="python"
    elif [[ -f "${BMIEEG_ROOT}/.venv/bin/activate" ]]; then
        # shellcheck disable=SC1091
        source "${BMIEEG_ROOT}/.venv/bin/activate"
        BMIEEG_PYTHON="python"
    elif command -v poetry >/dev/null 2>&1; then
        BMIEEG_PYTHON="poetry run python"
    elif command -v python3 >/dev/null 2>&1; then
        BMIEEG_PYTHON="python3"
    else
        log "ERROR: BMIEEG_VENV is unset and neither poetry nor python3 is on PATH"
        return 1
    fi
    export BMIEEG_PYTHON

    # Ensure `src/bmieeg` is importable even without editable install.
    export PYTHONPATH="${BMIEEG_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

    # Headless & cluster-safe runtime defaults (prevents Matplotlib display errors
    # and MNE lock/permission issues on shared home filesystems).
    export PYTHONUNBUFFERED=1
    export MPLBACKEND="Agg"
    local runtime_cache="${BMIEEG_CACHE_HOME:-${SLURM_TMPDIR:-/tmp}/${USER:-bmieeg}_bmieeg_cache}"
    mkdir -p "${runtime_cache}/mne" "${runtime_cache}/matplotlib"
    export _MNE_FAKE_HOME_DIR="${runtime_cache}/mne"
    export MPLCONFIGDIR="${runtime_cache}/matplotlib"

    # Match BLAS/OpenMP threads to SLURM CPU allocation when available.
    local threads="${SLURM_CPUS_PER_TASK:-4}"
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${threads}}"
    export MKL_NUM_THREADS="${MKL_NUM_THREADS:-${threads}}"
    export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-${threads}}"

    log "python: ${BMIEEG_PYTHON} ($(${BMIEEG_PYTHON} --version 2>&1))"
}

# 4. Device detection (informational, never fails)
detect_device() {
    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
        log "device: GPU ($(nvidia-smi -L | head -n1))"
        log "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
    elif [[ -n "${CUDA_VISIBLE_DEVICES:-}" && "${CUDA_VISIBLE_DEVICES}" != "-1" ]]; then
        log "device: GPU requested (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}), nvidia-smi unavailable"
    else
        log "device: CPU only"
    fi
}
