#!/usr/bin/env bash
# One-time virtual environment setup for EPFL SCITAS clusters (Kuma / Lyra).
#
# Usage (from repository root on kuma.hpc.epfl.ch or lyra.hpc.epfl.ch):
#   bash cli/common/setup_scitas_venv.sh
#
# Optional overrides:
#   BMIEEG_VENV=/scratch/$USER/venvs/bmieeg   target virtualenv path
#   SCITAS_MODULES="gcc python"               modules to load before creating venv
#   TORCH_CUDA_INDEX=https://download.pytorch.org/whl/cu128
#                                             PyTorch wheel index (cu128 works on
#                                             Lyra RTX PRO 6000 / B200 and Kuma H100 / L40s;
#                                             use "cpu" for a CPU-only install)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENV_PATH="${BMIEEG_VENV:-${HOME}/venvs/bmieeg}"
MODULES="${SCITAS_MODULES:-gcc python}"
TORCH_INDEX="${TORCH_CUDA_INDEX:-https://download.pytorch.org/whl/cu128}"

if type module >/dev/null 2>&1; then
    echo "Loading SCITAS modules: ${MODULES}"
    module purge || true
    # shellcheck disable=SC2086
    module load ${MODULES}
fi

echo "Creating virtualenv at: ${VENV_PATH}"
python3 -m venv "${VENV_PATH}"
# shellcheck disable=SC1091
source "${VENV_PATH}/bin/activate"

python -m pip install --upgrade pip wheel setuptools

if [[ "${TORCH_INDEX}" == "cpu" ]]; then
    python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
else
    python -m pip install torch --index-url "${TORCH_INDEX}"
fi

# Install runtime dependencies needed by prune + CNN training/evaluation.
python -m pip install \
    numpy \
    scipy \
    pandas \
    scikit-learn \
    matplotlib \
    mne \
    pyyaml \
    pyxdf \
    tqdm \
    requests \
    python-dotenv \
    pyedflib \
    joblib \
    pytest

# Install bmieeg in editable mode without overwriting the CUDA PyTorch wheel.
python -m pip install --no-deps -e "${REPO_ROOT}"

echo ""
echo "Verifying installation..."
python -c "import torch, mne, sklearn, matplotlib, yaml, bmieeg; print('PyTorch:', torch.__version__, '| CUDA built:', torch.version.cuda)"
echo ""
echo "Done! Export this before submitting jobs:"
echo "  export BMIEEG_VENV=${VENV_PATH}"
