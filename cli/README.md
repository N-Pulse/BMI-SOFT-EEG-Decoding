# cli

Batch pipelines that chain the entry scripts in `scripts/` into reproducible jobs. They mirror the EMG team's `cli/` layout and run both on EPFL SCITAS SLURM clusters (**Kuma** and **Lyra**) and locally with plain `bash`.

## Layout

```
cli/
├── common/
│   ├── env.sh                 shared helpers (repo root, env, headless cache dirs, device log, stage banners)
│   └── setup_scitas_venv.sh   one-time virtualenv installer for SCITAS Kuma/Lyra
├── eeg_cnn/
│   ├── run.sh                 generic SLURM + local pipeline (optional prune -> cached TCNN train/eval)
│   ├── run_kuma.sh            SCITAS Kuma preset (l40s / h100 / mig24gb)
│   └── run_lyra.sh            SCITAS Lyra preset (rtx6000 / b200)
└── README.md
```

## EEG CNN route

| Order | Stage | Script | Default | Toggle |
|---|---|---|---|---|
| 1 | prune | `scripts/01_prune_dataset/prune_eeg.py` | skipped (`SKIP_PRUNE=1`) | `SKIP_PRUNE=0` to run |
| 2 | train/evaluate | `python -m scripts.CNN.train` | enabled | `SKIP_TRAIN=1` to skip |

By default, training reads the latest timestamped export under `data/dataset/eeg_board_v1/` (`client/train_*`, `client/val_*`, `server/test_*`), extracts fixed 150 ms windows (`24` samples at `160 Hz`) from the `PHASE` channel (`5` = rest vs `3` = move), and writes a `.pt` tensor cache (`--cache-dir`) so subsequent runs load instantly without re-reading `.fif` files.

## One-time setup on SCITAS (Kuma or Lyra)

1. Connect to the cluster and clone/update the repo (prefer `/scratch/$USER` or your project directory for large datasets):
   ```bash
   ssh <gaspar>@kuma.hpc.epfl.ch   # or lyra.hpc.epfl.ch
   cd /scratch/$USER/BMI-SOFT-EEG-Decoding
   ```

2. Create the Python virtual environment with CUDA PyTorch and project dependencies:
   ```bash
   BMIEEG_VENV=$HOME/venvs/bmieeg bash cli/common/setup_scitas_venv.sh
   ```
   *(Override `TORCH_CUDA_INDEX` if you need a specific CUDA wheel version, or `SCITAS_MODULES="gcc python"` for site modules.)*

3. Copy your pruned dataset cache (`data/dataset/eeg_board_v1/`) from your machine to the cluster (if not running `SKIP_PRUNE=0` on the cluster):
   ```bash
   rsync -avP data/dataset/eeg_board_v1/ <gaspar>@kuma.hpc.epfl.ch:/scratch/<gaspar>/BMI-SOFT-EEG-Decoding/data/dataset/eeg_board_v1/
   ```

## Submit on SCITAS

Run from the repository root. Create `logs/eeg_cnn` first (SLURM does not create missing output directories), and pass your SCITAS `--account` and `--mail-user` on the command line (placeholders in `#SBATCH` keep personal info out of git):

### Kuma (`l40s`, `h100`, `mig24gb`)

```bash
mkdir -p logs/eeg_cnn
export BMIEEG_VENV=$HOME/venvs/bmieeg
sbatch --account=<account> --mail-user=<you@epfl.ch> cli/eeg_cnn/run_kuma.sh
```

Override partition or training flags directly:
```bash
sbatch --account=<account> --partition=h100 --mail-type=NONE \
    cli/eeg_cnn/run_kuma.sh --epochs 50 --batch-size 128 --window-size 24 --window-step 12
```

### Lyra (`rtx6000`, `b200`)

```bash
mkdir -p logs/eeg_cnn
export BMIEEG_VENV=$HOME/venvs/bmieeg
sbatch --account=<account> --mail-user=<you@epfl.ch> cli/eeg_cnn/run_lyra.sh
```

Override partition or run multiclass movement decoding (`STI 014`):
```bash
sbatch --account=<account> --partition=b200 --mail-type=NONE \
    cli/eeg_cnn/run_lyra.sh --task movement --epochs 50
```

### Monitoring and outputs

```bash
squeue -u $USER
tail -f logs/eeg_cnn/kuma_eeg_cnn_kuma_<jobid>.log
```

Artifacts are written to `artifacts/cnn/` (override with `--output-dir` or `OUTPUT_DIR`):
- `<model>_<task>_<N>users_<W>mswindow.pt` — CPU weights + channel/normalization/config metadata
- `<model>_<task>_<N>users_<W>mswindow_epochs<E>/` — `loss_curve.png`, `accuracy_curve.png`, `confusion_matrix.png`, `confusion_matrix.csv`, `metrics.json`

## Run locally

```bash
bash cli/eeg_cnn/run.sh --epochs 10
```

Or run the training module directly:
```bash
poetry run python -m scripts.CNN.train --epochs 10
```

## Useful environment overrides

| Variable | Effect |
|---|---|
| `BMIEEG_VENV` | Path to virtualenv to activate (otherwise `.venv/` or `poetry run python`) |
| `SKIP_PRUNE` | `1` (default) uses existing pruned `.fif` files; `0` runs `prune_eeg.py` first |
| `SKIP_TRAIN` | `1` skips training |
| `DATASET_ROOT` | Override `--dataset-root` (default `data/dataset/eeg_board_v1`) |
| `CACHE_DIR` | Override `--cache-dir` (on Kuma/Lyra defaults to `/scratch/$USER/bmieeg_cache` if `/scratch/$USER` exists) |
| `OUTPUT_DIR` | Override `--output-dir` (default `artifacts/cnn`) |
| `NUM_WORKERS` | Override DataLoader workers (default `4` under SLURM, `0` locally) |
| `TRAIN_ARGS` | Extra flags appended to `scripts.CNN.train` |
