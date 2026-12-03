"""Train the naive TCNN on cached datasets exported by the EEG prune module.

Mirrors the EMG decoding team's ``scripts/cnn/train.py`` design: the complete
default experiment is declared in ``DEFAULT_CONFIG`` below, and common settings
can be overridden via CLI flags (locally or inside a SCITAS SLURM job).

Run from the repository root:
    poetry run python -m scripts.CNN.train
"""

from __future__ import annotations

import argparse
import math
import random
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from pprint import pformat
from typing import Any

import numpy as np
import torch
from torch import nn

if __package__:  # ``python -m scripts.CNN.train``
    from .dataset import (
        BOARD_CHANNELS,
        PrunedEEGDatasetConfig,
        WindowConfig,
        build_pruned_eeg_datasets,
    )
    from .evaluation_cnn import compute_test_metrics, save_results
    from .training import (
        TCNNConfig,
        TrainingConfig,
        build_data_loaders,
        build_tcnn,
        evaluate,
        fit,
        save_checkpoint,
    )
else:  # Direct ``python scripts/CNN/train.py`` execution.
    from dataset import (
        BOARD_CHANNELS,
        PrunedEEGDatasetConfig,
        WindowConfig,
        build_pruned_eeg_datasets,
    )
    from evaluation_cnn import compute_test_metrics, save_results
    from training import (
        TCNNConfig,
        TrainingConfig,
        build_data_loaders,
        build_tcnn,
        evaluate,
        fit,
        save_checkpoint,
    )

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """Every parameter needed to reproduce one TCNN training run."""

    data: PrunedEEGDatasetConfig
    model: TCNNConfig
    training: TrainingConfig
    random_seed: int = 42
    device: str = "auto"
    model_name: str = "EEG_TCNN_v1"
    output_directory: Path = REPOSITORY_ROOT / "artifacts/cnn"

    def __post_init__(self) -> None:
        if self.random_seed < 0:
            raise ValueError("random_seed cannot be negative")
        if not self.model_name or not all(
            character.isalnum() or character in "-_" for character in self.model_name
        ):
            raise ValueError(
                "model_name may contain only letters, numbers, '-' and '_'"
            )
        if self.model.n_channels != len(self.data.channels):
            raise ValueError(
                f"model.n_channels ({self.model.n_channels}) must match "
                f"len(data.channels) ({len(self.data.channels)})"
            )


# Edit this single object to define a different experiment. Common settings can
# also be overridden from the command line (e.g. from cli/eeg_cnn/run.sh).
DEFAULT_CONFIG = ExperimentConfig(
    random_seed=42,
    device="auto",  # "auto", "cpu", "cuda", or "mps"
    model_name="EEG_TCNN_v1",
    output_directory=REPOSITORY_ROOT / "artifacts/cnn",
    data=PrunedEEGDatasetConfig(
        root=REPOSITORY_ROOT / "data/dataset/eeg_board_v1",
        run_timestamp=None,  # None -> automatically select latest prune export
        cache_dir=None,  # None -> <root>/.cache
        use_cache=True,
        rebuild_cache=False,
        task="intention",  # "intention" (rest vs move) or "movement" (STI 014)
        rest_phases=(5,),  # 5 = iti
        move_phases=(3,),  # 3 = move
        channels=BOARD_CHANNELS,
        adc_bits=24,
        normalization="zscore",  # "zscore", "adc", or "none"
        windows=WindowConfig(
            size_samples=24,  # 150 ms at 160 Hz (locked raw baseline)
            step_samples=12,  # 50% overlap (75 ms hop)
            max_per_trial=None,
        ),
        protocol_config_path=REPOSITORY_ROOT / "configs/prune/eeg_board_v1.yaml",
    ),
    model=TCNNConfig(
        n_channels=len(BOARD_CHANNELS),
        time_kernel=5,
        pool_stride=1,
        n_filters=(32, 32, 64, 64),
    ),
    training=TrainingConfig(
        epochs=30,
        batch_size=64,
        learning_rate=1e-3,
        weight_decay=0.0,
        adam_betas=(0.9, 0.999),
        adam_epsilon=1e-8,
        label_smoothing=0.0,
        num_workers=0,
        pin_memory=True,
    ),
)


def run_experiment(config: ExperimentConfig) -> Path:
    """Train, evaluate, and export one configured EEG TCNN experiment."""

    print_experiment(config)
    seed_everything(config.random_seed)
    device = resolve_device(config.device)
    print(f"Device: {device}", flush=True)

    # 1. Pruned .fif loading -> channel alignment -> windowing -> disk cache.
    datasets = build_pruned_eeg_datasets(config.data)
    print("Dataset sizes:", datasets.sizes, flush=True)
    print(
        f"Classes ({len(datasets.class_labels)}): {datasets.class_labels} | "
        f"Rate: {datasets.sampling_rate_hz:g} Hz | "
        f"Subjects: {datasets.participant_count}",
        flush=True,
    )

    # 2. Batching (only the training loader is shuffled).
    loaders = build_data_loaders(
        datasets.train,
        datasets.validation,
        datasets.test,
        config.training,
        random_seed=config.random_seed,
        device=device,
    )

    # 3. Model, optimizer, and objective construction.
    model = build_tcnn(config.model, n_classes=len(datasets.class_labels)).to(device)
    n_params = sum(param.numel() for param in model.parameters())
    print(f"Model: TCNN ({n_params:,} parameters)", flush=True)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
        betas=config.training.adam_betas,
        eps=config.training.adam_epsilon,
    )
    loss_fn = nn.CrossEntropyLoss(label_smoothing=config.training.label_smoothing)

    # 4. Optimization with validation after each epoch.
    history = fit(model, loaders, optimizer, loss_fn, config.training, device)

    # 5. One final evaluation on the held-out server/test split.
    test_metrics = evaluate(model, loaders.test, loss_fn, device)
    print(
        f"test loss {test_metrics.loss:.3f} acc {test_metrics.accuracy:.3f}",
        flush=True,
    )

    # 5b. Per-class test metrics, Cohen's kappa, plots, and saved CSV/JSON results.
    evaluation = compute_test_metrics(
        model, loaders.test, device, datasets.class_labels
    )
    print(
        f"test balanced acc {evaluation.balanced_accuracy:.3f} | "
        f"macro F1 {evaluation.macro_f1:.3f} | "
        f"kappa {evaluation.cohen_kappa:.3f}",
        flush=True,
    )

    run_dir = results_directory(config, datasets.participant_count, datasets.sampling_rate_hz)
    save_results(evaluation, history, run_dir)
    print(f"Evaluation artifacts saved: {run_dir}", flush=True)

    # 6. Export CPU weights and full metadata needed to reproduce/deploy the model.
    destination = checkpoint_path(
        config, datasets.participant_count, datasets.sampling_rate_hz
    )
    save_checkpoint(
        model,
        destination,
        {
            "format_version": 1,
            "architecture": "TCNN",
            "model_config": asdict(config.model),
            "class_labels": datasets.class_labels,
            "channel_names": datasets.channel_names,
            "task": config.data.task,
            "normalization": config.data.normalization,
            "normalization_stats": datasets.normalization_stats,
            "prune_run_timestamp": datasets.run_timestamp,
            "input": {
                "shape": (
                    "batch",
                    config.model.n_channels,
                    config.data.windows.size_samples,
                ),
                "dtype": "float32",
                "sampling_rate_hz": datasets.sampling_rate_hz,
            },
            "participant_count": datasets.participant_count,
            "split_sizes": datasets.sizes,
            "test_metrics": {
                **asdict(test_metrics),
                "balanced_accuracy": evaluation.balanced_accuracy,
                "macro_f1": evaluation.macro_f1,
                "cohen_kappa": evaluation.cohen_kappa,
            },
            "experiment_config": _printable(asdict(config)),
        },
    )
    print(f"Model exported: {destination}", flush=True)
    return destination


def parse_config(argv: list[str] | None = None) -> ExperimentConfig:
    """Apply common CLI overrides to ``DEFAULT_CONFIG``."""

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_CONFIG.data.root,
        help="Pruned dataset directory containing client/ and server/",
    )
    parser.add_argument(
        "--run-timestamp",
        default=DEFAULT_CONFIG.data.run_timestamp,
        help="Specific prune export timestamp (default: latest)",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CONFIG.data.cache_dir,
        help="Directory for cached windowed .pt tensors (default: <dataset-root>/.cache)",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable reading and writing the windowed tensor cache",
    )
    parser.add_argument(
        "--rebuild-cache",
        action="store_true",
        help="Ignore any existing tensor cache and regenerate it",
    )
    parser.add_argument(
        "--task",
        choices=("intention", "movement"),
        default=DEFAULT_CONFIG.data.task,
        help="Decoding task: binary rest-vs-move (intention) or multiclass STI 014 (movement)",
    )
    parser.add_argument(
        "--rest-phases",
        type=int_tuple,
        default=DEFAULT_CONFIG.data.rest_phases,
        help="Comma-separated PHASE codes treated as rest (e.g. '5' or '2,5')",
    )
    parser.add_argument(
        "--move-phases",
        type=int_tuple,
        default=DEFAULT_CONFIG.data.move_phases,
        help="Comma-separated PHASE codes treated as movement (e.g. '3')",
    )
    parser.add_argument(
        "--normalization",
        choices=("zscore", "adc", "none"),
        default=DEFAULT_CONFIG.data.normalization,
        help="Input scaling applied after channel alignment",
    )
    parser.add_argument(
        "--window-size",
        type=positive_int,
        default=DEFAULT_CONFIG.data.windows.size_samples,
        help="Window length in samples (24 = 150 ms at 160 Hz)",
    )
    parser.add_argument(
        "--window-step",
        type=positive_int,
        default=DEFAULT_CONFIG.data.windows.step_samples,
        help="Step between consecutive windows in samples",
    )
    parser.add_argument(
        "--max-windows-per-trial",
        type=positive_int,
        default=DEFAULT_CONFIG.data.windows.max_per_trial,
        help="Optional cap on windows extracted per phase segment",
    )
    parser.add_argument(
        "--epochs",
        type=positive_int,
        default=DEFAULT_CONFIG.training.epochs,
    )
    parser.add_argument(
        "--batch-size",
        type=positive_int,
        default=DEFAULT_CONFIG.training.batch_size,
    )
    parser.add_argument(
        "--learning-rate",
        type=positive_float,
        default=DEFAULT_CONFIG.training.learning_rate,
    )
    parser.add_argument(
        "--weight-decay",
        type=non_negative_float,
        default=DEFAULT_CONFIG.training.weight_decay,
    )
    parser.add_argument(
        "--num-workers",
        type=non_negative_int,
        default=DEFAULT_CONFIG.training.num_workers,
        help="PyTorch DataLoader worker processes",
    )
    parser.add_argument("--device", default=DEFAULT_CONFIG.device)
    parser.add_argument("--model-name", default=DEFAULT_CONFIG.model_name)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_CONFIG.output_directory,
    )
    parser.add_argument(
        "--seed",
        type=non_negative_int,
        default=DEFAULT_CONFIG.random_seed,
    )
    args = parser.parse_args(argv)

    windows = replace(
        DEFAULT_CONFIG.data.windows,
        size_samples=args.window_size,
        step_samples=args.window_step,
        max_per_trial=args.max_windows_per_trial,
    )
    data = replace(
        DEFAULT_CONFIG.data,
        root=args.dataset_root,
        run_timestamp=args.run_timestamp,
        cache_dir=args.cache_dir,
        use_cache=not args.no_cache,
        rebuild_cache=args.rebuild_cache,
        task=args.task,
        rest_phases=args.rest_phases,
        move_phases=args.move_phases,
        normalization=args.normalization,
        windows=windows,
    )
    training = replace(
        DEFAULT_CONFIG.training,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
    )
    return replace(
        DEFAULT_CONFIG,
        data=data,
        training=training,
        device=args.device,
        random_seed=args.seed,
        model_name=args.model_name,
        output_directory=args.output_dir,
    )


def print_experiment(config: ExperimentConfig) -> None:
    """Print both the pipeline composition and effective parameter values."""

    stages = (
        "load pruned .fif splits (or cached windowed tensors)",
        "align electrodes to the 14-channel board montage and extract phase windows",
        "batch windows and construct TCNN",
        "train with Adam and cross-entropy",
        "evaluate the held-out server/test split",
        "export CPU weights, metrics, and diagnostic plots",
    )
    print("Pipeline:")
    for index, stage in enumerate(stages, start=1):
        print(f"  {index}. {stage}")
    print("Parameters:")
    print(pformat(_printable(asdict(config)), sort_dicts=False), flush=True)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch CPU/CUDA random generators."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> torch.device:
    """Resolve an explicit device or select CUDA/CPU automatically."""

    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was requested but is not available")
    return device


def _run_stem(
    config: ExperimentConfig,
    participant_count: int,
    sampling_rate_hz: float,
) -> str:
    window_ms = 1000.0 * (config.data.windows.size_samples / sampling_rate_hz)
    duration = f"{window_ms:g}".replace(".", "p")
    return (
        f"{config.model_name}_{config.data.task}_{participant_count}users_"
        f"{duration}mswindow"
    )


def checkpoint_path(
    config: ExperimentConfig,
    participant_count: int,
    sampling_rate_hz: float = 160.0,
) -> Path:
    """Build a descriptive checkpoint path for one experiment."""

    stem = _run_stem(config, participant_count, sampling_rate_hz)
    return config.output_directory / f"{stem}.pt"


def results_directory(
    config: ExperimentConfig,
    participant_count: int,
    sampling_rate_hz: float = 160.0,
) -> Path:
    """Build the directory where plots and metrics CSV/JSON are written."""

    stem = _run_stem(config, participant_count, sampling_rate_hz)
    return config.output_directory / f"{stem}_epochs{config.training.epochs}"


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def non_negative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("expected a non-negative integer")
    return number


def positive_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("expected a positive number")
    return number


def non_negative_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("expected a non-negative number")
    return number


def int_tuple(value: str) -> tuple[int, ...]:
    parts = [part.strip() for part in value.split(",") if part.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("expected a comma-separated list of integers")
    try:
        return tuple(int(part) for part in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected integer phase codes") from exc


def _printable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _printable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_printable(item) for item in value)
    return value


def main() -> None:
    """Parse the configuration and run one experiment."""

    run_experiment(parse_config())


if __name__ == "__main__":
    main()
