"""Build cached, windowed PyTorch datasets from exported prune-module ``.fif`` files.

Mirrors the EMG team's ``scripts/epn612/dataset.py`` structure while reading the
pre-split ``.fif`` trial files written by ``bmieeg.prune`` under
``data/dataset/<protocol>/`` (``client/train_*``, ``client/val_*``, and
``server/test_*``) and caching the resulting windowed tensors on disk for fast
re-use on local machines and SCITAS compute nodes.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeAlias

import mne
import numpy as np
import torch
import yaml
from torch.utils.data import Dataset, TensorDataset

WindowDataset: TypeAlias = Dataset[tuple[torch.Tensor, torch.Tensor]]

# Canonical 14-electrode EEG board montage (matches configs/prune/eeg_board_v1.yaml).
BOARD_CHANNELS: tuple[str, ...] = (
    "C1",
    "C2",
    "C3",
    "C4",
    "C5",
    "C6",
    "Cz",
    "FC1",
    "FC2",
    "FC3",
    "FC4",
    "CP1",
    "CP2",
    "CPz",
)

PHASE_CHANNEL = "PHASE"
MOVEMENT_CHANNEL = "STI 014"

_SUBJECT_PATTERN = re.compile(r"(?:^|[_-])sub-([A-Za-z0-9]+)")
_VALID_TASKS = ("intention", "movement")
_VALID_NORMALIZATIONS = ("zscore", "adc", "none")


@dataclass(frozen=True, slots=True)
class WindowConfig:
    """How labelled phase segments are sliced into fixed-length model inputs."""

    size_samples: int = 24  # 150 ms at 160 Hz (locked raw baseline in docs/SDR.md)
    step_samples: int = 12  # 50% overlap (75 ms hop)
    max_per_trial: int | None = None

    def __post_init__(self) -> None:
        if self.size_samples <= 0 or self.step_samples <= 0:
            raise ValueError("Window size and step must be positive")
        if self.max_per_trial is not None and self.max_per_trial <= 0:
            raise ValueError("max_per_trial must be positive or None")


@dataclass(frozen=True, slots=True)
class PrunedEEGDatasetConfig:
    """All parameters controlling loading, windowing, normalization, and caching."""

    root: Path
    run_timestamp: str | None = None
    cache_dir: Path | None = None
    use_cache: bool = True
    rebuild_cache: bool = False
    task: str = "intention"  # "intention" (rest vs move) or "movement" (STI 014 multiclass)
    rest_phases: tuple[int, ...] = (5,)  # 5 = iti
    move_phases: tuple[int, ...] = (3,)  # 3 = move
    channels: tuple[str, ...] = BOARD_CHANNELS
    adc_bits: int = 24
    normalization: str = "zscore"  # "zscore", "adc", or "none"
    windows: WindowConfig = field(default_factory=WindowConfig)
    protocol_config_path: Path | None = None

    def __post_init__(self) -> None:
        if self.task not in _VALID_TASKS:
            raise ValueError(f"task must be one of {_VALID_TASKS}, got {self.task!r}")
        if self.normalization not in _VALID_NORMALIZATIONS:
            raise ValueError(
                f"normalization must be one of {_VALID_NORMALIZATIONS}, "
                f"got {self.normalization!r}"
            )
        if not self.channels or len(set(ch.lower() for ch in self.channels)) != len(
            self.channels
        ):
            raise ValueError("channels must be non-empty and case-insensitively unique")
        if not 2 <= self.adc_bits <= 32:
            raise ValueError("adc_bits must be between 2 and 32")
        if not self.move_phases:
            raise ValueError("move_phases must be non-empty")
        if self.task == "intention":
            if not self.rest_phases:
                raise ValueError("rest_phases must be non-empty for intention task")
            if set(self.rest_phases) & set(self.move_phases):
                raise ValueError("rest_phases and move_phases must be disjoint")


@dataclass(frozen=True, slots=True)
class DatasetSplits:
    """The three windowed datasets consumed by the training loop."""

    train: WindowDataset
    validation: WindowDataset
    test: WindowDataset
    class_labels: tuple[str, ...]
    participant_count: int
    sampling_rate_hz: float
    channel_names: tuple[str, ...]
    run_timestamp: str
    normalization_stats: dict[str, list[float]] | None = None
    cache_path: Path | None = None

    @property
    def sizes(self) -> dict[str, int]:
        """Return window counts suitable for concise run logging."""

        return {
            "train": len(self.train),
            "validation": len(self.validation),
            "test": len(self.test),
        }


def resolve_partition_dirs(
    root: Path,
    run_timestamp: str | None = None,
) -> tuple[str, dict[str, Path]]:
    """Locate ``client/train_*``, ``client/val_*``, and ``server/test_*`` folders."""

    client_dir = root / "client"
    server_dir = root / "server"
    if not client_dir.is_dir() or not server_dir.is_dir():
        raise FileNotFoundError(
            f"Expected pruned dataset with client/ and server/ under {root}"
        )

    def available_timestamps(base: Path, prefix: str) -> set[str]:
        tag = f"{prefix}_"
        return {
            entry.name[len(tag) :]
            for entry in base.iterdir()
            if entry.is_dir() and entry.name.startswith(tag)
        }

    common = (
        available_timestamps(client_dir, "train")
        & available_timestamps(client_dir, "val")
        & available_timestamps(server_dir, "test")
    )
    if not common:
        raise FileNotFoundError(
            f"No matching train/val/server-test timestamped export found under {root}"
        )

    if run_timestamp is None:
        selected = sorted(common)[-1]
    else:
        if run_timestamp not in common:
            raise FileNotFoundError(
                f"Timestamp {run_timestamp!r} not found under {root}; "
                f"available: {sorted(common)}"
            )
        selected = run_timestamp

    return selected, {
        "train": client_dir / f"train_{selected}",
        "validation": client_dir / f"val_{selected}",
        "test": server_dir / f"test_{selected}",
    }


def align_channels(
    eeg_data: np.ndarray,
    present_names: list[str],
    target_channels: tuple[str, ...],
) -> np.ndarray:
    """Place present EEG channels into the fixed ``target_channels`` layout.

    Missing electrodes (e.g. flat/broken channels dropped during pruning) are
    zero-filled so all trials share the exact same ``(len(target_channels), T)``
    shape. Matching is case-insensitive (``CZ`` matches ``Cz``).
    """

    if eeg_data.ndim != 2:
        raise ValueError(f"Expected 2D EEG array (channels, time), got {eeg_data.shape}")
    index_by_name = {name.lower(): idx for idx, name in enumerate(present_names)}
    aligned = np.zeros((len(target_channels), eeg_data.shape[1]), dtype=np.float32)
    matched = 0
    for target_idx, target_name in enumerate(target_channels):
        source_idx = index_by_name.get(target_name.lower())
        if source_idx is not None:
            aligned[target_idx] = eeg_data[source_idx]
            matched += 1
    if matched == 0:
        raise ValueError(
            f"None of target channels {target_channels} were found in {present_names}"
        )
    return aligned


def adc_counts_to_normalized(signal: np.ndarray, adc_bits: int) -> np.ndarray:
    """Map signed integer ADC counts to ``[-1, 1)`` float32 full scale."""

    full_scale = float(1 << (adc_bits - 1))
    return (signal.astype(np.float32, copy=False) / full_scale).astype(
        np.float32, copy=False
    )


def window_start_indices(
    first: int,
    stop: int,
    config: WindowConfig,
) -> np.ndarray:
    """Return valid window start indices, uniformly subsampled if capped."""

    if stop - first < config.size_samples:
        return np.empty(0, dtype=np.int64)
    starts = np.arange(
        first,
        stop - config.size_samples + 1,
        config.step_samples,
        dtype=np.int64,
    )
    if config.max_per_trial is not None and len(starts) > config.max_per_trial:
        selected = np.linspace(
            0,
            len(starts) - 1,
            config.max_per_trial,
            dtype=int,
        )
        starts = starts[selected]
    return starts


def contiguous_mask_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return ``(start, stop)`` half-open index pairs for contiguous True runs."""

    mask_bool = np.asarray(mask, dtype=bool)
    if mask_bool.ndim != 1 or mask_bool.size == 0:
        return []
    padded = np.concatenate(([False], mask_bool, [False]))
    edges = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1)
    return [(int(s), int(e)) for s, e in zip(starts, stops)]


def extract_windows_from_trial_arrays(
    eeg_data: np.ndarray,
    present_channels: list[str],
    phase: np.ndarray | None,
    movement_code: int,
    config: PrunedEEGDatasetConfig,
) -> tuple[list[np.ndarray], list[int]]:
    """Align, scale, and slice one trial's arrays into labelled windows.

    Returns ``(windows, raw_labels)`` where ``raw_labels`` are:
    - ``0`` (rest) / ``1`` (move) for ``task == "intention"``
    - ``movement_code`` (from ``STI 014``) for ``task == "movement"``
    """

    signal = align_channels(eeg_data, present_channels, config.channels)
    if config.normalization in ("adc", "zscore"):
        signal = adc_counts_to_normalized(signal, config.adc_bits)

    n_samples = signal.shape[1]
    windows: list[np.ndarray] = []
    labels: list[int] = []

    if config.task == "intention":
        if phase is None:
            return windows, labels
        phase_groups = (
            (0, config.rest_phases),
            (1, config.move_phases),
        )
        for label_value, phase_codes in phase_groups:
            mask = np.isin(phase, phase_codes)
            for run_start, run_stop in contiguous_mask_runs(mask):
                for start in window_start_indices(run_start, run_stop, config.windows):
                    windows.append(
                        signal[:, start : start + config.windows.size_samples].copy()
                    )
                    labels.append(label_value)
        return windows, labels

    # Multiclass movement decoding using STI 014.
    if movement_code <= 0:
        return windows, labels
    if phase is not None and np.any(phase > 0):
        mask = np.isin(phase, config.move_phases)
        runs = contiguous_mask_runs(mask)
    else:
        runs = [(0, n_samples)]
    for run_start, run_stop in runs:
        for start in window_start_indices(run_start, run_stop, config.windows):
            windows.append(
                signal[:, start : start + config.windows.size_samples].copy()
            )
            labels.append(int(movement_code))
    return windows, labels


def build_pruned_eeg_datasets(
    config: PrunedEEGDatasetConfig,
) -> DatasetSplits:
    """Load pruned ``.fif`` splits into windowed datasets, using disk cache if enabled."""

    run_timestamp, partition_dirs = resolve_partition_dirs(
        config.root, config.run_timestamp
    )
    partition_files = {
        split: sorted(path.glob("*.fif")) for split, path in partition_dirs.items()
    }
    for split, files in partition_files.items():
        if not files:
            raise FileNotFoundError(
                f"No .fif files found in {partition_dirs[split]} ({split})"
            )

    cache_path = _resolve_cache_path(config, run_timestamp, partition_files)
    if config.use_cache and not config.rebuild_cache and cache_path.is_file():
        print(f"Loading cached windowed dataset: {cache_path}", flush=True)
        return _load_cache(cache_path)

    print(
        f"Building windowed dataset from pruned export '{run_timestamp}' "
        f"({sum(len(f) for f in partition_files.values())} .fif files)...",
        flush=True,
    )

    mne.set_log_level("ERROR")
    raw_windows: dict[str, list[np.ndarray]] = {split: [] for split in partition_files}
    raw_labels: dict[str, list[int]] = {split: [] for split in partition_files}
    subjects: set[str] = set()
    sampling_rates: set[float] = set()

    for split, files in partition_files.items():
        for fif_path in files:
            subject = _subject_from_filename(fif_path.name)
            if subject is not None:
                subjects.add(subject)

            raw = mne.io.read_raw_fif(fif_path, preload=True, verbose=False)
            sampling_rates.add(float(raw.info["sfreq"]))

            eeg_picks = mne.pick_types(raw.info, eeg=True)
            eeg_names = [raw.ch_names[idx] for idx in eeg_picks]
            eeg_data = raw.get_data(picks=eeg_picks)

            phase: np.ndarray | None = None
            if PHASE_CHANNEL in raw.ch_names:
                phase = np.rint(raw.get_data(picks=[PHASE_CHANNEL])[0]).astype(np.int64)

            movement_code = 0
            if MOVEMENT_CHANNEL in raw.ch_names:
                sti = np.rint(raw.get_data(picks=[MOVEMENT_CHANNEL])[0]).astype(np.int64)
                movement_code = int(sti[0]) if sti.size > 0 else 0

            trial_windows, trial_labels = extract_windows_from_trial_arrays(
                eeg_data=eeg_data,
                present_channels=eeg_names,
                phase=phase,
                movement_code=movement_code,
                config=config,
            )
            raw_windows[split].extend(trial_windows)
            raw_labels[split].extend(trial_labels)

    if len(sampling_rates) != 1:
        raise ValueError(
            f"Expected a single sampling rate across pruned trials, got {sorted(sampling_rates)}"
        )
    sampling_rate_hz = next(iter(sampling_rates))

    class_labels, mapped_labels = _finalize_labels(raw_labels, config)
    tensors_by_split: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for split in ("train", "validation", "test"):
        if not raw_windows[split]:
            raise ValueError(
                f"Pruned dataset produced no windows for split '{split}'. "
                "Check PHASE codes, task mode, and window size."
            )
        signals = torch.from_numpy(np.stack(raw_windows[split])).float()
        targets = torch.tensor(mapped_labels[split], dtype=torch.long)
        tensors_by_split[split] = (signals, targets)

    normalization_stats: dict[str, list[float]] | None = None
    if config.normalization == "zscore":
        train_x = tensors_by_split["train"][0]
        mean = train_x.mean(dim=(0, 2), keepdim=True)
        std = train_x.std(dim=(0, 2), unbiased=False, keepdim=True)
        # Channels that are identically zero (e.g. missing board electrode) keep std = 1.
        std = torch.where(std < 1e-6, torch.ones_like(std), std)
        for split in ("train", "validation", "test"):
            sig, tgt = tensors_by_split[split]
            tensors_by_split[split] = ((sig - mean) / std, tgt)
        normalization_stats = {
            "mean": mean.squeeze().tolist(),
            "std": std.squeeze().tolist(),
        }

    participant_count = len(subjects)
    if config.use_cache:
        _save_cache(
            cache_path=cache_path,
            tensors_by_split=tensors_by_split,
            class_labels=class_labels,
            participant_count=participant_count,
            sampling_rate_hz=sampling_rate_hz,
            channel_names=config.channels,
            run_timestamp=run_timestamp,
            normalization_stats=normalization_stats,
        )
        print(f"Saved windowed dataset cache: {cache_path}", flush=True)

    return DatasetSplits(
        train=TensorDataset(*tensors_by_split["train"]),
        validation=TensorDataset(*tensors_by_split["validation"]),
        test=TensorDataset(*tensors_by_split["test"]),
        class_labels=class_labels,
        participant_count=participant_count,
        sampling_rate_hz=sampling_rate_hz,
        channel_names=config.channels,
        run_timestamp=run_timestamp,
        normalization_stats=normalization_stats,
        cache_path=cache_path if config.use_cache else None,
    )


def _finalize_labels(
    raw_labels: dict[str, list[int]],
    config: PrunedEEGDatasetConfig,
) -> tuple[tuple[str, ...], dict[str, list[int]]]:
    if config.task == "intention":
        return ("rest", "move"), raw_labels

    # Multiclass movement: build contiguous 0..K-1 class indices from train labels.
    train_codes = sorted(set(raw_labels["train"]))
    if not train_codes:
        raise ValueError("No labelled movement windows found in training split")
    code_to_index = {code: idx for idx, code in enumerate(train_codes)}
    code_to_name = _load_movement_names(config.protocol_config_path)
    class_labels = tuple(
        code_to_name.get(code, f"movement_{code}") for code in train_codes
    )

    mapped: dict[str, list[int]] = {}
    for split, codes in raw_labels.items():
        unknown = sorted(set(codes) - set(code_to_index))
        if unknown:
            raise ValueError(
                f"Split '{split}' contains movement codes not present in train: {unknown}"
            )
        mapped[split] = [code_to_index[code] for code in codes]
    return class_labels, mapped


def _load_movement_names(protocol_config_path: Path | None) -> dict[int, str]:
    if protocol_config_path is None or not protocol_config_path.is_file():
        return {}
    raw_cfg = yaml.safe_load(protocol_config_path.read_text(encoding="utf-8")) or {}
    for step in raw_cfg.get("steps", []):
        if isinstance(step, dict) and "marker_unification" in step:
            movements = (
                step["marker_unification"].get("target", {}).get("movements", {})
            )
            return {int(code): str(name) for name, code in movements.items()}
    return {}


def _subject_from_filename(filename: str) -> str | None:
    match = _SUBJECT_PATTERN.search(filename)
    return match.group(1) if match else None


def _resolve_cache_path(
    config: PrunedEEGDatasetConfig,
    run_timestamp: str,
    partition_files: dict[str, list[Path]],
) -> Path:
    cache_dir = config.cache_dir if config.cache_dir is not None else config.root / ".cache"
    manifest = {
        "cache_schema_version": 1,
        "run_timestamp": run_timestamp,
        "task": config.task,
        "rest_phases": list(config.rest_phases),
        "move_phases": list(config.move_phases),
        "channels": list(config.channels),
        "adc_bits": config.adc_bits,
        "normalization": config.normalization,
        "window_size": config.windows.size_samples,
        "window_step": config.windows.step_samples,
        "max_per_trial": config.windows.max_per_trial,
        "files": {
            split: [[p.name, p.stat().st_size] for p in files]
            for split, files in sorted(partition_files.items())
        },
    }
    digest = hashlib.sha256(
        json.dumps(manifest, sort_keys=True).encode("utf-8")
    ).hexdigest()[:12]
    return cache_dir / f"pruned_eeg_{run_timestamp}_{config.task}_{digest}.pt"


def _save_cache(
    *,
    cache_path: Path,
    tensors_by_split: dict[str, tuple[torch.Tensor, torch.Tensor]],
    class_labels: tuple[str, ...],
    participant_count: int,
    sampling_rate_hz: float,
    channel_names: tuple[str, ...],
    run_timestamp: str,
    normalization_stats: dict[str, list[float]] | None,
) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(f".pt.tmp.{os.getpid()}")
    payload = {
        "cache_schema_version": 1,
        "train_signals": tensors_by_split["train"][0],
        "train_targets": tensors_by_split["train"][1],
        "val_signals": tensors_by_split["validation"][0],
        "val_targets": tensors_by_split["validation"][1],
        "test_signals": tensors_by_split["test"][0],
        "test_targets": tensors_by_split["test"][1],
        "class_labels": list(class_labels),
        "participant_count": participant_count,
        "sampling_rate_hz": sampling_rate_hz,
        "channel_names": list(channel_names),
        "run_timestamp": run_timestamp,
        "normalization_stats": normalization_stats,
    }
    torch.save(payload, tmp_path)
    os.replace(tmp_path, cache_path)


def _load_cache(cache_path: Path) -> DatasetSplits:
    payload = torch.load(cache_path, map_location="cpu", weights_only=True)
    return DatasetSplits(
        train=TensorDataset(payload["train_signals"], payload["train_targets"]),
        validation=TensorDataset(payload["val_signals"], payload["val_targets"]),
        test=TensorDataset(payload["test_signals"], payload["test_targets"]),
        class_labels=tuple(payload["class_labels"]),
        participant_count=int(payload["participant_count"]),
        sampling_rate_hz=float(payload["sampling_rate_hz"]),
        channel_names=tuple(payload["channel_names"]),
        run_timestamp=str(payload["run_timestamp"]),
        normalization_stats=payload["normalization_stats"],
        cache_path=cache_path,
    )
