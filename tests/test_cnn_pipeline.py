from __future__ import annotations

from pathlib import Path

import mne
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from scripts.CNN.cnn import TCNN
from scripts.CNN.dataset import (
    BOARD_CHANNELS,
    PrunedEEGDatasetConfig,
    WindowConfig,
    align_channels,
    build_pruned_eeg_datasets,
    extract_windows_from_trial_arrays,
    window_start_indices,
)
from scripts.CNN.evaluation_cnn import evaluate_classification
from scripts.CNN.train import checkpoint_path, parse_config
from scripts.CNN.training import run_epoch, save_checkpoint


def _write_synthetic_fif(
    path: Path,
    *,
    channels: list[str],
    sfreq: float = 160.0,
    n_samples: int = 160,
    movement_code: int = 4,
    seed: int = 0,
) -> None:
    rng = np.random.default_rng(seed)
    eeg = rng.normal(loc=0.0, scale=500.0, size=(len(channels), n_samples))
    phase = np.zeros(n_samples, dtype=np.float64)
    phase[:40] = 2  # prep
    phase[40:100] = 3  # move (60 samples)
    phase[100:120] = 4  # return
    phase[120:160] = 5  # iti / rest (40 samples)
    sti = np.full(n_samples, float(movement_code), dtype=np.float64)

    data = np.vstack([eeg, sti[None, :], phase[None, :]])
    ch_names = [*channels, "STI 014", "PHASE"]
    ch_types = ["eeg"] * len(channels) + ["stim", "stim"]
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types=ch_types)
    raw = mne.io.RawArray(data, info, verbose=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw.save(path, overwrite=True, verbose=False)


def test_window_starts_are_uniformly_limited():
    config = WindowConfig(size_samples=24, step_samples=12, max_per_trial=4)

    starts = window_start_indices(0, 120, config)

    assert starts.tolist() == [0, 24, 60, 96]


def test_channel_alignment_handles_missing_and_case_insensitive_electrodes():
    eeg = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)

    aligned = align_channels(eeg, ["c1", "CZ"], ("C1", "C2", "Cz", "CPz"))

    assert aligned.shape == (4, 2)
    assert aligned.dtype == np.float32
    assert np.allclose(aligned[0], [1.0, 2.0])
    assert np.allclose(aligned[1], [0.0, 0.0])
    assert np.allclose(aligned[2], [3.0, 4.0])
    assert np.allclose(aligned[3], [0.0, 0.0])


def test_phase_windowing_extracts_rest_and_move_segments():
    eeg = np.ones((2, 120), dtype=np.float32) * 1000.0
    phase = np.array([2] * 20 + [3] * 48 + [4] * 16 + [5] * 36, dtype=np.int64)
    config = PrunedEEGDatasetConfig(
        root=Path("unused"),
        task="intention",
        rest_phases=(5,),
        move_phases=(3,),
        channels=("C1", "C2", "CPz"),
        normalization="adc",
        windows=WindowConfig(size_samples=24, step_samples=12),
    )

    windows, labels = extract_windows_from_trial_arrays(
        eeg, ["C1", "C2"], phase, movement_code=9, config=config
    )

    # rest: 36 samples -> starts 0, 12 (2 windows); move: 48 samples -> starts 0, 12, 24 (3 windows)
    assert labels == [0, 0, 1, 1, 1]
    assert all(w.shape == (3, 24) for w in windows)
    assert all(w.dtype == np.float32 for w in windows)
    # Missing CPz channel stays zero
    assert all(np.all(w[2] == 0.0) for w in windows)


def test_movement_task_uses_sti_014_and_move_phase():
    eeg = np.ones((2, 80), dtype=np.float32)
    phase = np.array([2] * 20 + [3] * 36 + [5] * 24, dtype=np.int64)
    config = PrunedEEGDatasetConfig(
        root=Path("unused"),
        task="movement",
        move_phases=(3,),
        channels=("C1", "C2"),
        normalization="none",
        windows=WindowConfig(size_samples=24, step_samples=12),
    )

    windows, labels = extract_windows_from_trial_arrays(
        eeg, ["C1", "C2"], phase, movement_code=12, config=config
    )

    assert len(windows) == 2
    assert labels == [12, 12]


def test_pruned_dataset_builds_caches_and_reloads_from_disk(tmp_path):
    ts = "2026-12-03_10-00-00"
    subset_12 = [ch for ch in BOARD_CHANNELS if ch not in ("C1", "CPz")]
    subset_13 = [ch for ch in BOARD_CHANNELS if ch != "CPz"]

    _write_synthetic_fif(
        tmp_path / "client" / f"train_{ts}" / "sub-05_ses-02_raw_move_00_raw.fif",
        channels=subset_13,
        seed=1,
    )
    _write_synthetic_fif(
        tmp_path / "client" / f"val_{ts}" / "sub-05_ses-02_raw_move_01_raw.fif",
        channels=subset_12,
        seed=2,
    )
    _write_synthetic_fif(
        tmp_path / "server" / f"test_{ts}" / "sub-07_ses-03_raw_move_00_raw.fif",
        channels=subset_12,
        seed=3,
    )

    cache_dir = tmp_path / "custom_cache"
    config = PrunedEEGDatasetConfig(
        root=tmp_path,
        cache_dir=cache_dir,
        use_cache=True,
        task="intention",
        normalization="zscore",
        windows=WindowConfig(size_samples=24, step_samples=12),
    )

    first = build_pruned_eeg_datasets(config)
    assert first.class_labels == ("rest", "move")
    assert first.participant_count == 2
    assert first.sampling_rate_hz == 160.0
    assert first.run_timestamp == ts
    assert first.cache_path is not None and first.cache_path.is_file()
    assert first.normalization_stats is not None
    assert len(first.normalization_stats["mean"]) == 14
    # CPz is missing in all files -> std must remain 1.0 (no NaNs)
    cpz_idx = BOARD_CHANNELS.index("CPz")
    assert first.normalization_stats["std"][cpz_idx] == 1.0
    sample_x, _ = first.train[0]
    assert sample_x.shape == (14, 24)
    assert torch.isfinite(sample_x).all()

    # Second load must hit the disk cache and match tensors identically.
    second = build_pruned_eeg_datasets(config)
    assert second.cache_path == first.cache_path
    assert second.sizes == first.sizes
    assert torch.equal(first.train[0][0], second.train[0][0])


def test_cli_overrides_preserve_the_rest_of_the_typed_config():
    config = parse_config(
        [
            "--dataset-root",
            "custom/pruned",
            "--task",
            "intention",
            "--rest-phases",
            "2,5",
            "--move-phases",
            "3",
            "--epochs",
            "4",
            "--batch-size",
            "16",
            "--learning-rate",
            "0.005",
            "--window-size",
            "32",
            "--window-step",
            "16",
            "--seed",
            "7",
            "--model-name",
            "CNNtest",
            "--output-dir",
            "models",
        ]
    )

    assert config.data.root == Path("custom/pruned")
    assert config.data.rest_phases == (2, 5)
    assert config.data.move_phases == (3,)
    assert config.data.windows.size_samples == 32
    assert config.data.windows.step_samples == 16
    assert config.training.epochs == 4
    assert config.training.batch_size == 16
    assert config.training.learning_rate == 0.005
    assert config.random_seed == 7
    assert config.model_name == "CNNtest"
    assert config.output_directory == Path("models")
    assert config.model.n_filters == (32, 32, 64, 64)
    assert checkpoint_path(config, 2, 160.0) == Path(
        "models/CNNtest_intention_2users_200mswindow.pt"
    )


def test_epoch_runner_handles_training_and_evaluation():
    signals = torch.tensor([[2.0, 0.0], [0.0, 2.0], [1.0, 0.0], [0.0, 1.0]])
    targets = torch.tensor([0, 1, 0, 1])
    loader = DataLoader(TensorDataset(signals, targets), batch_size=2)
    model = nn.Linear(2, 2)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    training = run_epoch(
        model,
        loader,
        loss_fn,
        torch.device("cpu"),
        optimizer=optimizer,
    )
    evaluation = run_epoch(model, loader, loss_fn, torch.device("cpu"))

    assert training.loss >= 0
    assert 0 <= training.accuracy <= 1
    assert evaluation.loss >= 0
    assert 0 <= evaluation.accuracy <= 1


def test_evaluate_classification_reports_kappa_f1_and_confusion_matrix():
    result = evaluate_classification(
        ["rest", "rest", "move", "move"],
        ["rest", "move", "move", "move"],
        labels=("rest", "move"),
    )

    assert result.accuracy == 0.75
    assert result.balanced_accuracy == 0.75
    assert result.cohen_kappa == 0.5
    assert result.confusion_matrix.tolist() == [[1, 1], [0, 2]]


def test_checkpoint_contains_reloadable_cpu_weights_and_metadata(tmp_path):
    model = TCNN(14, 2, n_filters=(2, 2, 2, 2))
    destination = tmp_path / "EEG_TCNN_v1_intention_2users_150mswindow.pt"

    save_checkpoint(model, destination, {"class_labels": ("rest", "move")})
    checkpoint = torch.load(destination, map_location="cpu", weights_only=True)

    assert checkpoint["class_labels"] == ("rest", "move")
    assert set(checkpoint["state_dict"]) == set(model.state_dict())
    assert all(
        tensor.device.type == "cpu" for tensor in checkpoint["state_dict"].values()
    )
