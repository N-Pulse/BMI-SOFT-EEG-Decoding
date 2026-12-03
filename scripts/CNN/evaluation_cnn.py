"""Evaluation helpers for a trained TCNN: test metrics, learning curves, and saved results.

Mirrors the EMG decoding team's ``scripts/cnn/evaluation_cnn.py`` and
``bmiemg.models.evaluation``, adding Cohen's kappa (required by EEG DSD REQ-SW-008)
and forcing Matplotlib's headless ``Agg`` backend for SCITAS compute nodes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)


@dataclass(frozen=True, slots=True)
class ClassificationEvaluation:
    """Summary metrics and confusion matrix for one evaluation split."""

    accuracy: float
    balanced_accuracy: float
    macro_f1: float
    cohen_kappa: float
    labels: tuple[str, ...]
    confusion_matrix: NDArray[np.int_]
    classification_report: dict

    def as_dict(self) -> dict:
        return {
            "accuracy": self.accuracy,
            "balanced_accuracy": self.balanced_accuracy,
            "macro_f1": self.macro_f1,
            "cohen_kappa": self.cohen_kappa,
            "labels": list(self.labels),
            "classification_report": self.classification_report,
        }


def evaluate_classification(
    y_true: Sequence[str] | np.ndarray,
    y_pred: Sequence[str] | np.ndarray,
    *,
    labels: Sequence[str] | None = None,
) -> ClassificationEvaluation:
    """Compute accuracy, balanced accuracy, macro F1, Cohen's kappa, and confusion matrix."""

    true = np.asarray(y_true, dtype=str)
    predicted = np.asarray(y_pred, dtype=str)
    if true.ndim != 1 or predicted.ndim != 1 or true.shape != predicted.shape:
        raise ValueError("Targets and predictions must be equal one-dimensional arrays")
    if true.size == 0:
        raise ValueError("Cannot evaluate an empty prediction set")

    ordered_labels = (
        tuple(str(label) for label in labels)
        if labels is not None
        else tuple(str(label) for label in sorted(set(true) | set(predicted)))
    )
    kappa = float(cohen_kappa_score(true, predicted, labels=list(ordered_labels)))
    if np.isnan(kappa):
        kappa = 0.0

    return ClassificationEvaluation(
        accuracy=float(accuracy_score(true, predicted)),
        balanced_accuracy=float(balanced_accuracy_score(true, predicted)),
        macro_f1=float(
            f1_score(
                true,
                predicted,
                labels=list(ordered_labels),
                average="macro",
                zero_division=0,
            )
        ),
        cohen_kappa=kappa,
        labels=ordered_labels,
        confusion_matrix=confusion_matrix(true, predicted, labels=list(ordered_labels)),
        classification_report=classification_report(
            true,
            predicted,
            labels=list(ordered_labels),
            output_dict=True,
            zero_division=0,
        ),
    )


def save_loss_curve(history, path: Path) -> None:
    train_loss = [train.loss for train, _ in history]
    val_loss = [val.loss for _, val in history]
    epochs = range(1, len(history) + 1)

    plt.figure()
    plt.plot(epochs, train_loss, label="Train")
    plt.plot(epochs, val_loss, label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and validation loss")
    plt.legend()
    plt.savefig(path, bbox_inches="tight")
    plt.close()


def save_accuracy_curve(history, path: Path) -> None:
    train_acc = [100 * train.accuracy for train, _ in history]
    val_acc = [100 * val.accuracy for _, val in history]
    epochs = range(1, len(history) + 1)

    plt.figure()
    plt.plot(epochs, train_acc, label="Train")
    plt.plot(epochs, val_acc, label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Training and validation accuracy")
    plt.legend()
    plt.savefig(path, bbox_inches="tight")
    plt.close()


def predict_labels(model, loader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    true_labels: list[int] = []
    predicted_labels: list[int] = []
    non_blocking = device.type == "cuda"

    with torch.no_grad():
        for signals, targets in loader:
            signals = signals.to(device, non_blocking=non_blocking)
            scores = model(signals)
            predictions = scores.argmax(dim=1).cpu()
            predicted_labels.extend(predictions.tolist())
            true_labels.extend(targets.tolist())

    return np.array(true_labels), np.array(predicted_labels)


def compute_test_metrics(
    model,
    test_loader,
    device: torch.device,
    class_labels: Sequence[str],
) -> ClassificationEvaluation:
    true_indices, predicted_indices = predict_labels(model, test_loader, device)
    true_names = [class_labels[i] for i in true_indices]
    predicted_names = [class_labels[i] for i in predicted_indices]
    return evaluate_classification(true_names, predicted_names, labels=class_labels)


def save_confusion_matrix_plot(evaluation: ClassificationEvaluation, path: Path) -> None:
    counts = evaluation.confusion_matrix
    row_totals = counts.sum(axis=1, keepdims=True)
    percentages = 100 * counts / np.maximum(row_totals, 1)

    display = ConfusionMatrixDisplay(
        confusion_matrix=percentages,
        display_labels=evaluation.labels,
    )
    display.plot(cmap="Blues", xticks_rotation=45, values_format=".1f")
    plt.title("Confusion matrix (test, % of true class)")
    plt.savefig(path, bbox_inches="tight")
    plt.close()


def save_results(
    evaluation: ClassificationEvaluation,
    history,
    results_dir: Path,
) -> Path:
    """Save loss/accuracy curves, confusion matrix plot + CSV, and metrics JSON."""

    results_dir.mkdir(parents=True, exist_ok=True)

    save_loss_curve(history, results_dir / "loss_curve.png")
    save_accuracy_curve(history, results_dir / "accuracy_curve.png")
    save_confusion_matrix_plot(evaluation, results_dir / "confusion_matrix.png")

    with (results_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(evaluation.as_dict(), file, indent=2)

    matrix = pd.DataFrame(
        evaluation.confusion_matrix,
        index=evaluation.labels,
        columns=evaluation.labels,
    )
    matrix.to_csv(results_dir / "confusion_matrix.csv")
    return results_dir
