"""Metric helpers for classification experiments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ClassificationMetrics:
    accuracy: float
    f1_macro: float
    f1_weighted: float


def classification_summary(y_true, y_pred) -> ClassificationMetrics:
    """Return the main metrics used in the notebooks."""

    from sklearn.metrics import accuracy_score, f1_score

    return ClassificationMetrics(
        accuracy=float(accuracy_score(y_true, y_pred)),
        f1_macro=float(f1_score(y_true, y_pred, average="macro")),
        f1_weighted=float(f1_score(y_true, y_pred, average="weighted")),
    )


def normalized_confusion_matrix(y_true, y_pred) -> np.ndarray:
    """Return a row-normalized confusion matrix."""

    from sklearn.metrics import confusion_matrix

    matrix = confusion_matrix(y_true, y_pred).astype(float)
    row_sums = matrix.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    return matrix / row_sums
