"""Plotting utilities for reports and notebooks."""

from __future__ import annotations


def plot_confusion_matrix(matrix, labels=None, title: str = "Confusion Matrix"):
    """Render a confusion matrix heatmap and return the matplotlib axis."""

    import matplotlib.pyplot as plt
    import seaborn as sns

    axis = sns.heatmap(matrix, annot=True, fmt=".2f", cmap="Blues", xticklabels=labels, yticklabels=labels)
    axis.set_title(title)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Actual")
    plt.tight_layout()
    return axis


def save_current_figure(path: str) -> None:
    """Save the active matplotlib figure with publication-friendly defaults."""

    import matplotlib.pyplot as plt

    plt.savefig(path, dpi=300, bbox_inches="tight")
