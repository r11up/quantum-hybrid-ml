"""Data loading, scaling, and graph helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


def load_csv(path: str | Path, **kwargs) -> pd.DataFrame:
    """Load a CSV file with a helpful error if the path is missing."""

    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    return pd.read_csv(csv_path, **kwargs)


def split_features_labels(
    frame: pd.DataFrame,
    label_column: str,
    drop_columns: Iterable[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Split a dataframe into feature columns and one label column."""

    if label_column not in frame.columns:
        raise KeyError(f"Label column '{label_column}' is not present")

    drops = set(drop_columns or [])
    drops.add(label_column)
    feature_columns = [column for column in frame.columns if column not in drops]
    return frame[feature_columns].copy(), frame[label_column].copy()


def scale_features(features: pd.DataFrame, method: str = "standard") -> np.ndarray:
    """Scale features with a common scikit-learn scaler."""

    if method == "standard":
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler()
    elif method == "minmax":
        from sklearn.preprocessing import MinMaxScaler

        scaler = MinMaxScaler()
    elif method == "robust":
        from sklearn.preprocessing import RobustScaler

        scaler = RobustScaler()
    else:
        raise ValueError("method must be one of: standard, minmax, robust")

    return scaler.fit_transform(features)


def knn_edge_index(features: np.ndarray, n_neighbors: int = 5) -> np.ndarray:
    """Build a directed edge index from a k-nearest-neighbor graph."""

    from sklearn.neighbors import kneighbors_graph

    graph = kneighbors_graph(features, n_neighbors=n_neighbors, include_self=False)
    rows, cols = graph.nonzero()
    return np.vstack([rows, cols])
