"""Configuration objects shared by experiments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ExperimentPaths:
    """Common project paths used by local experiments."""

    root: Path = Path(".")
    data_dir: Path = Path("data")
    raw_data_dir: Path = Path("data/raw")
    processed_data_dir: Path = Path("data/processed")
    results_dir: Path = Path("results")
    models_dir: Path = Path("models")

    def create(self) -> None:
        """Create the standard local output directories."""

        for path in [
            self.data_dir,
            self.raw_data_dir,
            self.processed_data_dir,
            self.results_dir,
            self.models_dir,
        ]:
            (self.root / path).mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class TrainingConfig:
    """Small set of training knobs used across notebook experiments."""

    random_state: int = 42
    batch_size: int = 16
    learning_rate: float = 1e-3
    epochs: int = 100
    validation_size: float = 0.15
    test_size: float = 0.15
    device: str = "auto"


def project_root() -> Path:
    """Return the repository root when called from an installed checkout."""

    return Path(__file__).resolve().parents[2]
