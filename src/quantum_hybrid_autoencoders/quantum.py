"""Quantum dependency and backend helpers."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.util import find_spec


@dataclass(frozen=True)
class QuantumDependencyStatus:
    qiskit: bool
    qiskit_machine_learning: bool
    pennylane: bool
    pennylane_qiskit: bool

    @property
    def ready_for_qiskit_experiments(self) -> bool:
        return self.qiskit and self.qiskit_machine_learning

    @property
    def ready_for_pennylane_experiments(self) -> bool:
        return self.pennylane


def check_quantum_dependencies() -> QuantumDependencyStatus:
    """Check optional quantum packages without importing heavy modules."""

    return QuantumDependencyStatus(
        qiskit=find_spec("qiskit") is not None,
        qiskit_machine_learning=find_spec("qiskit_machine_learning") is not None,
        pennylane=find_spec("pennylane") is not None,
        pennylane_qiskit=find_spec("pennylane_qiskit") is not None,
    )


def require_qiskit() -> None:
    """Raise a clear error if Qiskit dependencies are unavailable."""

    status = check_quantum_dependencies()
    if not status.ready_for_qiskit_experiments:
        raise ImportError("Install qiskit and qiskit-machine-learning before running Qiskit experiments")


def require_pennylane() -> None:
    """Raise a clear error if PennyLane is unavailable."""

    status = check_quantum_dependencies()
    if not status.ready_for_pennylane_experiments:
        raise ImportError("Install pennylane before running PennyLane experiments")
