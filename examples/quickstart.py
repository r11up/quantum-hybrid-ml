"""Small example showing how to use the helper package."""

from quantum_hybrid_autoencoders.config import ExperimentPaths, TrainingConfig
from quantum_hybrid_autoencoders.quantum import check_quantum_dependencies


def main() -> None:
    paths = ExperimentPaths()
    config = TrainingConfig(epochs=5, batch_size=4)
    status = check_quantum_dependencies()

    print("Project paths:")
    print(f"  data: {paths.data_dir}")
    print(f"  results: {paths.results_dir}")
    print(f"Training config: epochs={config.epochs}, batch_size={config.batch_size}")
    print("Quantum dependencies:")
    print(f"  Qiskit ready: {status.ready_for_qiskit_experiments}")
    print(f"  PennyLane ready: {status.ready_for_pennylane_experiments}")


if __name__ == "__main__":
    main()
