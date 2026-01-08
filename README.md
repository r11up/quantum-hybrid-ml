# Quantum Hybrid Autoencoders for Bot-IoT and ABIDE

Research-ready repository for two notebook experiments:

- Quantum Autoencoder and Graph Neural Network improvements for the Bot-IoT intrusion-detection dataset.
- Hybrid Quantum-Classical Graph Neural Network analysis for ABIDE fMRI data with quantum autoencoding and adaptive edge learning.

The original notebooks are included in `notebooks/` as cleaned, GitHub-friendly copies with execution outputs removed. Python experiment scripts extracted from those notebooks are available in `experiments/` for easier editing, review, and reuse.

## Repository Structure

```text
.
├── notebooks/                 # Cleaned notebook sources
├── experiments/               # Python scripts exported from the notebooks
├── src/                       # Reusable helper package
├── tests/                     # Lightweight sanity tests
├── docs/                      # Project documentation
├── data/                      # Dataset notes; raw data is not committed
├── results/                   # Generated metrics, plots, and reports
├── models/                    # Saved checkpoints and trained models
└── .github/                   # CI workflow and issue templates
```

## Quick Start

Create an environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

Check the project wiring:

```bash
qhae check-deps
python -m unittest discover tests
```

Open the notebooks:

```bash
jupyter lab notebooks
```

Run an exported experiment script:

```bash
python experiments/bot_iot_qae_improvements.py
python experiments/abide_hybrid_quantum_gnn.py
```

## Data

Raw datasets are intentionally not committed. Place local files under `data/raw/` and keep generated files under `data/processed/`, `results/`, or `models/`. See [data/README.md](data/README.md) for expected layout and dataset notes.

## Notes

Quantum and graph-learning dependencies can be platform-sensitive, especially `torch-geometric`. If the normal install fails, follow the PyTorch Geometric wheel instructions for your operating system and PyTorch version.

## License

MIT. See [LICENSE](LICENSE).
