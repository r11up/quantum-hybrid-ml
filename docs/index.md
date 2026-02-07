# Project Documentation

This repository contains two research tracks:

- Bot-IoT intrusion detection with quantum autoencoders and graph neural networks.
- ABIDE fMRI classification with hybrid quantum-classical graph neural networks and adaptive edge learning.

Start with the cleaned notebooks in `notebooks/`, then move reusable logic into `src/quantum_hybrid_autoencoders/` as experiments mature.

## Recommended Workflow

1. Put raw datasets in `data/raw/`.
2. Run notebooks or scripts to produce processed data in `data/processed/`.
3. Store plots, reports, and metrics in `results/`.
4. Store trained model checkpoints in `models/`.
5. Keep heavy files out of Git and document how to reproduce them.
