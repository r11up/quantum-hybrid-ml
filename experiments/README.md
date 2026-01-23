# Experiments

These scripts were exported from the notebooks in `notebooks/`.

They are intended as a starting point for repeatable command-line experiments. Dataset paths may still need to be adjusted to match your local `data/raw/` layout.

```bash
python experiments/bot_iot_qae_improvements.py
python experiments/abide_hybrid_quantum_gnn.py
```

For long-running quantum circuits, start with small dataset subsets and fewer epochs before launching full experiments.
