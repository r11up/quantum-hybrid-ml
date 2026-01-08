# Contributing

Thank you for improving this project.

## Development Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Guidelines

- Keep notebooks clean before committing by clearing large outputs.
- Do not commit raw datasets, processed data, model checkpoints, or generated results.
- Put reusable logic in `src/quantum_hybrid_autoencoders/`.
- Keep experiment-specific code in `experiments/` or `notebooks/`.
- Add a short test when changing shared utilities.

## Before Opening a Pull Request

```bash
python -m unittest discover tests
qhae check-deps
```
