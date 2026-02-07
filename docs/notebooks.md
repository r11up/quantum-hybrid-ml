# Notebook Maintenance

The notebooks in this repository are cleaned copies of the original working notebooks.

Before committing notebook updates:

1. Restart the kernel.
2. Run only the cells needed to reproduce the result.
3. Clear large outputs if they make the repository difficult to review.
4. Move stable helper code into `src/quantum_hybrid_autoencoders/`.
5. Keep data paths relative to the repository where possible.

The exported scripts in `experiments/` are intended for code review and repeatable command-line runs.
