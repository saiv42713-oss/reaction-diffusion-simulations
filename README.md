# Reaction diffusion simulations and the JAPI regime classifier

This repository has two parts:

* **The lab's simulation code**, in `1D_simuations/` and `2D_simulations/`. The files in `2D_simulations/` include our edits. `core/`, `analysis/` and `2D_batch/` hold a few more files: the modules that the scripts in `2D_simulations/` import, the default settings file `2D_batch/config.yaml`, and the reference script `core/pattern_metrics_reference.py`.
* **The classifier work**, in `japi-regime-classifier/`. It sorts the patterns of the JAPI gene circuit into OFF, ON, TURING or IRREGULAR.

To set up and run the classifier, start with [japi-regime-classifier/README.md](japi-regime-classifier/README.md).
