# JAPI regime classifier

This project simulates the JAPI gene circuit (juxtacrine activation, paracrine inhibition) on a 2D grid of hexagonal cells and sorts the final pattern into OFF, ON, TURING or IRREGULAR. The two rates that change are `ba` (activator production) and `bi` (inhibitor production).

The simulator comes from the lab repository, https://github.com/nz278/reaction-diffusion-simulations. The circuit and the regimes are described in Kunnan, Swedlund, Ben Tahar and Morsut, bioRxiv 2026, https://doi.org/10.64898/2026.05.24.727552.

## Folders

| Folder | What is in it |
|---|---|
| `src/` | the classifier, its constants, the Turing wedge and a faster copy of the simulator |
| `validation/` | regression check, calibration, convergence and spike tests, and our version of the paper's Fig. 1H |
| `circuits/` | the 1,849 valid two node circuits and some drawings |
| `lab_patches/` | our two changes to the lab's simulator |
| `docs/` | where each constant comes from, the audit report, and the order to run things in |
| `../1D_simuations/`, `../2D_simulations/` | older copies of the lab's code. The classifier does not use them |
| `../core/`, `../analysis/`, `../2D_batch/` | the few older files that the scripts in `../2D_simulations/` still need, and the reference script `../core/pattern_metrics_reference.py` |

`FROZEN.txt` holds the checksum of `src/constants.py`.

## Setup

You need Python 3 with numpy, scipy, pandas, matplotlib and scikit-image. You also need a copy of the lab's current code with our two patches. Run this from this folder, `japi-regime-classifier/`. It puts the lab's code next to this repository, not inside it:

```
git clone https://github.com/nz278/reaction-diffusion-simulations.git ../../lab
export LAB_DIR="$PWD/../../lab/2D_simulations"
patch "$LAB_DIR/simulation_2D.py" lab_patches/simulation_2D.patch
patch "$LAB_DIR/finding_steady_states.py" lab_patches/finding_steady_states.patch
export PYTHONPATH="$PWD/src:$PWD/validation:$LAB_DIR"
```

## Check that it works

```
cd validation
python3 regression_check.py --fields-only
```

The last line should say `PASS level A (bit-identical)`. This takes up to a minute.

Rebuilding Fig. 1H took 16 seconds on an 8 core Mac:

```
python3 fig1h_reproduce.py --jobs 8 --spike 3
```

`run_all.sh` runs the longer checks in order and needs only `LAB_DIR`. Some steps read input tables such as `labelled_v2.csv`, which are not in this repository. `docs/OUTPUTS.md` says how each table was made.

## Not released yet

A blind rating study is still running, so some scripts are held back until it is finished: `rater_study/`, `circuits/JAPI_Circuit.py`, `validation/t8_runner.py` and `validation/refit_dip_ratio.py`. The documents still mention them. Until then `validation/test_mirrors.py` cannot run, `calibrate_nulls.py` leaves out its part on hand labels, and `run_all.sh` skips the steps that need them.
