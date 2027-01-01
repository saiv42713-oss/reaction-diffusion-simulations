# Which script to run, and in what order

Run everything from inside `validation/`. Input tables such as `labelled_v2.csv` are looked for there, and results are written there. The tables are not in the repository. `OUTPUTS.md` says what made each one.

First tell Python where the modules are. `LAB_DIR` is the `2D_simulations` folder of the lab repository, with both patches from `lab_patches/` applied:

```
export LAB_DIR=/path/to/lab/2D_simulations
export PYTHONPATH="$PWD/../src:$PWD:$PWD/../circuits:$PWD/../rater_study:$LAB_DIR"
```

`run_all.sh` sets `PYTHONPATH` itself and needs only `LAB_DIR`. Scripts in other folders are started with their path, for example `python3 ../src/wedge.py`.

Plug the Mac in first. `caffeinate -i` keeps it awake during long runs.
Times are for this 8 core Mac. "Measured" means it was timed on 18 December 2026. "Estimate" means it was worked out from shorter runs.

## Before and after any code change

| Script | Reads | Writes | Time |
|---|---|---|---|
| `regression_check.py --jobs 4` | `regression_reference/` | nothing, prints PASS or FAIL | 4 to 5 minutes, measured |
| `regression_check.py --quick --jobs 4` | `regression_reference/` | nothing, prints PASS or FAIL | about 25 seconds, measured |
| `regression_check.py --fields-only` | `regression_reference/` | nothing, prints PASS or FAIL | 10 seconds to 1 minute, measured |

## The main path

| Step | Script | Reads | Writes | Time |
|---|---|---|---|---|
| 1 | `../src/wedge.py` | nothing | `wedge.csv`, `wedge.png` | a few seconds, measured |
| 2 | `../rater_study/make_more_candidates.py` | `candidates.csv` | `candidates_extra.csv` | a few seconds, measured |
| 3 | `../rater_study/label_candidates.py label` | a candidates file | a labelled file | 5 random starts per point, times 3 noise ranges where there is no stable ON state. About 1.5 to 4 minutes per point with 8 jobs, estimate |
| 4 | `../rater_study/label_candidates.py pick` | one or more labelled files | a points file for the spike test | 1 second, measured |
| 5 | `spike_test.py` | the points file | `spike_results_v2.csv` | 6 points in about 30 minutes, 100 points in 6 to 10 hours, both estimates |
| 6 | `summarize_spike.py spike_results_v2.csv` | step 5 | nothing, prints a summary | 1 second, measured |

Step 3 skips finished points, so it can be stopped and started again. Do not stop step 5 halfway: it saves after every point, but it cannot continue a stopped run and refuses to write over an existing file.

## Constants and settings

* Every threshold is in `src/constants.py`. `CONSTANTS.md` lists them and `CONSTANTS_REPORT.md` says where each one comes from. `FROZEN.txt` holds the checksum of `constants.py`, so do not change that file while the rater study is running.
* Put `CONSTANTS_SET=old` in front of a command to get the values from before 23 December 2026. `regression_check.py` does this by itself.
* The autocorrelation uses the true distance between hex rows, 0.866, by default. `ROW_SPACING=square` in front of a command brings back the lab's 1.0.
* `spike_test.py points.csv --show-start` prints the starting fields without running anything.
* The default settling rule is now the paper's. `--settle-rule old` brings back the old one, and `--cap` sets the step cap.

## The label columns

* `label_ungated` comes from the simulated field only. Use this one to judge the classifier.
* `label_gated` turns TURING into IRREGULAR outside the linear wedge. The gate uses only (ba, bi), so its agreement with the wedge is true by construction.
* `wedge_status` says where the point lies. `needs_marginal_rule` is True if that depends on the 1e-9 rule. Only (10, 10) does.
* `converged` is True only if both runs settled. `label_confident` is False if they did not.

## Other scripts

| Script | What it is for | Reads | Writes | Time |
|---|---|---|---|---|
| `../src/classify_regime.py` | labels 8 test circuits and draws them | nothing | `src/classify_outputs/` | about 10 minutes, estimate |
| `convergence_check.py --jobs 8` | do labels change with 4 times more steps? | `labelled_v2.csv` | `convergence_results_v2.csv` | about 20 minutes, estimate |
| `t8_runner.py --jobs 8` | agreement with the paper's Fig. 1H on 100 tiles | `fig1h_tiles.csv` | `t8_labels.csv`, `t8_results.csv` | 1 to 2 hours, estimate |
| `../rater_study/make_labeling_set.py --batch 1 --blind` | blind pictures for hand labels | saved fields | `labeling_set_1_blind/`, key in `labeling_keys_DO_NOT_OPEN/` | under 1 minute, measured |
| `../rater_study/make_labeling_set.py` | agreement with the old hand labels, both ways | saved fields | `rescore.csv` | a few seconds, measured |
| `refit_dip_ratio.py` | can the dip cutoff be refitted from hand labels? | hand labels | nothing | a few seconds, measured |
| `check_on_state.py` | are the ON states from the solver real? | nothing | `on_state_check.csv` | 3 seconds, measured |
| `test_has_dip.py`, `mock_spacing_test.py` | tests of the pattern test without simulations | nothing | nothing | 2 and 18 seconds, measured |
| `test_mirrors.py --jobs 8` | does swapping A and B change the label? | circuits | nothing | 5 to 7 minutes, estimate |

## Files that other scripts use and that you do not run

* `simulation_2D.py` and `finding_steady_states.py` belong to the lab and are not in this repository. Our changes to them are the two patches in `lab_patches/`.
* `fast_sim.py` is our faster copy of the lab's simulator. It gives exactly the same numbers.
* `wedge_gate.py` decides whether a circuit is inside the Turing wedge. `classify_regime.py` and `wedge.py` both use it.

## Which labelled file is which

* `labelled.csv` is from before the wedge gate. It has no IRREGULAR points.
* `labelled_gated.csv` is from after the wedge gate. Its `label` is the gated one.
* `labelled_v2.csv` joins the old files and has all label columns. 30 ungated labels are empty, because the old files did not keep them. Use this one.
* `spike_results_v1_do_not_use.csv` holds the flawed version 1 results. `spike_results_v1_flawed.csv` is the same data.
