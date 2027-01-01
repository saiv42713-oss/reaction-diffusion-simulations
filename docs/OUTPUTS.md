# Outputs

One line for every result file and folder of the project, and what produced it. Written on 28 December 2026.

These results are not in this repository, except `regression_reference/`. Most scripts write into the folder they are run from (`validation/`). `JAPI_Circuit.py` writes to `circuits/results/`.
Scripts, reports and the lab's folders are left out.
"Origin not recorded" means that no script or report says how the file was made.

## Points and labels

| File or folder | What it is and what produced it |
|---|---|
| `wedge.csv`, `wedge.png` | table and map of the linear Turing wedge, from `wedge.py` |
| `candidates.csv` | 159 points on and next to the wedge, input of the labelling. Origin not recorded |
| `candidates_extra.csv` | 39 more points outside the wedge, from `make_more_candidates.py` |
| `labelled.csv` | labels of `candidates.csv` before the wedge gate, from `label_candidates.py label` |
| `labelled_gated.csv` | the same points after the wedge gate, one gated label column, from `label_candidates.py label` |
| `labelled_extra.csv` | labels of `candidates_extra.csv`, from `label_candidates.py label` |
| `labelled_v2.csv` | the three labelled files joined, with all label columns, from `label_columns.py`. Use this one |
| `points.csv` | 50 points for the first spike test, from an early `label_candidates.py pick` |
| `points_v2.csv` | 90 spike test points, from `label_candidates.py pick` on `labelled_gated.csv` |
| `points_v3.csv` | 100 spike test points, from `label_candidates.py pick` on `labelled_gated.csv` and `labelled_extra.csv` |
| `points_v4.csv` | 100 spike test points with the new label columns, from `label_candidates.py pick` |
| `points_pilot.csv` | 6 rows of `points_v3.csv`, taken with the awk line in `CLEANUP_REPORT.md` |
| `trial.csv` | 2 labelled points from a short trial. Origin not recorded |

## Spike test

| File or folder | What it is and what produced it |
|---|---|
| `spike_results_v1_do_not_use.csv` | flawed version 1 results (inhibitor in the middle cell), from `spike_test_v1.py`. Do not use |
| `spike_results_v1_flawed.csv` | a copy of the version 1 results. Do not use |
| `spike_fields/` | 4 final fields of version 1, from `spike_test_v1.py --save-fields` |
| `spike_log.txt` | one line of screen output of an early spike test run |
| `spike_pilot.csv` | 6 pilot points with spike height ba, from `spike_test.py` on `points_pilot.csv` |
| `spike_pilot_h10.csv`, `spike_pilot_h10/` | the same 6 points with height 10, table and final fields, from `spike_test.py` (step s03 of `run_all.sh`) |
| `t8_spike_h10.csv`, `t8_spike_h10/` | 13 paper OFF tiles and (9, 4) with height 10, table and final fields, from `spike_test.py`. The OFF tile runs stopped early, at steps 600 to 6200 |

## Checks and calibration

| File or folder | What it is and what produced it |
|---|---|
| `calibration_fields.csv` | statistics of 2,600 made-up fields, from `calibrate_nulls.py`. Rerun on 28 December 2026 with spacing 0.866 and band 0.116 to 0.884 |
| `calibration_summary.csv` | the 1% false positive cutoffs from the same run |
| `calibration_fields_hex_run1.csv`, `calibration_summary_hex_run1.csv` | copies of the run of 24 December 2026, spacing 0.866 and the old band 0.15 to 0.85 |
| `convergence_results.csv` | 10 points at 50,000 and 200,000 steps, from an older `convergence_check.py` |
| `convergence_results_v2.csv` | 10 points at 50,000, 100,000 and 200,000 steps, from `convergence_check.py` |
| `on_state_check.csv` | are the ON states of the solver real, from `check_on_state.py` |
| `sensitivity.csv` | label changes when a constant moves by 25%, from `sensitivity.py`, with the old band and spacing 1.0 |
| `sensitivity_run1.csv` | a kept copy of a `sensitivity.py` table |
| `sensitivity_spike_test.csv` | the same for the constants of the spike test, from `sensitivity.py --spike-fields spike_pilot_h10` |
| `sensitivity_fields/` | final fields of the points of `labelled_v2.csv` that had none, from `sensitivity.py --make-fields` |
| `settle_compare.csv` | the old and the paper's settling rule on 20 points, start noise 0 to 1, from `settle_compare.py` |
| `settle_compare_noise2.csv` | the same with start noise 0 to 2, from `settle_compare.py --noise-max 2` |
| `regression_reference/` | reference results of the original code, read only, from `regression_check.py` |
| `classify_outputs/` | final fields and pictures of single runs, from `classify_regime.py` |

## Comparison with the paper's Fig. 1H

| File or folder | What it is and what produced it |
|---|---|
| `fig1h_tiles.csv` | the 100 tiles read from the figure, from `t8_runner.py --make-tiles` |
| `t8_labels.csv` | labels of the 100 tiles, 3 seeds each, from `t8_runner.py`, with spacing 0.866 and the old band |
| `t8_results.csv` | the same labels scored against the paper, from `t8_runner.py` |
| `fig1h_reproduce_results.csv` | the figure rebuilt with the paper's own rule, from an older `fig1h_reproduce.py` |
| `fig1h_reproduce_results_v2.csv` | the same with the marginal rule column, from `fig1h_reproduce.py` |

## Hand labelling

| File or folder | What it is and what produced it |
|---|---|
| `labeling_set/` | batch 1: 28 circuits, fields, pictures, sheet and key, from `make_labeling_set.py`. Not blind |
| `labeling_set_2/` | batch 2: 24 held out circuits, sheet still blank, from `make_labeling_set.py` |
| `labeling_set_3/` | batch 3: fields for ba 5 and 8, and `linear_vs_classifier.csv`, from `make_labeling_set.py` |
| `labeling_set_4/` | batch 4: 10 held out circuits, sheet still blank, from `make_labeling_set.py` |
| `pattern_tags.csv` | shape and spacing of every saved field, from `make_labeling_set.py --batch 5` |
| `rescore.csv` | the current rules against the old hand labels, from `make_labeling_set.py --batch 6` |

## Run log

| File or folder | What it is and what produced it |
|---|---|
| `run_all_log.txt` | screen output of `run_all.sh` |
| `.run_all_done` | names of finished steps, so that `run_all.sh` can skip them |

## Phase 1 circuits

All from modes of `circuits/JAPI_Circuit.py`, in `circuits/results/`.

| File or folder | What it is and what produced it |
|---|---|
| `valid_circuits.json`, `turing_results.json`, `japi_linear_grid.csv` | valid circuits, their linear analysis, and the wedge of JAPI, from the run without a mode |
| `japi_circuit.png`, `circuit_top_0.png` to `circuit_top_4.png` | circuit drawings from the same run |
| `candidates.csv` | circuits that pass the biological filter, from the filter step (`run_filter`) |
| `sweep.csv` | the first sweep, old label column, from an older `sweep` |
| `sweep_v2.csv`, `fields/` | sweep at the JAPI wedge points and its fields, from `sweep japi_wedge_points` |
| `shared_points.csv`, `sweep_shared.csv`, `fields_shared/` | 10 shared points, the sweep on them and its fields, from `sweep shared_points` |
| `ranking_compare.csv` | share of TURING runs per circuit, from `rank` |
| `sweep_relabeled.csv` | the sweeps labelled again from saved fields, from `relabel` |
| `features.csv` | the numbers behind each label, from `features` |
| `shape.csv` | blob shape and spacing per run, from `shape` |
| `seeds.csv` | labels over several random starts, from `seeds` |
| `onebyone.csv`, `fields_onebyone/`, `onebyone_ba.png`, `onebyone_bi.png` | one rate changed at a time for circuit 1295, from `onebyone` |
| `filtercheck.csv`, `fields_check/` | circuits that the filter removed, simulated as a check, from an older `run_filtercheck` |
| `bridge_check.csv` | the bridge between the enumeration and the classifier, from an older `bridge` |
| `pics_TURING.png`, `pics_IRREGULAR.png`, `pics_UNCERTAIN.png` | overview pictures per label, from `run_pics` |
| `figures/` | figures in the paper's style, from `run_figs` and `onebyone` |
| `heldout/` | 64 blind pictures of other circuits, key and blank hand labels, from an older `heldout` |
| `results_v1/` | an older copy of the first two rows of this table, 3 November 2026 |
| `Enumuration/results/` | a still older copy, 1 November 2026, probably made because the script was started in another folder |

## Backups

These folders are not in the repository.

| Folder | What it is |
|---|---|
| `backup_before_speedup/` | scripts before the faster simulator. `regression_check.py` needs it only to make new references |
| `backup_before_cleanup/` | scripts before the cleanup of 18 December 2026 |
| `backup_before_audit_fixes/` | scripts and results before the audit fixes of 23 December 2026 |
| `backup_before_constants/` | scripts and results before the move to `constants.py` |
| `backup_before_edge_rule/` | scripts before the ON edge rule of 24 December 2026 |
