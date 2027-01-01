# Audit fix report

State of the project on 23 December 2026, after an audit of the classifier. Several of the runs listed as open have been done since. The commands are at the end.

## Main points

1. **T8 will almost certainly fail.** The paper has 24 IRREGULAR tiles. We already have ungated labels for 9 of them, and all 9 are TURING. If the other 15 behave the same way, the best possible score is 76, and 90 are needed. Runs that end in a pattern also tend not to converge, and those count as disagreements. All 20 runs in the old convergence check were unconverged.
2. **DIP_DEPTH = 0.1 has no known source.** `is_periodic` is not in our copy of `fig1h_reproduce.py`, so the value could not be copied from there. 0.1 was given in the request for the fixes and is marked "source unknown". It may be too strict: 3 of the 8 sweep runs called TURING peak at only 0.083 to 0.096.
3. **The full regression check has not been run.** It takes 4 to 5 minutes, over the 2 minute limit for this session. The quick one passed at level A. The full one covers 8 points that the new dip rule could change.
4. **The Turing call rests on the wedge.** The pattern test alone calls 87 of 90 fields of randomly placed dots TURING when the dots keep 3 radii apart.

## Regression

`regression_check.py --quick --jobs 4`: PASS level A. All 6 field comparisons differ by exactly 0, and the two short extra points are identical. The SHA-256 values of `simulation_2D.py` (f4d7c585...) and `finding_steady_states.py` (fb1e480a...) are unchanged.

`--quick` is a new option. It leaves out the 8 points at full length.

## The 11 items

| Item | State | Still to run |
|---|---|---|
| 1. Gated and ungated labels | mostly fixed | nothing. Relabelling fills 30 empty ungated labels (optional) |
| 2. Classifier output as hand labels | fixed | nothing |
| 3. Blind labelling | code fixed, no labels yet | make the new sets, then label them |
| 4. Mirror shortcut | code fixed | mirror test, sweep |
| 5. Same points for every circuit | code fixed | both sweeps, then `rank` |
| 6. Convergence bookkeeping | code fixed | convergence check, spike test |
| 7. Several seeds and noise ranges | code fixed | labelling (optional) |
| 8. The plain bugs | partly fixed | full regression |
| 9. Minimum spacing test | fixed | nothing |
| 10. Marginal rule | fixed | nothing |
| 11. T8 runner | written, not run | T8 |

### 1. Gated and ungated labels
* `classify_regime.py` returns a dictionary with `label_ungated`, `label_gated`, `wedge_status`, `needs_marginal_rule`, `converged` and `label_confident`. The gate is in `apply_wedge_gate`.
* `make_labeling_set.py` confirms the audit: 16 of 17 ungated and 14 of 17 gated. With the 3 Unsure circuits in the total it is 16 of 20 and 14 of 20. They also have a row of their own: ungated calls all 3 TURING, gated calls all 3 IRREGULAR.
* `label_columns.py` joins the old label files into `labelled_v2.csv` (199 points). For 30 of them the ungated label was never saved, so it is empty.
* Not done: these older files keep their single `label` column until their step is run again: `labelled*.csv`, `sweep.csv`, `seeds.csv`, `onebyone.csv`, `filtercheck.csv`, `bridge_check.csv`, `convergence_results.csv`, `heldout/key.csv` and the keys and review tables in the old labelling folders. `JAPI_Circuit.py` says at the top what the old column means.

### 2. Hand labels
* `JAPI_Circuit.py` leaves `hand_label` empty unless a person set it, and adds `label_source`.
* The real number of hand labels in the 136 sweep runs is 4. The comments in `classify_regime.py` and `classify_regime_before_gate.py` are corrected.
* `refit_dip_ratio.py` finds 14 usable hand labelled rows, fewer than 20, so the cutoff cannot be refitted and stays at 0.80. On those 14 rows, 0.80 contradicts 5 labels. All 5 are runs of circuit 1295 that a person called IRREGULAR and the test calls TURING.

### 3. Blind labelling
* `JAPI_Circuit.py` reads the hand labels first and refuses to open the key while any are missing. At the time of writing, 64 of 64 are missing.
* `make_labeling_set.py --blind` shows only a number in the title and file name. The key and the fields go to `labeling_keys_DO_NOT_OPEN/`. One picture from each new blind set was checked in a test copy. They show only numbers.

### 4. Mirrors
* `TREAT_MIRRORS_AS_DUPLICATES = False` is at `JAPI_Circuit.py` and is used everywhere. The model numbers are now worked out when needed, because the ones saved in `turing_results.json` depend on the old rule.

| Switch | Distinct circuits | Pass conditions 1 to 3 | Also have a diffusing signal |
|---|---|---|---|
| True (old) | 540 | 128 | 53 |
| False (now) | 1056 | 252 | 105 |

* `test_mirrors.py` is the test. At 20,000 steps it takes longer than 2 minutes, so it was not run. In the audit, at 8,000 steps, 12 of 12 pairs differed.

### 5. Sweep points
* `sweep japi_wedge_points` is the old mode and `sweep shared_points` is the new one (`JAPI_Circuit.py`). The 10 shared points are in `results/shared_points.csv`.
* `rank` writes both rankings to `ranking_compare.csv`, using the ungated label for every circuit. The shared columns are empty until the sweep is run.

### 6. Convergence
* `summarize_spike.py` divides by all points and lists match, mismatch, vanished and not converged. The pilot reads 0 matches of 6: 2 vanished and 4 not converged.
* `spike_results.csv` is now `spike_results_v1_do_not_use.csv`. `spike_test.py` writes `spike_results_v2.csv` and refuses to write over an existing file.
* `convergence_check.py` reports the ungated label, dip ratio and blob count at 50k, 100k and 200k steps of the same run. An unconverged run counts as no evidence, never as "did not change".

### 7. Seeds and noise
* `label_candidates.py` has `--seeds` (0 to 4) and `--noise-max` (1, 2 and 3 where there is no stable ON state). It writes the agreement, also per noise range, and gives UNCERTAIN if any run disagrees.
* The paper says irregular patterns form only over some noise ranges. A truly irregular point can therefore come out UNCERTAIN when the three ranges are mixed. Look at `agreement_by_noise` before reading it as a failure.

### 8. Plain bugs
* `_has_dip` (`classify_regime.py`): 0 of 80 smooth noise fields pass. Before, 80 of 80 did. All 20 repeating test fields pass. Side effect: a field without a clear repeat now becomes UNCLASSIFIED, and an ungated IRREGULAR is nearly impossible. This is partly fixed only because 0.1 has no source.
* `check_on_state.py`: all 227 ON states fail the 1e-9 limit, because the lab's solver rounds to 3 decimals. That alone does not make them wrong. The real problem is that 82 of the 227 have no exact ON state near them at all. ba = 1.5, bi = 9.5 to 10.5 is among them. The solver file is the lab's, so this is reported and not repaired. All 82 have bi of 9.5 or more, and in the paper's range (bi up to 10) only (1.5, 9.5) and (1.5, 10) are affected.
* `mock_boundary_test.py` runs again. The duplicate `mock_test_boundaries` was moved into the backup folder.

### 9. Dots with a minimum spacing

| Minimum spacing (radii) | Pattern test calls TURING | Also pass the new dip rule |
|---|---|---|
| 0 | 0 of 90 | 0 |
| 2 | 0 of 90 | 0 |
| 2.6 | 47 of 90 | 1 |
| 3 | 87 of 90 | 0 |

**The pattern test cannot tell a Turing pattern from dots that only avoid each other. The wedge is what carries the Turing call.** The new dip rule in `classify_regime.py` refuses most of these fields, but its value has no source. `JAPI_Circuit.py` uses the pattern test alone, so its TURING labels have the full weakness.

### 10. Marginal rule
* `wedge_gate.py` and `JAPI_Circuit.py` use the same 1e-9 as `fig1h_reproduce.py`. Of the 608 points in both versions of `wedge.csv`, only (10, 10) changed.
* `fig1h_reproduce.py` now prints: 99 of 100 tiles agree, plus 1 marginal tile, (10, 10).

### 11. T8
* `t8_runner.py` and `fig1h_tiles.csv`. The tiles file was made from the table in `fig1h_reproduce.py`.
* It uses noise range 1 only, the range the classifier has always used, so each tile is 3 random starts. Add `--noise-max 1 2 3` to use all three. That takes up to 2.5 times as long.

## Outputs that are meant to change

* `wedge.csv` and `wedge.png`: (10, 10) is now inside the wedge, and there is a new column.
* `rescore.csv`, `pattern_tags.csv`, `features.csv`, `shape.csv`, `sweep_relabeled.csv`: new label columns. Some labels in `pattern_tags.csv` follow the new dip rule.
* Labels from `classify_regime.py`: weak or irregular fields can become UNCLASSIFIED, and (10, 10) is no longer gated to IRREGULAR.
* `classify_regime()` returns a dictionary, no longer a string.

## Changed and new files

* Changed: `classify_regime.py`, `wedge_gate.py`, `wedge.py`, `make_more_candidates.py`, `label_candidates.py`, `convergence_check.py`, `spike_test.py`, `summarize_spike.py`, `make_labeling_set.py`, `mock_boundary_test.py`, `fig1h_reproduce.py`, `regression_check.py`, `JAPI_Circuit.py`, `README_RUN_ORDER.md`, and comments in `classify_regime_before_gate.py`.
* New scripts: `label_columns.py`, `refit_dip_ratio.py`, `check_on_state.py`, `test_has_dip.py`, `mock_spacing_test.py`, `test_mirrors.py`, `t8_runner.py`.
* New data: `labelled_v2.csv`, `points_v4.csv`, `fig1h_tiles.csv`, `on_state_check.csv`, `fig1h_reproduce_results_v2.csv`, and in `circuits/results/`: `candidates.csv`, `shared_points.csv`, `ranking_compare.csv`.

The scripts that simulate were tested in a copy with very few steps. That shows they run and write the right columns. It says nothing about the results.

## Commands, in order

Run these from `validation/`. Times are estimates for 8 jobs, except where "measured" is written. Plug the Mac in first.

1. Full regression, 4 to 5 minutes (measured before). If a point fails, look first at (2.5, 1.0), the one most exposed to the new dip rule.
```
caffeinate -i python3 regression_check.py --jobs 4
```
2. Blind pictures from saved fields, under 1 minute (measured). Then fill in `labeling_set_1_blind/labeling_sheet.csv` and run the second line.
```
python3 ../rater_study/make_labeling_set.py --batch 1 --blind
python3 ../rater_study/make_labeling_set.py --batch 1 --blind --score
```
3. New held-out set, 104 runs, about 10 minutes. Then fill in `circuits/results/heldout_v2/hand_labels.csv` and run the second line. The third line scores the first 64 pictures once they are labelled.
```
caffeinate -i python3 ../circuits/JAPI_Circuit.py heldout
python3 ../circuits/JAPI_Circuit.py heldout score v2
python3 ../circuits/JAPI_Circuit.py heldout score
```
4. Mirror test, 5 to 7 minutes.
```
caffeinate -i python3 test_mirrors.py --jobs 8
```
5. Convergence check, about 20 to 30 minutes.
```
caffeinate -i python3 convergence_check.py --jobs 8
```
6. T8, 1 to 2 hours. It can be stopped and restarted.
```
caffeinate -i python3 t8_runner.py --jobs 8
```
7. The mirrors that the old sweep skipped, 330 runs, about 25 minutes. Leave out `wide` for 156 runs, about 12 minutes.
```
caffeinate -i python3 ../circuits/JAPI_Circuit.py sweep japi_wedge_points wide
```
8. The fair sweep, 1050 runs, about 1 hour 20 minutes. With `wide` it is 2520 runs, about 3 hours. Then the ranking, 1 second.
```
caffeinate -i python3 ../circuits/JAPI_Circuit.py sweep shared_points
python3 ../circuits/JAPI_Circuit.py rank
```
9. Spike test overnight, 6 to 10 hours. It cannot continue after a stop. Then the summary, 1 second.
```
caffeinate -i python3 spike_test.py points_v4.csv spike_results_v2.csv --sizes 100 200 --max-steps 200000 --jobs 8
python3 summarize_spike.py spike_results_v2.csv
```
10. Optional: label the 39 extra candidates with 5 seeds and the noise ranges, 1 to 3 hours. It can be stopped and restarted.
```
caffeinate -i python3 ../rater_study/label_candidates.py label candidates_extra.csv labelled_v3.csv --jobs 8
```

## Not done, and why

* No long experiment was run and no label was filled in.
* The 82 false ON states come from the lab's solver, which must not be edited. `classify_regime.py` still starts near them. Someone in the lab should decide what to do.
* `DIP_MIN_RATIO` and `DIP_DEPTH` still have no independent basis. The blind labels are what is missing.
* `classify_regime.py` is 537 lines and `JAPI_Circuit.py` about 1470, over the project's limit of 500. Splitting them would have mixed a reorganisation into the fixes.
