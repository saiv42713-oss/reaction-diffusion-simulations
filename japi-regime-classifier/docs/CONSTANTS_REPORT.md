# Constants report

23 December 2026, updated 24 December 2026. On 28 December the row spacing changed to 0.866 and the UNCERTAIN band to 0.116 to 0.884. This report describes the state before that. `CONSTANTS.md` has the current values.
62 constants: 13 PAPER, 9 MATH, 3 ERROR RATE, 1 unused, 36 still source unknown.

## Main points

1. **The paper's 2D panels start from random values between 0 and 2. We used 0 to 1.** The new default is 2. It matters only for points without a stable ON state, which are 78 of our 199. How many labels change is not known until command 3 is run.
2. **The TURING cutoffs let no null field through, but they are much stricter than needed.** Together they keep 89 of 400 mock Turing fields. The 1% values would keep far more, but they would also call all 7 hand labelled IRREGULAR rows TURING (now it is 5 of 7). So the old cutoffs stay. The 1% values are available as `CONSTANTS_SET=calibrated`.
3. **On its own, NORM_CUTOFF tests almost nothing.** 750 of 1,000 smooth noise fields pass it.
4. **Only 22 of the 199 points have saved fields.** Sensitivity was tested on those and on 44 other JAPI circuits, 66 in all. Command 6 makes the fields for the rest.

## Regression

`regression_check.py --quick`: PASS level A with the old values, every field identical. The 8 points at full length were not run, because they take longer than 2 minutes. The SHA-256 values of `simulation_2D.py` and `finding_steady_states.py` are unchanged.

## The table

"0" under labels changed means the value did not change. "66" are the JAPI circuits with saved fields and "22" are those of them in `labelled_v2.csv`.

| Constant | State | Reason | Old | New | Labels changed | Labels that move at 25% down or up (worst side) |
|---|---|---|---|---|---|---|
| GRID | source unknown | research plan, Phase 2. The paper states no 2D grid size | 100 | 100 | 0 | needs simulation |
| STEP_CAP | PAPER | Methods, 2-dimensional simulations: 50,000 for Fig. 1, 5,000 for other panels | 50000 | 50000 | 0 |  |
| DT | PAPER | Methods, 2-dimensional simulations | 0.01 | 0.01 | 0 |  |
| DX | PAPER | Methods, 2-dimensional simulations | 1.0 | 1.0 | 0 |  |
| STOPPING | PAPER | Methods, 2-dimensional simulations | 1e-4 | 1e-4 | 0 |  |
| SETTLE_RULE | PAPER | Methods, Numerical Simulations. The gap of 200 is stated for 1D | old | paper | not known, command 2 |  |
| SAVE_EVERY | PAPER | part of SETTLE_RULE | 1000 | 200 | as SETTLE_RULE |  |
| MIN_STEPS | PAPER | part of SETTLE_RULE: the paper names no minimum | 5000 | 0 | as SETTLE_RULE |  |
| START_NOISE_MAX | PAPER | Methods, 2-dimensional simulations: random start between 0 and 2 | 1.0 | 2.0 | not known, command 3 |  |
| NO_ON_STATE_REF | source unknown | ON level used when there is no ON state | 1.0 | 1.0 | 0 | 0 of 66 |
| SPIKE_FACTOR | unused | has no effect: the lab code does not read spike_value in this mode | 3 | 3 | 0 |  |
| N_SPIKES | source unknown | default of the lab code | 10 | 10 | 0 | needs simulation |
| SPIKE_HEIGHT | source unknown | default of the lab code. The paper uses 0.1 to 10 in 1D | 25.0 | 25.0 | 0 | needs simulation |
| ZERO_TOL | source unknown | tolerance of the lab solver, reused | 5e-4 | 5e-4 | 0 | 0 of 66 |
| ON_MEAN_FRACTION | source unknown |  | 0.8 | 0.8 | 0 | 0 of 66 |
| ON_MAX_CV | source unknown |  | 0.05 | 0.05 | 0 | 0 of 66 |
| SPIKE_ON_LEVEL | source unknown |  | 0.5 | 0.5 | 0 | 0 of 66 |
| SPIKE_ON_FRACTION | source unknown | the paper only says "until the edges of the field" | 0.8 | 0.8 | 0 | **3 of 66, 3 of 22** |
| ON_TOL | source unknown | the 0.99 and 0.01 limits | 0.01 | 0.01 | 0 | 0 of 704 sweep fields |
| PATTERN_MIN_STD | source unknown |  | 0.1 | 0.1 | 0 | 0 of 66 |
| SPIKE_MIN_MEAN | source unknown |  | 0.01 | 0.01 | 0 | 0 of 66 |
| SPIKE_MIN_STD | source unknown |  | 0.01 | 0.01 | 0 | 0 of 66 |
| DIP_MIN_RATIO | ERROR RATE, easy nulls only | 0 of 1,000 noise, 0 of 200 dots. The 1% value is 0.348 | 0.8 | 0.8 | 0 (at 0.348: 0 of 66, and 3 of 704 sweep fields) | 2 of 66 |
| DIP_DEPTH | ERROR RATE, easy nulls only | 0 of 1,000 noise, 0 of 200 dots. The 1% value is 0.056 | 0.1 | 0.1 | 0 (at 0.056: 5 of 66) | 3 of 66 |
| NORM_CUTOFF | ERROR RATE, easy nulls only | only together with DIP_MIN_RATIO. Alone 750 of 1,000 noise fields pass. The 1% value is 0.322 | 0.0 | 0.0 | 0 (at 0.322: 0 of 66) |  |
| ROW_SPACING | source unknown | the lab code counts rows as 1 apart. ROW_SPACING=hex uses 0.866 | 1.0 | 1.0 | 0 (at 0.866: 1 of 66, 0 of 704 sweep fields) |  |
| HEX_ROW_SPACING | MATH | sqrt(3)/2, only used with ROW_SPACING=hex | none | 0.866 | 0 |  |
| J0_SECOND_PEAK | MATH | second peak of the Bessel function J0 | 0.3001 | 0.3001 | 0 |  |
| J0_FIRST_DIP | MATH | first dip of J0 | 0.4028 | 0.4028 | 0 |  |
| PEAK_FROM | source unknown | search window. The J0 peak at 1.83 lies inside | 1.5 | 1.5 | 0 | 0 of 66 |
| PEAK_TO | source unknown | as PEAK_FROM | 2.5 | 2.5 | 0 | 0 of 66 |
| ON_FRAC_MIN | source unknown | MATH proposal 0.116, waiting for Sai | 0.15 | 0.15 | 0 (whole proposal: 3 of 66) | **4 of 66** |
| ON_FRAC_MAX | source unknown | MATH proposal 0.907 (touching discs), waiting for Sai | 0.85 | 0.85 | as ON_FRAC_MIN | **3 of 66, 3 of 22** |
| SECOND_PEAK_CUTOFF | source unknown | only used by older mock tests | 0.08 | 0.08 | 0 | decides no label |
| MIN_BLOB_CELLS | source unknown | smaller groups count as noise | 3 | 3 | 0 | needs spike pilot |
| ROUND_MIN | source unknown | shape description | 0.5 | 0.5 | 0 | decides no label |
| MIN_BLOBS | source unknown | shape description | 5 | 5 | 0 | decides no label |
| WAVE_MIN | MATH | mean cosine over 6 hex neighbours is at least -1/2 | -0.5 | -0.5 | 0 |  |
| WAVE_MAX | MATH | 1 is the uniform state | 1.0 | 1.0 | 0 |  |
| WAVE_POINTS | source unknown | resolution | 1501 | 1501 | 0 | 0 of 199 |
| ROOT_GRID_POINTS | source unknown | resolution | 20001 | 20001 | 0 | 0 of 199 |
| BISECTION_STEPS | MATH | 5e-5 / 2^60 is below rounding error | 60 | 60 | 0 |  |
| GROWTH_TOL | MATH | growth rates on the grid are 1e-16 (rounding) or at least 3e-3. Any value between gives the same map | 1e-9 | 1e-9 | 0 |  |
| MARGINAL | MATH | as GROWTH_TOL | 1e-9 | 1e-9 | 0 |  |
| SPIKE_TEST_MAX_STEPS | source unknown | 4 times the paper's cap | 200000 | 200000 | 0 | needs simulation |
| SPIKE_TEST_SIZES | PAPER | Methods, Defining Patterning Regimes: 100 and 200, stated for 1D | 100, 200 | 100, 200 | 0 |  |
| SPIKE_TEST_ON_LEVEL | source unknown |  | 0.5 | 0.5 | 0 | needs spike pilot |
| SPIKE_TEST_UNIFORM | source unknown |  | 0.8 | 0.8 | 0 | needs spike pilot |
| SPIKE_TEST_SIZE_AGREE | source unknown | the paper uses an error limit but does not state it | 0.2 | 0.2 | 0 | needs spike pilot |
| SPIKE_TEST_GROWTH | source unknown | blob growth, 4 would be perfect | 2.5 | 2.5 | 0 | needs spike pilot |
| BI_MAX | PAPER | Methods, Defining Patterning Regimes and Fig. 1H: 1 to 10 | 32 | 10 | 0 (3 of the 199 points lie above 10) |  |
| CANDIDATE_BI_MAX | PAPER | as BI_MAX | 12 | 10 | 0 (35 new candidates, before 39) |  |
| BA_MAX | PAPER | as BI_MAX | 10 | 10 | 0 |  |
| BI_STEP | PAPER | Methods, Defining Patterning Regimes: interval of 1 | 1.0 | 1.0 | 0 |  |
| BA_STEP | source unknown | half of the paper's step | 0.5 | 0.5 | 0 | decides no label |
| BA_ON | MATH, not verified against the supplement | 3 x 2^(1/3) / 2. See the note below the table | 1.89 | 1.89 | 0 |  |
| CANDIDATE_MAX_DISTANCE | source unknown | two grid steps | 1.0 | 1.0 | 0 | decides no label |
| LABEL_SEEDS | source unknown | chosen by Sai | 0 to 4 | 0 to 4 | 0 | study size |
| LABEL_NOISE_MAX | source unknown | chosen by Sai. All lie in the paper's range of 0.1 to 10 (1D) | 1, 2, 3 | 1, 2, 3 | 0 | study size |
| SPIKE_POINTS_PER_LABEL | source unknown |  | 50 | 50 | 0 | study size |
| CONVERGENCE_PER_LABEL | source unknown |  | 5 | 5 | 0 | study size |
| CONVERGENCE_LENGTHS | source unknown | 50,000 is the paper's cap, the other two are ours | 50k, 100k, 200k | 50k, 100k, 200k | 0 | study size |

Notes on the marks:

* **Easy nulls only.** The error rates of the three dip constants come from smooth noise and random dots. Spaced dots are a harder null, and there the pattern test fails (see Null fields). So these rates do not show that the cutoffs tell Turing patterns from every other pattern.
* **SPIKE_FACTOR** is still passed to the lab's function, which ignores it.

These change no label at 25%, so they need no further defence on these points: NO_ON_STATE_REF, ZERO_TOL, ON_MEAN_FRACTION, ON_MAX_CV, SPIKE_ON_LEVEL, ON_TOL, PATTERN_MIN_STD, SPIKE_MIN_MEAN, SPIKE_MIN_STD, PEAK_FROM, PEAK_TO, WAVE_POINTS, ROOT_GRID_POINTS.

These change more than 5% of the labels, so they need a source: SPIKE_ON_FRACTION, ON_FRAC_MIN, ON_FRAC_MAX.

## Null fields

200 fields of each kind, fixed seed, `calibrate_nulls.py`. "Pattern test" is the rule without DIP_DEPTH, which is what `JAPI_Circuit.py` uses.

| Fields | Whole rule now | Pattern test now |
|---|---|---|
| smooth noise, 5 correlation lengths | 0 of 1,000 (95% upper limit 0.4%) | 0 of 1,000 |
| random dots | 0 of 200 (upper limit 1.8%) | 0 of 200 |
| dots 2 radii apart | 0 of 200 | 0 of 200 |
| dots 2.6 radii apart | 0 of 200 | 47 of 200 |
| dots 3 radii apart | 2 of 200 | 189 of 200 |
| dots 3.5 radii apart | 0 of 200 | 185 of 200 |
| hex lattice, 10% jitter (this one does repeat) | 162 of 200 | 198 of 200 |
| mock Turing fields, wavelength 10.1 | 89 of 400 | 90 of 400 |

**The false positives on spaced dots cannot be removed by a cutoff that still accepts Turing patterns, because such dots really have a preferred distance. The wedge stays part of the TURING definition.** DIP_DEPTH = 0.1 does refuse most of them, but it refuses most mock Turing fields too.

There are 14 usable hand labels and 20 are needed, so there is no ROC curve and no best cutoff.

## Settling rule

* `--settle-rule paper` or `old`, and `--cap 5000` or `50000`, work in `label_candidates.py` and `classify_regime.py`. `spike_test.py` and `convergence_check.py` have `--settle-rule`. In `spike_test.py`, `--cap` is the same as `--max-steps`.
* Runs that hit the cap are kept with `settled = False`.
* The rule averages over all cells. On a 200 by 200 grid, one blob can change by up to 8 units in total over 200 steps and still count as settled. A slowly growing single spike can therefore be called settled too early. In short checks this did not happen: none of 16 wedge points stopped before 3,000 steps, and no spike before 1,200.
* `settle_compare.py` gave the same label, stop step and settled flag as separate real runs in all 8 cases checked.

## UNCERTAIN band: a proposal

* Upper limit: touching discs cover pi / (2 sqrt 3) = 0.9069.
* Lower limit: 50 spots of radius 2.52 cells, a quarter of JAPI's wavelength of 10.1 cells. That is 0.116.
* **Proposed band: 0.116 to 0.907, now 0.15 to 0.85.** 3 of 66 labels would change, all from UNCERTAIN to TURING: (5, 9), (6, 11) and (8, 16).
* The requested test, "is the dip position stable", is not enough by itself. For sparse spots the first dip measures the size of a spot: it stays near 9.4 cells while the real distance goes from 50 to 11. A second test uses the peak position, which does measure the distance.
* **Correction, 24 December.** The first version of `uncertain_band.py` read every distance half a cell too short. With that fixed, the peak test gives 50 spots with the true row distance (`ROW_SPACING=hex`), so 0.116 stands. With the lab's row distance of 1 it gives 100 spots and 0.231, because the read distances are then too long. **The proposal of 0.116 holds only together with ROW_SPACING=hex.** With that setting 4 of 66 labels would change: the three above, and (10, 24) from UNCERTAIN to IRREGULAR.
* For OFF holes in an ON field the same count gives 0.884 as upper limit, which is safer than 0.907.
* The error rates above hold only inside the present band. After a change of the band, run `calibrate_nulls.py` again.

## Row distance

The lab's autocorrelation counts rows as 1 cell apart. On a hex grid they are 0.866 apart. `hex_autocorrelation.py` is our copy with this option. The lab file is not edited, and with 1.0 the results are identical on all 132 saved JAPI fields.

| Median wavelength, from the first dip | Rows 1 apart | Rows 0.866 apart |
|---|---|---|
| mock rings, true wavelength 10.1 | 10.6 | 10.0 |
| 28 saved JAPI fields labelled TURING | 9.8 | 9.3 |
| the 9 of them inside the wedge | 11.5 | 10.6 (linear theory 10.3) |

For JAPI the wavelength gets 7% shorter (3.5% to 13%). One of 66 labels changes, (10, 24) from UNCLASSIFIED to UNCERTAIN. The half cell shift of every other row is not corrected. An exact calculation gives 10.1 on the mock rings, so this shift matters little. The dip cutoffs were calibrated with rows 1 apart, so run `calibrate_nulls.py` again before switching.

## Two ON columns in the spike test

`spike_test.py` now writes `on_fraction_rule` (more than 80% of the cells are ON) and `on_edge_rule` (every cell on all four edges is ON). They change no tag and no verdict. The 80% here is SPIKE_TEST_UNIFORM. The classifier's own SPIKE_ON_FRACTION has the same value.

| Saved JAPI fields | Both ON | Only the 80% rule | Only the edge rule | Neither |
|---|---|---|---|---|
| random start | 7 | 0 | 0 | 59 |
| spike run, 10 spikes of height 25 | 5 | 2 | 0 | 59 |

They differ on (5, 2) and (8, 3), with 84% and 95% of the cells ON but holes at the edges. The paper gives no exact edge rule. If one ON cell per edge were enough, 24 patterned random start fields would count as ON as well, so every edge cell must be ON. No settled fields of the central spike test itself were available except 4 empty ones from version 1.

## Spike height

A one cell spike is heard by a neighbour as 1/2 of its height in 1D and 1/6 in 2D. So the 1D height of 3 corresponds to 3 x (1/2) / (1/6) = 9. With height 10 a neighbour hears 1.67, above the half saturation level of 1. With height 5 it hears 0.83, below it. This covers only the first ring of neighbours at the first moment, so it has to be tested. The height of 3 is from our own `fig1h_reproduce.py`. The paper only says "user-defined height".

## Files

* New: `constants.py`, `hex_autocorrelation.py`, `CONSTANTS.md`, `CONSTANTS_REPORT.md`, `mock_fields.py`, `calibrate_nulls.py`, `uncertain_band.py`, `sensitivity.py`, `settle_compare.py`, `calibration_fields.csv`, `calibration_summary.csv`, `sensitivity.csv`.
* Changed: `classify_regime.py`, `wedge_gate.py`, `wedge.py`, `spike_test.py`, `label_candidates.py`, `convergence_check.py`, `make_more_candidates.py`, `regression_check.py`, `JAPI_Circuit.py`, `README_RUN_ORDER.md`.
* `wedge.py` now stops at bi = 10. `--extrapolate` goes to 32 and prints a warning. The saved `wedge.csv` still goes to 32.

## Commands, in order

Run these from `validation/`. Times are estimates for an idle 8 core Mac that is plugged in. Low Power Mode or other programs can make it about 3 times slower.

1. Full regression with the old values (the script selects them itself), 4 to 5 minutes.
```
caffeinate -i python3 regression_check.py --jobs 4
```
2. Settling rule on 20 points, 10 to 15 minutes. It can be restarted.
```
caffeinate -i python3 settle_compare.py --jobs 8
```
3. The same with the paper's random start of 0 to 2, 10 to 15 minutes.
```
caffeinate -i python3 settle_compare.py --jobs 8 --noise-max 2 --out settle_compare_noise2.csv
```
4. Spike pilot at height 10, about 30 minutes. It cannot continue after a stop.
```
caffeinate -i python3 spike_test.py points_pilot.csv spike_pilot_h10.csv --spike-value 10 --sizes 100 200 --max-steps 200000 --jobs 6 --save-fields spike_pilot_h10
```
5. Spike pilot at height 5, about 30 minutes. Then the summaries and the 25% test of the spike constants, seconds.
```
caffeinate -i python3 spike_test.py points_pilot.csv spike_pilot_h5.csv --spike-value 5 --sizes 100 200 --max-steps 200000 --jobs 6 --save-fields spike_pilot_h5
python3 summarize_spike.py spike_pilot_h10.csv
python3 summarize_spike.py spike_pilot_h5.csv
python3 sensitivity.py --spike-fields spike_pilot_h10
```
6. Fields for the 177 points without saved fields, 1 to 1.5 hours, can be restarted. Then the sensitivity table on all 199 points, about 1 minute.
```
caffeinate -i python3 sensitivity.py --make-fields --jobs 8
python3 sensitivity.py
```
7. The constants that need a simulation, about 30 to 40 minutes each.
```
caffeinate -i python3 sensitivity.py --simulate SPIKE_HEIGHT --jobs 8
caffeinate -i python3 sensitivity.py --simulate N_SPIKES --jobs 8
caffeinate -i python3 sensitivity.py --simulate GRID --jobs 8
```
8. Optional: repeat the calibration and the band, both measured, 1 minute and 15 seconds.
```
python3 calibrate_nulls.py --jobs 6
python3 uncertain_band.py
```

`convergence_check.py` now saves 5 times as many snapshots. Run it with `--jobs 4`, because 8 jobs could need about 2.6 GB of memory.

## Not sourced, and why

* SPIKE_ON_FRACTION, SPIKE_TEST_UNIFORM, SPIKE_TEST_SIZE_AGREE: the paper describes these rules in words and gives no numbers.
* SPIKE_HEIGHT, N_SPIKES, GRID: they come from the lab's code or our plan, and the paper does not state them for 2D. Dr. Morsut's group can answer this.
* DIP_DEPTH: the error rate is measured, but where the number 0.1 first came from is still unknown.
* ON_FRAC_MIN and ON_FRAC_MAX: not decided when this was written.
* ROW_SPACING: 1.0 is the lab's choice and does not fit a hex grid. The true value 0.866 was available but not yet in use.
