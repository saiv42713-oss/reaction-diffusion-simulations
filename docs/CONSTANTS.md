# Constants

Every threshold of the 2D classifier and its tools. The values are set in `src/constants.py`, where a comment next to each one gives the reason.
"Paper" is Swedlund et al., bioRxiv 2026.05.24.727552.
Choose a set of values with `CONSTANTS_SET=old`, `new` (default) or `calibrated` in front of a command.
The last column names the scripts that use the constant.

| Constant | Value | State | Line in constants.py | Used in |
|---|---|---|---|---|
| GRID | 100 | source unknown | 32 | `classify_regime.py` |
| STEP_CAP | 50000 | PAPER | 33 | `classify_regime.py`, `label_candidates.py` |
| DT | 0.01 | PAPER | 34 | `classify_regime.py`, `spike_test.py` |
| DX | 1.0 | PAPER | 35 | `classify_regime.py`, `spike_test.py` |
| STOPPING | 1e-4 | PAPER | 36 | `classify_regime.py`, `spike_test.py` |
| SETTLE_RULE | paper | PAPER | 45 | `classify_regime.py`, `spike_test.py`, `label_candidates.py`, `convergence_check.py` |
| SAVE_EVERY | 200 | PAPER | 46 | `classify_regime.py` |
| MIN_STEPS | 0 | PAPER | 46 | `classify_regime.py` |
| START_NOISE_MAX | 2.0 | PAPER | 49 | `classify_regime.py` |
| NO_ON_STATE_REF | 1.0 | source unknown | 51 | `classify_regime.py` |
| SPIKE_FACTOR | 3 | unused | 52 | `classify_regime.py` |
| N_SPIKES | 10 | source unknown | 54 | `classify_regime.py` |
| SPIKE_HEIGHT | 25.0 | source unknown | 55 | `classify_regime.py` |
| ZERO_TOL | 5e-4 | source unknown | 58 | `classify_regime.py`, `spike_test.py` |
| ON_MEAN_FRACTION | 0.8 | source unknown | 59 | `classify_regime.py` |
| ON_MAX_CV | 0.05 | source unknown | 60 | `classify_regime.py` |
| SPIKE_ON_LEVEL | 0.5 | source unknown | 61 | `classify_regime.py` |
| SPIKE_ON_FRACTION | 0.8 | source unknown | 62 | `classify_regime.py`, `spike_test.py` |
| ON_TOL | 0.01 | source unknown | 64 | `JAPI_Circuit.py` |
| PATTERN_MIN_STD | 0.1 | source unknown | 67 | `classify_regime.py` |
| SPIKE_MIN_MEAN | 0.01 | source unknown | 68 | `classify_regime.py` |
| SPIKE_MIN_STD | 0.01 | source unknown | 69 | `classify_regime.py` |
| DIP_MIN_RATIO | 0.8 | ERROR RATE, easy nulls only | 76 | `classify_regime.py` |
| DIP_DEPTH | 0.1 | ERROR RATE, easy nulls only | 78 | `classify_regime.py` |
| NORM_CUTOFF | 0.0 | ERROR RATE, easy nulls only | 80 | `classify_regime.py` |
| ROW_SPACING | 0.866 | MATH | 89 | `classify_regime.py` |
| HEX_ROW_SPACING | 0.866 | MATH | 83 | `hex_autocorrelation.py` |
| J0_SECOND_PEAK | 0.3001 | MATH | 90 | `classify_regime.py` |
| J0_FIRST_DIP | 0.4028 | MATH | 92 | `classify_regime.py` |
| PEAK_FROM | 1.5 | source unknown | 93 | `classify_regime.py` |
| PEAK_TO | 2.5 | source unknown | 93 | `classify_regime.py` |
| ON_FRAC_MIN | 0.116 | MATH and mock spots, two assumed inputs | 103 | `classify_regime.py` |
| ON_FRAC_MAX | 0.884 | MATH, same assumed inputs | 104 | `classify_regime.py` |
| SECOND_PEAK_CUTOFF | 0.08 | source unknown | 105 | `classify_regime.py` |
| MIN_BLOB_CELLS | 3 | source unknown | 108 | `classify_regime.py`, `spike_test.py` |
| ROUND_MIN | 0.5 | source unknown | 109 | `classify_regime.py` |
| MIN_BLOBS | 5 | source unknown | 110 | `classify_regime.py` |
| WAVE_MIN | -0.5 | MATH | 113 | `wedge_gate.py` |
| WAVE_MAX | 1.0 | MATH | 113 | `wedge_gate.py` |
| WAVE_POINTS | 1501 | source unknown | 114 | `wedge_gate.py` |
| ROOT_GRID_POINTS | 20001 | source unknown | 115 | `wedge_gate.py` |
| BISECTION_STEPS | 60 | MATH | 116 | `wedge_gate.py` |
| GROWTH_TOL | 1e-9 | MATH | 119 | `wedge_gate.py` |
| MARGINAL | 1e-9 | MATH | 120 | `wedge_gate.py`, `JAPI_Circuit.py` |
| SPIKE_TEST_MAX_STEPS | 200000 | source unknown | 123 | `spike_test.py` |
| SPIKE_TEST_SIZES | 100, 200 | PAPER | 124 | `spike_test.py` |
| SPIKE_TEST_ON_LEVEL | 0.5 | source unknown | 125 | `spike_test.py` |
| SPIKE_TEST_UNIFORM | 0.8 | source unknown | 126 | `spike_test.py` |
| SPIKE_TEST_SIZE_AGREE | 0.2 | source unknown | 127 | `spike_test.py` |
| SPIKE_TEST_GROWTH | 2.5 | source unknown | 129 | `spike_test.py` |
| BI_MAX | 10 | PAPER | 133 | `make_more_candidates.py`, `wedge.py` |
| CANDIDATE_BI_MAX | 10 | PAPER | 135 | `make_more_candidates.py` |
| BA_MAX | 10 | PAPER | 136 | `make_more_candidates.py`, `wedge.py` |
| BI_STEP | 1.0 | PAPER | 138 | `wedge.py` |
| BA_STEP | 0.5 | source unknown | 137 | `make_more_candidates.py`, `wedge.py` |
| BA_ON | 1.89 | PAPER, Supp. Note 1, Eq. 10 | 139 | `make_more_candidates.py` |
| CANDIDATE_MAX_DISTANCE | 1.0 | source unknown | 141 | `make_more_candidates.py` |
| LABEL_SEEDS | 0 to 4 | source unknown | 142 | `label_candidates.py` |
| LABEL_NOISE_MAX | 1, 2, 3 | source unknown | 143 | `label_candidates.py` |
| SPIKE_POINTS_PER_LABEL | 50 | source unknown | 145 | `label_candidates.py` |
| CONVERGENCE_PER_LABEL | 5 | source unknown | 146 | `convergence_check.py` |
| CONVERGENCE_LENGTHS | 50k, 100k, 200k | source unknown | 147 | `convergence_check.py` |

The circuit parameters (Hill powers, decay rates, diffusion) are not thresholds. They are in BASE_PARAMS in `classify_regime.py`, with their sources.

## Changes on 28 December 2026

* **ROW_SPACING** is now 0.866 by default. Reason: the lab code treats rows as 1.0 apart, but the true spacing on a hex grid is sqrt(3)/2 = 0.866. `ROW_SPACING=square` in front of a command brings back 1.0.
* **ON_FRAC_MIN and ON_FRAC_MAX** are now 0.116 and 0.884 (before: 0.15 and 0.85).
  * Lower: 50 spots of radius 2.525 (printed as 2.52) on 8660 cells of area give 50 * pi * 2.525^2 / 8660 = 0.116. It holds only with true hex spacing. 50 is the smallest count from which on both pattern tests read their distance to within 1 cell in at least 90 percent of seeds. The dip test is compared with its own median, the peak test with the true distance.
  * Upper: 1 - 0.116 = 0.884, from hole symmetry (OFF holes in an ON field). Touching discs on a hex lattice would give 0.907.
  * **Assumed input 1:** the spot radius is a quarter of the wavelength. **Assumed input 2:** the stability test (within 1 cell, at least 90 percent of seeds).
* **BA_ON** is Eq. 10 of Supplementary Note 1, on page 3 of that note (page 76 of the PDF). It is the limit without inhibitor, so it is a lower bound.
* **SPIKE_FACTOR** is unused: it has no effect on any result, because the lab code does not read `spike_value` in this mode.
* `CONSTANTS_SET=old` still gives spacing 1.0 and the band 0.15 to 0.85.
