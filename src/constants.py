"""
Every threshold and setting of the 2D classifier and its tools, in one place. CONSTANTS.md has the same list as a table.

Each one has a state:
  PAPER           the value is in Swedlund et al., bioRxiv 2026.05.24.727552 (the section or figure is named)
  MATH            the value follows from a short derivation, given next to it
  ERROR RATE      the false positive rate was measured on made-up fields without a pattern (calibrate_nulls.py)
  unused          the value has no effect on any result
  source unknown  none of the above. sensitivity.py shows how much each of these matters

Three sets of values. Choose one with the environment variable CONSTANTS_SET, for example
  CONSTANTS_SET=old python3 classify_regime.py
  new (default)   the values in use now
  old             the values before 23 December 2026, kept as OLD_*. regression_check.py always uses this set
  calibrated      like new, but with the 1% false positive cutoffs CALIBRATED_*. A proposal, not agreed yet
"""
import os

CONSTANTS_SET = os.environ.get("CONSTANTS_SET", "new")
if CONSTANTS_SET not in ("new", "old", "calibrated"):
    raise SystemExit(f"CONSTANTS_SET is {CONSTANTS_SET!r}, it must be new, old or calibrated")


def _pick(old, new, calibrated=None):
    """In: the old value, the new value, and the calibrated value if there is one. Out: the one CONSTANTS_SET asks for."""
    if CONSTANTS_SET == "old":
        return old
    return calibrated if CONSTANTS_SET == "calibrated" and calibrated is not None else new


# ---------- simulation ----------
GRID = 100              # source unknown: our research plan, Phase 2. The paper gives no 2D grid size in Methods
STEP_CAP = 50000        # PAPER, Methods, 2-dimensional simulations: 50,000 steps for Fig. 1 (5,000 for the other panels)
DT = 0.01               # PAPER, Methods, 2-dimensional simulations
DX = 1.0                # PAPER, Methods, 2-dimensional simulations
STOPPING = 1e-4         # PAPER, Methods, 2-dimensional simulations: mean change per cell between two saved points

# The settling rule: a run is settled when the mean change per cell between two saved points is below STOPPING.
#   paper  saved points 200 steps apart, no minimum number of steps. PAPER, Methods, Numerical Simulations. The 200 is stated
#          for the 1D runs. The 2D section says "successive saved time points" without a number, so we use 200 there too.
#   old    saved points 1,000 steps apart and at least 5,000 steps. source unknown
# "paper" is easier to pass: the same slow drift gives a 5 times smaller change over 200 steps than over 1,000.
SETTLE_RULES = {"paper": dict(save_every=200, min_steps=0), "old": dict(save_every=1000, min_steps=5000)}
OLD_SETTLE_RULE = "old"
SETTLE_RULE = _pick(OLD_SETTLE_RULE, "paper")
SAVE_EVERY, MIN_STEPS = SETTLE_RULES[SETTLE_RULE]["save_every"], SETTLE_RULES[SETTLE_RULE]["min_steps"]

OLD_START_NOISE_MAX = 1.0
START_NOISE_MAX = _pick(OLD_START_NOISE_MAX, 2.0)   # PAPER, Methods, 2-dimensional simulations: the 2D panels start from
                                                    # random values between 0 and 2. Used only without a stable ON state
NO_ON_STATE_REF = 1.0   # source unknown: the level that counts as fully ON in Checks 1 and 2 when there is no ON state
SPIKE_FACTOR = 3        # unused: it has no effect. It sets spike_value for the spike run, and initialize_fields_2d in the lab's
                        # simulation_2D.py does not read spike_value in the mode activator_random_spikes
N_SPIKES = 10           # source unknown: default of the lab's simulation_2D.py, not in the paper
SPIKE_HEIGHT = 25.0     # source unknown: default of the lab's simulation_2D.py. The paper uses heights 0.1 to 10 in 1D

# ---------- ON and OFF ----------
ZERO_TOL = 5e-4         # source unknown: the tolerance of the lab's steady state solver, reused as "this field is empty"
ON_MEAN_FRACTION = 0.8  # source unknown: Check 1 needs a mean above this fraction of the ON level
ON_MAX_CV = 0.05        # source unknown: Check 1 needs a spread below this fraction of the mean
SPIKE_ON_LEVEL = 0.5    # source unknown: Check 2 counts cells above this fraction of the ON level
SPIKE_ON_FRACTION = 0.8 # source unknown: Check 2 needs more than this fraction of such cells. The paper only says "until the
                        # edges of the field"
ON_TOL = 0.01           # source unknown: JAPI_Circuit.py calls a field ON above 0.99 and OFF below 0.01 (fraction of ON cells)

# ---------- is there a pattern at all ----------
PATTERN_MIN_STD = 0.1   # source unknown: Check 3 needs at least this much spread
SPIKE_MIN_MEAN = 0.01   # source unknown: Check 3b needs a mean above this
SPIKE_MIN_STD = 0.01    # source unknown: Check 3b needs at least this much spread

# ---------- TURING or IRREGULAR ----------
# The paper calls the autocorrelation of Turing patterns "oscillatory" and that of irregular ones "monotonically decaying"
# (Results, Fig. 1E). It gives no numbers, so the cutoffs below are ours. calibrate_nulls.py, 28 December 2026 (spacing 0.866,
# band 0.116 to 0.884): the whole rule accepts 0 of 1,000 smooth noise fields (95% upper limit 0.4%) and 0 of 200 random dots (1.8%).
# Dots 3 radii apart: 190 of 200 pass without DIP_DEPTH, 1 passes the whole rule. Lattice dots: 179. Older run = spacing 1.0.
DIP_MIN_RATIO = _pick(0.80, 0.80, 0.348)   # ERROR RATE, easy nulls only: alone it accepts 0 of 1,000 and 0 of 200. It is stricter than the 1%
CALIBRATED_DIP_MIN_RATIO = 0.348           # rate needs (now 0.338): it keeps 115 of 400 mock Turing fields. 0.348, from the older run, keeps 400
DIP_DEPTH = _pick(0.10, 0.10, 0.056)       # ERROR RATE, easy nulls only: alone it accepts 0 of 1,000 and 0 of 200, and keeps 168 of 400 mock
CALIBRATED_DIP_DEPTH = 0.056               # Turing fields. The 1% value is now 0.049. 0.056, from the older run, keeps 288. Origin of 0.1 unknown
NORM_CUTOFF = 0.0                          # ERROR RATE, easy nulls only, and only with DIP_MIN_RATIO. Alone it accepts 700 of 1,000 noise
CALIBRATED_NORM_CUTOFF = 0.322             # fields. The 1% value is now 0.285, 0.322 is from the older run. Not in the calibrated set: it would lose
                                           # 91 of 400 mock Turing fields while the other two cutoffs already do the work
HEX_ROW_SPACING = 3 ** 0.5 / 2     # MATH: rows of a hex grid with cells 1 apart are sqrt(3)/2 = 0.866 apart
# MATH since 28 December 2026: the lab's autocorrelation counts rows as 1.0 apart, but the true spacing is 0.866, so 0.866 is the
# default. ROW_SPACING=square in front of a command brings back 1.0. The set "old" always uses 1.0, as before.
_spacing = os.environ.get("ROW_SPACING", "hex")
if _spacing not in ("hex", "square"):
    raise SystemExit(f"ROW_SPACING is {_spacing!r}, it must be hex or square")
ROW_SPACING = HEX_ROW_SPACING if _spacing == "hex" and CONSTANTS_SET != "old" else 1.0
J0_SECOND_PEAK = 0.3001 # MATH: height of the second peak of the Bessel function J0, the autocorrelation of waves of one length
                        # in all directions
J0_FIRST_DIP = 0.4028   # MATH: depth of the first dip of J0
PEAK_FROM, PEAK_TO = 1.5, 2.5   # source unknown: the second peak is searched from 1.5 to 2.5 times the distance of the first dip.
                        # For J0 it lies at 7.0156 / 3.8317 = 1.83 times that distance (math), so inside. The two ends are ours
# The UNCERTAIN band, set on 28 December 2026 from uncertain_band.py. A field is judged only if its ON fraction is inside it.
# Lower: 50 spots of radius 2.525 (printed as 2.52) on 8660 cells of area give 50 * pi * 2.525^2 / 8660 = 0.116. It holds only
#   with true hex spacing. 50 is the smallest count from which on both pattern tests read their distance to within 1 cell in at
#   least 90 percent of 50 seeds. The peak test is compared with the true distance, the dip test with its own median.
# Upper: 1 - 0.116 = 0.884, from hole symmetry (OFF holes in an ON field). Touching discs on a hex lattice would give 0.907.
# ASSUMED INPUT 1: the spot radius is a quarter of the wavelength (10.1 / 4 = 2.525).
# ASSUMED INPUT 2: the stability test itself (within 1 cell, in at least 90 percent of the seeds).
OLD_ON_FRAC_MIN, OLD_ON_FRAC_MAX = 0.15, 0.85
ON_FRAC_MIN = _pick(OLD_ON_FRAC_MIN, 0.116)     # MATH and mock spots, with the two assumed inputs above
ON_FRAC_MAX = _pick(OLD_ON_FRAC_MAX, 0.884)     # MATH: 1 - ON_FRAC_MIN, with the same assumed inputs
SECOND_PEAK_CUTOFF = 0.08   # source unknown. Decides no label, only the older mock tests use it

# ---------- shape of a pattern (describe_pattern, decides no label) ----------
MIN_BLOB_CELLS = 3      # source unknown: smaller groups of cells count as noise. Also used by spike_test.py, where it matters
ROUND_MIN = 0.5         # source unknown: blobs at least this round are called dots
MIN_BLOBS = 5           # source unknown: fewer blobs are not enough to judge the spacing

# ---------- wedge gate ----------
WAVE_MIN, WAVE_MAX = -0.5, 1.0   # MATH: the mean of the cosines over 6 hex neighbours lies between -1/2 and 1. 1 is the uniform state
WAVE_POINTS = 1501      # source unknown: how many wave numbers are tried
ROOT_GRID_POINTS = 20001    # source unknown: how finely the steady states are searched
BISECTION_STEPS = 60    # MATH: the first interval is 5e-5 wide, and 5e-5 / 2^60 = 4e-23 is below the rounding error
# MATH for the next two: on the half step grid (ba and bi 1 to 10) the computed growth rates near zero are either 1e-16, which is
# rounding, or at least 3e-3. Every tolerance between those two numbers gives the same map, and 1e-9 is one of them.
GROWTH_TOL = 1e-9
MARGINAL = 1e-9         # only (10, 10) needs it, where the growth rate is exactly 0 by hand calculation

# ---------- spike test ----------
SPIKE_TEST_MAX_STEPS = 200000   # source unknown: 4 times the paper's cap
SPIKE_TEST_SIZES = [100, 200]   # PAPER, Methods, Defining Patterning Regimes: domain lengths 100 and 200 (stated for 1D)
SPIKE_TEST_ON_LEVEL = 0.5       # source unknown: a cell is ON above this fraction of the ON level
SPIKE_TEST_UNIFORM = 0.80       # source unknown: above this fraction of ON cells the field counts as uniform
SPIKE_TEST_SIZE_AGREE = 0.20    # source unknown: the two blob radii may differ by this fraction. The paper compares whole
                                # profiles with a normalised error limit, but does not state the limit
SPIKE_TEST_GROWTH = 2.5         # source unknown: 4 times the area should give about 4 times the blobs, 2.5 leaves room

# ---------- which points are looked at (these choose points, they decide no label) ----------
OLD_BI_MAX = 32.0       # source unknown. wedge.py --extrapolate still uses it
BI_MAX = _pick(OLD_BI_MAX, 10.0)              # PAPER, Methods, Defining Patterning Regimes: production rates 1 to 10 (Fig. 1H)
OLD_CANDIDATE_BI_MAX = 12.0
CANDIDATE_BI_MAX = _pick(OLD_CANDIDATE_BI_MAX, 10.0)    # PAPER, as BI_MAX
BA_MAX = 10.0           # PAPER, as BI_MAX
BA_STEP = 0.5           # source unknown: half of the paper's step of 1
BI_STEP = 1.0           # PAPER, Methods, Defining Patterning Regimes: interval of 1
BA_ON = 1.89            # PAPER, Supp. Note 1, Eq. 10 (page 3 of that note): n (n - 1)^(1/n) / (n - 1) = 3 * 2^(1/3) / 2 = 1.89 for n = 3 and
                        # ka = da = 1. It is the limit without inhibitor, so it is a lower bound: below it no ON state can exist
CANDIDATE_MAX_DISTANCE = 1.0    # source unknown: at most two grid steps from the wedge
LABEL_SEEDS = [0, 1, 2, 3, 4]   # source unknown: chosen by Sai
LABEL_NOISE_MAX = [1.0, 2.0, 3.0]    # source unknown as a list, chosen by Sai. 2 is the paper's 2D value. All three are inside
                                     # the range 0.1 to 10 that the paper tests in 1D (Methods, sensitivity to initial conditions)
SPIKE_POINTS_PER_LABEL = 50     # source unknown: how many points of each label go to the spike test
CONVERGENCE_PER_LABEL = 5       # source unknown: enough for a first look
CONVERGENCE_LENGTHS = [50000, 100000, 200000]   # PAPER for 50,000. The other two are 2 and 4 times that, source unknown
