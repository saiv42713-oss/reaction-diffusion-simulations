"""
Labels one JAPI circuit as ON, TURING, IRREGULAR, OFF, UNCERTAIN or UNCLASSIFIED.

It runs two simulations on a hex grid, one from a random start and one from 10 tall spikes, and then goes through a list
of checks in a fixed order. The first check that applies decides the label.

Every result carries three separate things, and no column is called just "label":
  label_ungated  what the simulated fields show (the checks and the pattern test alone)
  label_gated    the same label, but TURING becomes IRREGULAR when the point is outside the linear Turing wedge
  wedge_status   turing_unstable, uniform_stable or no_uniform_on_state, worked out from (ba, bi) without any simulation
Older csv files (made before 23 December 2026) have one column "label". See label_columns.py for what it meant in each file.
"""
import argparse
import multiprocessing
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from statistics import NormalDist

import numpy as np

import fast_sim
from constants import (DIP_DEPTH, DIP_MIN_RATIO, DT, DX, GRID, J0_FIRST_DIP, J0_SECOND_PEAK, MIN_BLOB_CELLS, MIN_BLOBS,
                       MIN_STEPS, N_SPIKES, NO_ON_STATE_REF, NORM_CUTOFF, ON_FRAC_MAX, ON_FRAC_MIN, ON_MAX_CV,
                       ON_MEAN_FRACTION, PATTERN_MIN_STD, PEAK_FROM, PEAK_TO, ROUND_MIN, ROW_SPACING,
                       SAVE_EVERY, SECOND_PEAK_CUTOFF, SETTLE_RULE, SETTLE_RULES,
                       SPIKE_FACTOR, SPIKE_HEIGHT, SPIKE_MIN_MEAN, SPIKE_MIN_STD, SPIKE_ON_FRACTION, SPIKE_ON_LEVEL,
                       START_NOISE_MAX, STEP_CAP, STOPPING, ZERO_TOL)
from finding_steady_states import fast_stable_steady_state, find_unstable_fixed_point
import hex_autocorrelation
from simulation_2D import run_coupled_hex as _lab_run_coupled_hex
from wedge_gate import japi_wedge_info

# ---------- speed switches (they change the running time, never a result) ----------
# USE_FAST_SIM: True uses our faster simulator in fast_sim.py, False uses the lab's simulation_2D.py.
# Both do the same arithmetic in the same order, so the fields are bit identical.
USE_FAST_SIM = True
# RUN_IN_PARALLEL: True runs the two simulations of one circuit at the same time, in two threads (measured 1.8x faster).
# It turns itself off inside a batch script, because there every core already has a circuit of its own.
RUN_IN_PARALLEL = True

# ---------- simulation settings: every number and its source is in constants.py ----------
SIM_PARAMS = {
    "Ny": GRID,
    "Nx": GRID,
    "steps": STEP_CAP,
    "dt": DT,
    "dx": DX,
    "stopping_threshold": STOPPING,
    "min_steps": MIN_STEPS,
    "save_every": SAVE_EVERY,
    "spike_value": START_NOISE_MAX,    # top of the random start range
    "n_points": N_SPIKES
}

# ---------- circuit parameters (ba and bi are replaced for every circuit) ----------
BASE_PARAMS = {
    "act_half_sat": 1.0,          # paper, Supp. Note 3: equals 1 in dimensionless units
    "inh_half_sat": 1.0,          # paper, Supp. Note 3: equals 1 in dimensionless units
    "act_decay_rate": 1.0,        # paper, Supp. Note 3: equals 1 in dimensionless units
    "inh_decay_rate": 0.5,        # paper, legend of Fig. 1H
    "act_diffusion": 0.0,         # paper, Methods: the activator does not diffuse in JAPI
    "inh_diffusion": 10.0,        # paper, Methods
    "basal_prod": 0.0,            # paper, Supp. Note 3: the Hill function there has no leak term
    "act_hill_coeff": 3,          # paper, Methods
    "inh_hill_coeff": 3,          # paper, Methods
    "act_prod_rate": 5.0,         # project history: value used to replicate Fig. 1C
}

# (row, column) shifts to the 6 neighbours on the hex grid. Source: simulation_2D.py.
_EVEN_ROW_NBRS = [(-1, 0), (-1, 1), (0, -1), (0, 1), (1, 0), (1, 1)]
_ODD_ROW_NBRS = [(-1, -1), (-1, 0), (0, -1), (0, 1), (1, -1), (1, 0)]

# Final fields are saved here so that every number can be worked out again without a new simulation.
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "classify_outputs")

LAST_RUN_INFO = {}       # a copy of the last result of classify_regime, see decide_regime for the entries


# ---------- running the simulations ----------
def set_settling(rule=None, cap=None):
    """In: "paper" or "old" (see SETTLE_RULES in constants.py) and the step cap. None leaves a setting as it is.
    Out: nothing. Changes SIM_PARAMS for all later runs of this process."""
    if rule is not None:
        SIM_PARAMS.update(SETTLE_RULES[rule])
    if cap is not None:
        SIM_PARAMS["steps"] = int(cap)


def run_coupled_hex(*args, **kwargs):
    """In: the same arguments as simulation_2D.run_coupled_hex.
    Out: the same return values, from the simulator chosen by USE_FAST_SIM."""
    simulator = fast_sim.run_coupled_hex_fast if USE_FAST_SIM else _lab_run_coupled_hex
    return simulator(*args, **kwargs)


def _run_both(sim_args, kw_first, kw_second):
    """In: the shared arguments, then the settings of the random start run and of the spike run.
    Out: the results of both runs, in that order."""
    parallel = (RUN_IN_PARALLEL and USE_FAST_SIM
                and multiprocessing.parent_process() is None          # None means we are not inside a batch worker
                and kw_second.get("init_mode") == "activator_random_spikes"
                and fast_sim.handles(sim_args[2], sim_args[3], **kw_second))
    if not parallel:
        return run_coupled_hex(*sim_args, **kw_first), run_coupled_hex(*sim_args, **kw_second)
    # Only the spike run goes to the second thread. It has its own random generator, so the two runs cannot disturb each
    # other. Its line is printed at the end so that the printed order is always the same.
    with ThreadPoolExecutor(max_workers=1) as ex:
        future = ex.submit(fast_sim.run_coupled_hex_fast_quiet, *sim_args, **kw_second)
        first = run_coupled_hex(*sim_args, **kw_first)
        second, message = future.result()
    print(message)
    return first, second


def save_run_outputs(act_prod_rate, inh_prod_rate, final_A, final_A_spike, make_png):
    """In: ba, bi, the two final activator fields, and whether to draw a picture too.
    Out: nothing. Writes an .npz file (and a .png) whose name has the circuit and the date."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    stem = f"ba{act_prod_rate:g}_bi{inh_prod_rate:g}_{date.today().isoformat()}"
    np.savez_compressed(os.path.join(OUTPUT_DIR, stem + ".npz"),
                        final_A=final_A, final_A_spike=final_A_spike,
                        act_prod_rate=act_prod_rate, inh_prod_rate=inh_prod_rate)
    if make_png:
        import matplotlib
        matplotlib.use("Agg")                       # draw to a file, do not open a window
        import matplotlib.pyplot as plt
        vmax = max(float(np.max(final_A)), float(np.max(final_A_spike)), 1e-6)
        fig, axes = plt.subplots(1, 2, figsize=(8, 4), dpi=80)
        for ax, field, name in zip(axes, (final_A, final_A_spike), ("random start", "spike start")):
            im = ax.imshow(field, cmap="Greens", vmin=0, vmax=vmax)
            ax.set_title(f"{name}  (mean {np.mean(field):.2f})", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
        fig.suptitle(f"ba={act_prod_rate:g}, bi={inh_prod_rate:g}  final activator", fontsize=10)
        fig.colorbar(im, ax=axes, shrink=0.8)
        fig.savefig(os.path.join(OUTPUT_DIR, stem + ".png"))
        plt.close(fig)
    print(f"saved final fields to {os.path.join(OUTPUT_DIR, stem)}.npz" + (" and .png" if make_png else ""))


# ---------- TURING or IRREGULAR: the autocorrelation tests ----------
def analyze_image_autocorrelation(field):
    """In: a 2D field.
    Out: its autocorrelation and the table by distance, with the row distance ROW_SPACING (1.0 = the lab's code)."""
    return hex_autocorrelation.analyze_image_autocorrelation(field, row_spacing=ROW_SPACING)


def _radial_values(field):
    """In: a 2D field.
    Out: its radial autocorrelation by distance, without the empty distance bins (NaN)."""
    _, df = analyze_image_autocorrelation(field)
    rac = df["radial_autocorrelation"].values
    return rac[~np.isnan(rac)]


def _radial_and_dip(field):
    """In: a 2D field.
    Out: its radial autocorrelation, and the index of the bottom of the first dip (None if it never goes below 0)."""
    rac = _radial_values(field)
    neg = np.where(rac < 0)[0]
    if len(neg) == 0:
        return rac, None
    i = int(neg[0])
    while i + 1 < len(rac) and rac[i + 1] < rac[i]:      # walk down to the bottom of the dip
        i += 1
    return rac, i


def second_peak_height(field, radial=None):
    """In: a 2D field, and the result of _radial_and_dip if it is already known (this only saves time).
    Out: height of the autocorrelation peak after the first dip. Near 1 = repeats perfectly, 0 = no repeat or no dip."""
    rac, i = radial or _radial_and_dip(field)
    if i is None:
        return 0.0
    # The dip is about half a wavelength away, so the second peak should be near 2 x i. We look from PEAK_FROM x i to PEAK_TO x i.
    lo, hi = int(PEAK_FROM * i), int(PEAK_TO * i) + 1
    if lo >= len(rac):
        return 0.0
    return float(np.max(rac[lo:hi]))


def first_dip_depth(field, radial=None):
    """In: a 2D field, and the result of _radial_and_dip if it is already known (this only saves time).
    Out: the autocorrelation at the bottom of the first dip (a negative number), or 0.0 if there is no dip."""
    rac, i = radial or _radial_and_dip(field)
    return 0.0 if i is None else float(rac[i])


# The radial autocorrelation of a repeating pattern first dips below 0 and then has a second peak one wavelength away.
# How deep and how high it can get depends on the fraction p of cells that are ON, so we divide by the best possible value:
#   best peak = 0.3001 * phi(t)^2 / (p (1 - p))     best dip = 0.4028 * phi(t)^2 / (p (1 - p))     t = Phi^-1(1 - p)
def _best_possible(j0_value, p):
    """In: the size of the peak or dip of J0, and the fraction p of cells that are ON.
    Out: the size of that peak or dip for a perfect pattern at this p."""
    p = min(max(p, 1e-3), 1 - 1e-3)                      # keep away from 0 and 1, where the formula divides by 0
    t = NormalDist().inv_cdf(1 - p)
    return j0_value * NormalDist().pdf(t) ** 2 / (p * (1 - p))


def peak_ceiling(p):
    """In: the fraction p of cells that are ON.
    Out: the highest second peak a perfect pattern can have at this p."""
    return _best_possible(J0_SECOND_PEAK, p)


def dip_ideal(p):
    """In: the fraction p of cells that are ON.
    Out: the depth (a positive number) of the first dip of a perfect pattern at this p."""
    return _best_possible(J0_FIRST_DIP, p)


def classify_pattern(field, ka):
    """In: a field that has some pattern, and the level ka above which a cell counts as ON.
    Out: 'TURING', 'IRREGULAR', or 'UNCERTAIN' when too few or too many cells are ON for the tests to work."""
    p = float(np.mean(field > ka))
    if p < ON_FRAC_MIN or p > ON_FRAC_MAX:
        return "UNCERTAIN"
    radial = _radial_and_dip(field)
    normalised = second_peak_height(field, radial) / peak_ceiling(p)
    if normalised > NORM_CUTOFF and first_dip_depth(field, radial) < -DIP_MIN_RATIO * dip_ideal(p):
        return "TURING"
    return "IRREGULAR"


# ---------- describing the shape of a pattern (never changes a label) ----------
def _hex_blobs(mask):
    """In: a grid of True and False.
    Out: a list of blobs. Each blob is the list of (row, column) of True cells that touch each other."""
    ny, nx = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    blobs = []
    for r0, c0 in zip(*np.nonzero(mask)):
        if seen[r0, c0]:
            continue
        # Start at one cell and keep adding touching cells until there are none left.
        stack, cells = [(r0, c0)], []
        seen[r0, c0] = True
        while stack:
            r, c = stack.pop()
            cells.append((r, c))
            for dr, dc in (_EVEN_ROW_NBRS if r % 2 == 0 else _ODD_ROW_NBRS):
                rr, cc = r + dr, c + dc
                if 0 <= rr < ny and 0 <= cc < nx and mask[rr, cc] and not seen[rr, cc]:
                    seen[rr, cc] = True
                    stack.append((rr, cc))
        blobs.append(cells)
    return blobs


def _hex_xy(cells):
    """In: a list of (row, column).
    Out: their real x and y positions. Rows are sqrt(3)/2 apart and even rows sit half a cell to the right."""
    a = np.asarray(cells, dtype=float)
    return np.column_stack([a[:, 1] + 0.5 * (a[:, 0] % 2 == 0), a[:, 0] * np.sqrt(3) / 2])


def _clark_evans(centres, width, height):
    """In: the blob centres and the size of the grid.
    Out: mean distance to the nearest blob, divided by what randomly placed points would give."""
    pts = np.array(centres)
    d = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(axis=2))
    np.fill_diagonal(d, np.inf)                          # a blob is not its own neighbour
    n = len(pts)
    area, perim = width * height, 2 * (width + height)
    # Expected distance for random points, with the correction for the edges from Donnelly (1978).
    expected = 0.5 * np.sqrt(area / n) + (0.0514 + 0.041 / np.sqrt(n)) * perim / n
    return float(d.min(axis=1).mean() / expected)


def describe_pattern(field, ka=1.0):
    """In: a field and the level ka above which a cell counts as ON.
    Out: a dictionary with phase, n_blobs, roundness, shape and clark_evans (the spacing score)."""
    # We look at the smaller group of cells, so OFF holes in an ON field are read the same way as ON spots.
    # Spacing score on made-up fields: random points 1.0, random dots that cannot overlap 1.4 to 1.6, perfect grid 2.0.
    # So above 1.7 means regular, near 1 means clumped, and 1.3 to 1.7 cannot tell.
    on = np.asarray(field) > ka
    phase = "high" if on.mean() <= 0.5 else "low"
    blobs = [b for b in _hex_blobs(on if phase == "high" else ~on) if len(b) >= MIN_BLOB_CELLS]
    out = dict(phase=phase, n_blobs=len(blobs), roundness=float("nan"), shape="none", clark_evans=float("nan"))
    if not blobs:
        return out
    round_vals, centres = [], []
    for b in blobs:
        xy = _hex_xy(b)
        centres.append(xy.mean(axis=0))
        # The two eigenvalues are the spread along the long and the short side. Their ratio is 1 for a round blob.
        ev = np.linalg.eigvalsh(np.cov(xy.T)) if len(b) > 2 else np.array([0.0, 0.0])
        round_vals.append(ev[0] / ev[1] if ev[1] > 1e-12 else 1.0)
    out["roundness"] = float(np.median(round_vals))
    out["shape"] = "dots" if (len(blobs) >= MIN_BLOBS and out["roundness"] >= ROUND_MIN) else "stripes/labyrinth"
    if len(blobs) >= MIN_BLOBS:
        out["clark_evans"] = _clark_evans(centres, field.shape[1], field.shape[0] * np.sqrt(3) / 2)
    return out


# ---------- the decision ----------
def _print_debug(final_A, final_A_spike, hist_first, hist_spike, a_ss, ka):
    """In: both final fields, both histories, the ON level a_ss and the level ka.
    Out: nothing. Prints the numbers behind the checks. They do not decide anything."""
    print(f"final_A_spike mean: {np.mean(final_A_spike):.4f}")
    print(f"final_A_spike max: {np.max(final_A_spike):.4f}")
    print(f"a_ss: {a_ss:.4f}")
    print(f"final_A mean: {np.mean(final_A):.4f}")
    print(f"final_A std: {np.std(final_A):.4f}")
    print(f"final_A max: {np.max(final_A):.4f}")
    # A sharp peak in the Fourier transform means one wavelength dominates. The [0, 0] entry is only the mean.
    for name, mean_name, field in (("FFT", "FFT mean", final_A), ("FFT2", "mean", final_A_spike)):
        fft = np.abs(np.fft.fft2(field))
        fft[0, 0] = 0
        print(f"{name} peak: {np.max(fft):.2f}, {mean_name}: {np.mean(fft):.2f}, ratio: {np.max(fft) / np.mean(fft):.2f}")
    print("first-run total activator, last 8 snapshots:", [round(float(h.sum()), 1) for h in hist_first[-8:]])
    print("spike-run total activator, last 8 snapshots:", [round(float(h.sum()), 1) for h in hist_spike[-8:]])
    p_on = float(np.mean(final_A > ka))
    print(f"frac cells > ka: {p_on:.4f}, max > ka: {np.max(final_A) > ka}")
    _, df = analyze_image_autocorrelation(final_A)
    radial = rac, i = _radial_and_dip(final_A)
    peak = second_peak_height(final_A, radial)
    print(f"min radial autocorr: {df['radial_autocorrelation'].min():.4f}")
    print(f"second_peak_height(final_A) = {peak:.3f}  (cutoff {SECOND_PEAK_CUTOFF})")
    print(f"first_dip_depth(final_A) = {first_dip_depth(final_A, radial):.3f}  (needs below -{DIP_MIN_RATIO * dip_ideal(p_on):.3f}, "
          f"{DIP_MIN_RATIO} of the ideal for this ON fraction)")
    print(f"ON fraction = {p_on:.3f}, ceiling = {peak_ceiling(p_on):.3f}, "
          f"normalised score = {peak / peak_ceiling(p_on):.2f} "
          f"(needs above {NORM_CUTOFF}; UNCERTAIN outside {ON_FRAC_MIN} to {ON_FRAC_MAX} ON)")
    n_snap = len(hist_first)
    picks = sorted(set(int(x) for x in np.linspace(n_snap // 4, n_snap - 1, 6)))
    print("second-peak height over time, first run (snapshot index x save_every = step):",
          [(j * SIM_PARAMS["save_every"], round(second_peak_height(hist_first[j]), 3)) for j in picks])
    rac_all = df["radial_autocorrelation"].values
    print(f"NaNs in radial autocorr: {int(np.isnan(rac_all).sum())} of {len(rac_all)}")
    if i is None:
        print("no negative lobe -> no repeating pattern")
    else:
        print(f"first-min idx={i}, value={rac[i]:.3f}, 2nd peak height={np.max(rac[i:]):.3f}")


def _has_dip(field):
    """In: a field.
    Out: True if its radial autocorrelation goes below -DIP_DEPTH and later, at a larger distance, above +DIP_DEPTH.
    The old rule (any value below 0) was true for nearly every field, noise included, so it tested nothing."""
    rac = _radial_values(field)
    low = np.where(rac < -DIP_DEPTH)[0]
    return len(low) > 0 and bool(np.any(rac[low[0]:] > DIP_DEPTH))


def pattern_numbers(field, ka=1.0):
    """In: a field and the level ka above which a cell counts as ON.
    Out: a dictionary with on_fraction, dip_ratio (dip depth divided by the ideal depth) and n_blobs."""
    p = float(np.mean(field > ka))
    return dict(on_fraction=p, dip_ratio=-first_dip_depth(field) / dip_ideal(p), n_blobs=describe_pattern(field, ka)["n_blobs"])


# WARNING: the wedge gate uses only (ba, bi) and never looks at a field, so label_gated agrees with the wedge by
# construction. That agreement is not validation. The gate is a definition taken from the paper (Turing = a stable uniform
# ON state that a wave destabilises). Only label_ungated holds evidence from the simulations.
def apply_wedge_gate(label_ungated, wedge_status):
    """In: the label from the fields and the wedge status of the circuit.
    Out: label_gated."""
    return "IRREGULAR" if label_ungated == "TURING" and wedge_status != "turing_unstable" else label_ungated


def decide_label(final_A, final_A_spike, ref, ka):
    """In: the final activator fields of the random start run and of the spike run, the level that counts as fully ON, and ka.
    Out: (label_ungated, the check that decided)."""
    # Check 1: the random start became uniform and high. cv is the spread divided by the mean.
    cv = np.std(final_A) / (np.mean(final_A) + 1e-10)
    if np.mean(final_A) > ON_MEAN_FRACTION * ref and cv < ON_MAX_CV:
        return "ON", "Check 1 (random start uniform high)"

    # Check 2: the spikes spread until most of the field is ON.
    if np.mean(final_A_spike > SPIKE_ON_LEVEL * ref) > SPIKE_ON_FRACTION:
        return "ON", "Check 2 (spike run fills the field)"

    # Check 3: the random start made a pattern. Some cell must reach ka, where the circuit switches, and the field must vary.
    if np.max(final_A) > ka and np.std(final_A) > PATTERN_MIN_STD and _has_dip(final_A):
        return classify_pattern(final_A, ka), "Check 3 (random-start pattern test)"

    # Check 4: OFF only if both runs died out. One run is not enough, because a circuit can have two possible outcomes.
    if np.max(final_A) < ZERO_TOL and np.max(final_A_spike) < ZERO_TOL:
        return "OFF", "Check 4 (both runs empty)"
    if np.max(final_A) < ZERO_TOL:
        print("BISTABLE: random start died out, spike run sustained activity -> labelled from the spike run")

    # Check 3b: the random start gave no pattern, so look at the spike run.
    if np.mean(final_A_spike) > SPIKE_MIN_MEAN and np.std(final_A_spike) > SPIKE_MIN_STD and _has_dip(final_A_spike):
        return classify_pattern(final_A_spike, ka), "Check 3b (spike-run pattern test)"

    # Check 5: nothing above applied. We say so instead of guessing.
    return "UNCLASSIFIED", "Check 5 (no check could decide)"


def decide_regime(final_A, final_A_spike, sim, conv_random, conv_spike):
    """In: the two final activator fields, the settings from prepare_regime, and whether each run converged.
    Out: a dictionary with label_ungated, label_gated, wedge_status, needs_marginal_rule, decided_by, converged_random,
    converged_spike, converged (both runs did), settled (the same, in the words of the paper's settling rule) and
    label_confident (False when a run did not converge). Unsettled runs are kept."""
    label_ungated, check = decide_label(final_A, final_A_spike, sim["ref"], sim["params"]["act_half_sat"])
    wedge = japi_wedge_info(sim["params"])
    label_gated = apply_wedge_gate(label_ungated, wedge["wedge_status"])
    if label_gated != label_ungated:
        check += f" + wedge gate ({wedge['wedge_status']})"
    converged = bool(conv_random) and bool(conv_spike)
    print(f"decided by {check}; converged: random start {'yes' if conv_random else 'NO'}, "
          f"spike run {'yes' if conv_spike else 'NO'}")
    return dict(label_ungated=label_ungated, label_gated=label_gated, **wedge, decided_by=check,
                converged_random=bool(conv_random), converged_spike=bool(conv_spike),
                converged=converged, settled=converged, label_confident=converged)


# ---------- the classifier ----------
def prepare_regime(act_prod_rate, inh_prod_rate, noise_max=None):
    """In: ba, bi, and the top of the random start range (None means SIM_PARAMS["spike_value"]). noise_max is used only if
    the circuit has no stable ON state, because otherwise the run starts within 5% of that state.
    Out: a dictionary with the circuit, a_ss, ref and the settings of both runs."""
    params = {**BASE_PARAMS, "act_prod_rate": act_prod_rate, "inh_prod_rate": inh_prod_rate}
    # a_ss is the activator level of the uniform ON state. It is 0.0 when the solver finds no such state.
    a_ss, _, _ = fast_stable_steady_state(params, activator_type="juxtacrine")
    if a_ss == 0.0:
        # There is no ON state to start near, so the first run starts from random values between 0 and noise_max.
        spike_value_first = SIM_PARAMS["spike_value"] if noise_max is None else float(noise_max)
        spike_value_second = SIM_PARAMS["spike_value"] * SPIKE_FACTOR
        init_mode_first = "random_uniform_over0"
    else:
        # Start within 5% of the ON state, as in the paper's Methods.
        spike_value_first = a_ss
        spike_value_second = a_ss
        init_mode_first = "random_tight"
    # ref is the level that counts as fully ON in Checks 1 and 2. It must not move with the noise range.
    ref = a_ss if a_ss > 0.0 else NO_ON_STATE_REF
    spike_height = SPIKE_HEIGHT if SPIKE_HEIGHT is not None else act_prod_rate / params["act_decay_rate"]
    kw_first = dict(init_mode=init_mode_first,
                    activator_type="juxtacrine",
                    spike_value=spike_value_first,
                    save_every=SIM_PARAMS["save_every"],
                    nucleation_rate=0)
    kw_second = dict(init_mode="activator_random_spikes",
                     activator_type="juxtacrine",
                     spike_value=spike_value_second,
                     save_every=SIM_PARAMS["save_every"],
                     nucleation_rate=0,
                     set_peak_height=spike_height,
                     n_points=SIM_PARAMS["n_points"])
    return dict(params=params, a_ss=a_ss, ref=ref, spike_height=spike_height, kw_first=kw_first, kw_second=kw_second)


def simulator_args(sim):
    """In: the dictionary from prepare_regime (only its "params" entry is read).
    Out: the arguments that both runs share."""
    return (SIM_PARAMS["Ny"], SIM_PARAMS["Nx"], SIM_PARAMS["steps"], SIM_PARAMS["dt"], SIM_PARAMS["dx"], sim["params"],
            SIM_PARAMS["stopping_threshold"], SIM_PARAMS["min_steps"])


def classify_regime(act_prod_rate, inh_prod_rate, debug=False, save_fields=True, seed=42, noise_max=None):
    """In: ba and bi, whether to print extra numbers, whether to save the final fields, the seed of the random start, and
    the top of the random start range (see prepare_regime).
    Out: the dictionary described in decide_regime. LAST_RUN_INFO holds a copy."""
    np.random.seed(seed)                                 # same random start for the same seed, so a result can be repeated
    sim = prepare_regime(act_prod_rate, inh_prod_rate, noise_max)
    a_ss, ref, params = sim["a_ss"], sim["ref"], sim["params"]

    # The next numbers are only printed. The research plan (Simulations 1 and 2) uses them as starting sizes, but the
    # simulator does not read them.
    print(f"a_ss before threshold: {a_ss}")
    a_th, _, _ = find_unstable_fixed_point(params, activator_type="juxtacrine")
    threshold = a_th if a_th > 0 else None
    if threshold is not None:
        init_amplitude_first = threshold * 0.1
        init_amplitude_second = threshold * 1.5
    else:
        init_amplitude_first = ref / 5
        init_amplitude_second = ref * 2
    print(f"threshold={threshold}, amp1={init_amplitude_first}, amp2={init_amplitude_second}")
    print(f"spike height for the spike run: {sim['spike_height']:g}")

    run_first, run_second = _run_both(simulator_args(sim), sim["kw_first"], sim["kw_second"])
    hist_first, _, final_step_first, _, _ = run_first
    hist_spike, _, final_step_spike, _, _ = run_second
    final_A, final_A_spike = hist_first[-1], hist_spike[-1]
    if save_fields:
        save_run_outputs(act_prod_rate, inh_prod_rate, final_A, final_A_spike, make_png=debug)
    if debug:
        _print_debug(final_A, final_A_spike, hist_first, hist_spike, a_ss, params["act_half_sat"])

    # A run converged if it stopped before the step cap, which means the field had almost stopped changing.
    last_step = SIM_PARAMS["steps"] - 1
    result = decide_regime(final_A, final_A_spike, sim, final_step_first < last_step, final_step_spike < last_step)
    LAST_RUN_INFO.clear()
    LAST_RUN_INFO.update(result)
    return result


def classify_regime_and_return_fields(act_prod_rate, inh_prod_rate):
    """In: ba and bi.
    Out: the final activator and inhibitor fields of one run that starts near the ON state. No label."""
    params = {**BASE_PARAMS, "act_prod_rate": act_prod_rate, "inh_prod_rate": inh_prod_rate}
    a_ss, _, _ = fast_stable_steady_state(params, activator_type="juxtacrine")
    A_hist, I_hist, _, _, _ = run_coupled_hex(
        *simulator_args({"params": params}),
        init_mode="random_tight",
        activator_type="juxtacrine",
        spike_value=a_ss,
        save_every=SIM_PARAMS["save_every"]
    )
    return A_hist[-1], I_hist[-1]


if __name__ == "__main__":
    # The test set for the spike height: a Turing control (5,5), circuits where only the spike run keeps a pattern (5,14)
    # (5,16) (3,4), two where the runs disagreed (8,6) (10,8), and two sparse ones (4,10) (10,32).
    # To compare spike heights, change SPIKE_HEIGHT in constants.py.
    CIRCUIT_LIST = [(5, 5), (5, 14), (5, 16), (3, 4), (8, 6), (10, 8), (4, 10), (10, 32)]
    ap = argparse.ArgumentParser()
    ap.add_argument("--settle-rule", choices=sorted(SETTLE_RULES), default=SETTLE_RULE)
    ap.add_argument("--cap", type=int, default=STEP_CAP)
    args = ap.parse_args()
    set_settling(args.settle_rule, args.cap)
    results = {}
    for ba, bi in CIRCUIT_LIST:
        print("\n" + "=" * 70 + f"\nba={ba}, bi={bi}   (SPIKE_HEIGHT = {SPIKE_HEIGHT})\n" + "=" * 70)
        try:
            results[(ba, bi)] = classify_regime(float(ba), float(bi), debug=True)
        except Exception as e:                           # one crash should not lose the other runs
            results[(ba, bi)] = f"ERROR: {type(e).__name__}: {e}"
        print(f"ba={ba}, bi={bi} -> {results[(ba, bi)]}")
    print("\n" + "=" * 70 + f"\nSUMMARY   (SPIKE_HEIGHT = {SPIKE_HEIGHT})\n" + "=" * 70)
    for (ba, bi), regime in results.items():
        if isinstance(regime, dict):
            regime = (f"ungated {regime['label_ungated']}, gated {regime['label_gated']}, wedge {regime['wedge_status']}, "
                      f"converged {regime['converged']}")
        print(f"ba={ba:>3}, bi={bi:>3} -> {regime}")
