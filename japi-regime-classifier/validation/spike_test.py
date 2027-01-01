"""
The central spike test (T5), version 2. All cells start OFF except one activator spike in the middle. We let the field
settle and look at what the spike became. The test follows the paper's Methods (Defining Patterning Regimes).

  python3 spike_test.py points.csv spike_results_v2.csv --sizes 100 200 --max-steps 200000 --jobs 8

The points file needs ba, bi and the columns label_ungated and label_gated (an old file with "label" is also read, see
label_columns.py). Each point gets two verdicts, one per label: verdict_ungated and verdict_gated. The gated label comes
partly from the wedge, so verdict_gated tests the wedge as much as the classifier. Each point is run on two grid sizes.
The outcome tags are:
  single_domain  one blob that does not touch the edge
  multi_domain   two or more blobs
  uniform        more than 80% of the cells are ON
  edge_limited   one blob that touches the edge, so we cannot tell how far it would have grown
  vanished       nothing is left above the ON level

An IRREGULAR point matches if the spike became one blob of the same size on both grids.
A TURING point matches if it became many blobs, and the bigger grid has at least 2.5 times as many.
The results also have two ON columns, on_fraction_rule and on_edge_rule (see on_columns). They change no tag and no verdict.
--show-start prints the starting fields without running anything.
--min-steps N (off by default) forbids the stopping rule to stop a run before step N. The rule averages the change over the whole
grid, so one small spot that is still changing can look settled. With --save-fields it also saves a table of max A and mean A
every 5,000 steps (spike2_..._trace.csv), which summarize_trace.py reads.
A run that has not settled gets the verdict not_converged. It is never counted as a match or a mismatch.

Version 1 also put inhibitor into the middle cell, which could kill the spike, so its results are not valid.
"""
import os
# One math thread per worker, because every core already has a worker. Must be set before numpy loads.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import csv
import math
from collections import Counter
from multiprocessing import Pool, cpu_count

import numpy as np

import constants
# The circuit, the zero level, the blob finder and the speed switch are shared with the classifier, so they cannot drift apart.
from classify_regime import BASE_PARAMS, MIN_BLOB_CELLS, USE_FAST_SIM, ZERO_TOL, _hex_blobs as hex_blobs
from constants import DT, DX, SETTLE_RULE, SETTLE_RULES
from fast_sim import HexJuxtacrineStepper
from finding_steady_states import fast_stable_steady_state
from label_columns import LABEL_FIELDS, read_labelled
from simulation_2D import _build_hex_neighbor_arrays, _vectorized_step

# Short names for the numbers in constants.py, where their sources are given.
STOP, DEFAULT_MAX_STEPS, DEFAULT_SIZES = constants.STOPPING, constants.SPIKE_TEST_MAX_STEPS, constants.SPIKE_TEST_SIZES
ON_LEVEL, UNIFORM_FRAC = constants.SPIKE_TEST_ON_LEVEL, constants.SPIKE_TEST_UNIFORM
SIZE_AGREE, GROWTH_MIN = constants.SPIKE_TEST_SIZE_AGREE, constants.SPIKE_TEST_GROWTH
TRACE_EVERY = 5000       # given by Sai in the request. Decides nothing, it only sets how often --min-steps runs are written down


def blob_radius(n_cells):
    """In: the number of cells in a blob.
    Out: the radius of a circle with the same area. One hex cell has the area sqrt(3)/2."""
    return math.sqrt(n_cells * math.sqrt(3) / 2 / math.pi)


def on_columns(final_A, ref):
    """In: the final activator field and the activator level that counts as fully ON.
    Out: a dictionary with two answers to "is this field all ON". A cell is ON above half of that level.
      on_fraction_rule  more than UNIFORM_FRAC of all cells are ON (the rule in use, the same 0.8 as SPIKE_ON_FRACTION)
      on_edge_rule      every cell on all four edges is ON. The paper says "propagation until the edges of the field"
      edges_reached     how many of the four edges have at least one ON cell. A Turing pattern reaches all four as well"""
    on = final_A > ON_LEVEL * ref
    edges = (on[0], on[-1], on[:, 0], on[:, -1])
    return dict(on_fraction_rule=bool(on.mean() > UNIFORM_FRAC), on_edge_rule=all(bool(e.all()) for e in edges),
                edges_reached=sum(bool(e.any()) for e in edges))


def starting_field(ba, N, spike_height=None):
    """In: ba, the grid size N and the spike height (None means ba/da).
    Out: the starting activator and inhibitor fields. One cell in the middle has the spike, all others are 0."""
    A, I = np.zeros((N, N)), np.zeros((N, N))
    # math: production is at most ba, so A cannot stay above ba/da
    A[N // 2, N // 2] = float(spike_height) if spike_height else float(ba) / BASE_PARAMS["act_decay_rate"]
    return A, I


def show_start(points, sizes, spike_height):
    """In: the points, the grid sizes and the spike height. Out: nothing. Prints what is in the starting fields."""
    for ba, bi, _ in points:
        for N in sizes:
            A, I = starting_field(ba, N, spike_height)
            cells = [(int(r), int(c)) for r, c in np.argwhere(A > 0)]
            print(f"ba={ba:g} bi={bi:g} N={N}: {len(cells)} spike, height {A.max():g}, (row, column) {cells}, "
                  f"cells with inhibitor {int((I > 0).sum())}")


def classify_spike(final_A, ref):
    """In: the final activator field and the activator level that counts as fully ON.
    Out: the outcome tag, and a dictionary with the numbers behind it."""
    ny, nx = final_A.shape
    if final_A.max() < ZERO_TOL:
        return "vanished", dict(n_blobs=0, largest=0, frac_on=0.0, touches_edge=False)
    on = final_A > ON_LEVEL * ref
    frac = float(on.mean())
    blobs = [b for b in hex_blobs(on) if len(b) >= MIN_BLOB_CELLS]
    largest = max((len(b) for b in blobs), default=0)
    touches = any(r in (0, ny - 1) or c in (0, nx - 1) for b in blobs for r, c in b)
    info = dict(n_blobs=len(blobs), largest=largest, frac_on=frac, touches_edge=bool(touches))
    if frac > UNIFORM_FRAC:
        return "uniform", info
    if not blobs:
        return "vanished", info
    if len(blobs) >= 2:
        return "multi_domain", info
    return ("edge_limited" if touches else "single_domain"), info


def make_stepper(A, I, params):
    """In: the starting fields and the circuit.
    Out: a function. Each call moves the fields forward by one step and returns them."""
    if USE_FAST_SIM:
        fast = HexJuxtacrineStepper(A, I, DT, DX, params)

        def step():
            """In: nothing.
            Out: the two fields after one more step, from fast_sim.py."""
            fast.step()
            return fast.A, fast.I
    else:
        nbr = _build_hex_neighbor_arrays(*A.shape)
        fields = [A, I]

        def step():
            """In: nothing.
            Out: the two fields after one more step, from the lab's simulation_2D.py."""
            fields[:] = _vectorized_step(*fields, DT, DX, params, "juxtacrine", *nbr)
            return fields
    return step


def run_point(ba, bi, N, max_steps, spike_height=None, rule=SETTLE_RULE, min_steps=None, trace=None):
    """In: the circuit, the grid size N, the step cap, the spike height (None means ba/da), the settling rule, the first step at
    which the rule may stop the run (None means the rule's own value), and a list to fill with (step, max A, mean A), or None.
    Out: the final activator field, and a dictionary with the tag and the numbers behind it."""
    params = {**BASE_PARAMS, "act_prod_rate": float(ba), "inh_prod_rate": float(bi)}
    try:
        a_ss, _, _ = fast_stable_steady_state(params, activator_type="juxtacrine")
    except Exception:
        a_ss = 0.0
    highest = float(ba) / params["act_decay_rate"]           # math: production is at most ba, so A cannot stay above ba/da
    ref = float(a_ss) if a_ss > 0 else highest
    A, I = starting_field(ba, N, spike_height)               # one activator spike and no inhibitor
    height = float(A.max())
    advance = make_stepper(A, I, params)
    prevA, prevI = A.copy(), I.copy()
    save_every = SETTLE_RULES[rule]["save_every"]
    min_steps = SETTLE_RULES[rule]["min_steps"] if min_steps is None else min_steps
    step, converged = 0, False
    for step in range(max_steps):
        A, I = advance()
        if trace is not None and step % TRACE_EVERY == 0:
            trace.append((step, float(A.max()), float(A.mean())))
        if step % save_every == 0:
            # Copy first, so that numpy adds up the cells in the same order with either simulator.
            nowA, nowI = A.copy(), I.copy()
            diff = (np.abs(nowA - prevA).sum() + np.abs(nowI - prevI).sum()) / (2 * N * N)
            prevA, prevI = nowA, nowI
            if step > min_steps and diff < STOP:
                converged = True
                break
    final_A = A.copy()
    if trace is not None and trace[-1][0] != step:
        trace.append((step, float(final_A.max()), float(final_A.mean())))
    tag, info = classify_spike(final_A, ref)
    info.update(on_columns(final_A, ref))
    info.update(tag=tag, steps=int(step), converged=converged, ref=ref, spike_height=height,
                r_eq=blob_radius(info["largest"]))
    return final_A, info


def verdict(label, small, big):
    """In: the classifier's label, and the results on the small and on the big grid.
    Out: the verdict (not_converged if either run did not settle, no_label if the label is empty or has no spike rule), and
    True if the spike became one blob of the same size on both grids."""
    size_limited = (small["tag"] == "single_domain" and big["tag"] == "single_domain"
                    and abs(small["r_eq"] - big["r_eq"]) <= SIZE_AGREE * max(big["r_eq"], 1e-9))
    if not (small["converged"] and big["converged"]):
        return "not_converged", size_limited
    spreads = (small["tag"] == "multi_domain" and big["tag"] == "multi_domain"
               and big["n_blobs"] >= GROWTH_MIN * small["n_blobs"])
    expected = {"IRREGULAR": size_limited, "TURING": spreads}
    if label not in expected:
        return "no_label", size_limited
    return ("match" if expected[label] else "mismatch"), size_limited


def _point(args):
    """In: one point with its settings.
    Out: one row of the results file."""
    ba, bi, labels, sizes, max_steps, spike_height, save_dir, rule, min_steps = args
    # math: the inhibitor spreads about sqrt(Di/db) cells before it decays. We give the blob radius in this unit.
    inhibitor_range = math.sqrt(BASE_PARAMS["inh_diffusion"] / BASE_PARAMS["inh_decay_rate"])
    res = {}
    for N in sizes:
        trace = [] if save_dir and min_steps is not None else None
        final, info = run_point(ba, bi, N, max_steps, spike_height, rule, min_steps, trace)
        res[N] = info
        if save_dir:
            np.save(os.path.join(save_dir, f"spike2_ba{ba:g}_bi{bi:g}_N{N}.npy"), final)
        if trace:
            with open(os.path.join(save_dir, f"spike2_ba{ba:g}_bi{bi:g}_N{N}_trace.csv"), "w", newline="") as f:
                csv.writer(f).writerows([("step", "max_A", "mean_A"), *trace])
    small, big = res[sizes[0]], res[sizes[1]]
    v_ungated, size_limited = verdict(labels["label_ungated"], small, big)
    v_gated, _ = verdict(labels["label_gated"], small, big)
    return dict(ba=ba, bi=bi, **labels, verdict_ungated=v_ungated, verdict_gated=v_gated, size_limited=size_limited,
                tag_small=small["tag"], tag_big=big["tag"],
                n_blobs_small=small["n_blobs"], n_blobs_big=big["n_blobs"],
                r_eq_small=round(small["r_eq"], 2), r_eq_big=round(big["r_eq"], 2),
                r_over_lambda_big=round(big["r_eq"] / inhibitor_range, 2), frac_on_big=round(big["frac_on"], 3),
                **{f"{k}_{name}": r[k] for k in ("on_fraction_rule", "on_edge_rule", "edges_reached")
                   for name, r in (("small", small), ("big", big))},
                steps_small=small["steps"], steps_big=big["steps"],
                converged_small=small["converged"], converged_big=big["converged"],
                settled=small["converged"] and big["converged"], settle_rule=rule,
                spike_height=round(small["spike_height"], 3), **({} if min_steps is None else {"min_steps": min_steps}))


def main():
    """In: the command line.
    Out: nothing. Writes the results file after every point and prints the counts."""
    ap = argparse.ArgumentParser()
    ap.add_argument("points")
    ap.add_argument("out", nargs="?", default="spike_results_v2.csv")
    ap.add_argument("--sizes", type=int, nargs=2, default=DEFAULT_SIZES)
    ap.add_argument("--max-steps", "--cap", type=int, default=DEFAULT_MAX_STEPS)
    ap.add_argument("--min-steps", type=int, default=None, help="never stop before this step (default: off, the settling rule decides)")
    ap.add_argument("--settle-rule", choices=sorted(SETTLE_RULES), default=SETTLE_RULE)
    ap.add_argument("--spike-height", "--spike-value", type=float, default=None, help="height of the one spike, default ba/da")
    ap.add_argument("--show-start", action="store_true", help="print the starting fields and stop")
    ap.add_argument("--save-fields", default=None)
    ap.add_argument("--jobs", type=int, default=max(1, cpu_count() - 1))
    a = ap.parse_args()
    if a.min_steps is not None and not 0 <= a.min_steps < a.max_steps:
        ap.error(f"--min-steps must be at least 0 and below --max-steps ({a.max_steps})")
    pts = [(float(r["ba"]), float(r["bi"]), {k: r[k] for k in LABEL_FIELDS}) for r in read_labelled(a.points)]
    if a.show_start:
        return show_start(pts, a.sizes, a.spike_height)
    if a.save_fields:
        os.makedirs(a.save_fields, exist_ok=True)
    if "v1" in os.path.basename(a.out) or os.path.exists(a.out):
        ap.error(f"{a.out} already exists or is a version 1 file. Choose another output name.")
    jobs = [(ba, bi, lab, a.sizes, a.max_steps, a.spike_height, a.save_fields, a.settle_rule, a.min_steps)
            for ba, bi, lab in pts]
    print(f"{len(jobs)} points on {a.jobs} worker(s)", flush=True)
    rows = []
    with Pool(a.jobs) as pool:
        for k, row in enumerate(pool.imap(_point, jobs), 1):
            rows.append(row)
            print(f"[{k}/{len(jobs)}] ba={row['ba']:g} bi={row['bi']:g} -> {row['tag_small']} / {row['tag_big']}  "
                  f"ungated {row['label_ungated'] or 'unknown'}: {row['verdict_ungated']}  "
                  f"gated {row['label_gated'] or 'unknown'}: {row['verdict_gated']}", flush=True)
            with open(a.out, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    print("\nlabel and verdict counts:")
    for kind in ("ungated", "gated"):
        for (lab, v), n in sorted(Counter((r[f"label_{kind}"] or "unknown", r[f"verdict_{kind}"]) for r in rows).items()):
            print(f"  {kind:8s} {lab:12s} {v:14s} {n}")


if __name__ == "__main__":
    main()
