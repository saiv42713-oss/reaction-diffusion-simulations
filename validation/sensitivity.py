"""
What happens to the labels if a constant without a source is 25% smaller or larger?

  python3 sensitivity.py                                               saved fields only, no simulation, under 1 minute
  caffeinate -i python3 sensitivity.py --make-fields --jobs 8          simulate the points of labelled_v2.csv without saved fields
  caffeinate -i python3 sensitivity.py --simulate SPIKE_HEIGHT --jobs 8     also N_SPIKES or GRID: 20 points, each value simulated
  python3 sensitivity.py --spike-fields spike_pilot_h10                constants of spike_test.py, on fields from --save-fields

Only constants used after the simulation can be tested on saved fields. The labels compared are the ungated ones.
A constant that changes no label needs no further defence on these points. More than 5% changed means it needs a source.
Writes sensitivity.csv.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import contextlib
import csv
import glob
import io
import re
from multiprocessing import Pool

import numpy as np

import classify_regime as cr
import constants
import wedge_gate
from label_columns import read_labelled, wedge_columns

HERE = os.path.dirname(os.path.abspath(__file__))
NEW_FIELDS = os.path.join(HERE, "sensitivity_fields")
CHANGE = 0.25            # given by Sai in the request
IMPORTANT = 0.05         # given by Sai in the request
FIELD_CONSTANTS = ["ON_MEAN_FRACTION", "ON_MAX_CV", "SPIKE_ON_LEVEL", "SPIKE_ON_FRACTION", "PATTERN_MIN_STD", "SPIKE_MIN_MEAN",
                   "SPIKE_MIN_STD", "ZERO_TOL", "NO_ON_STATE_REF", "ON_FRAC_MIN", "ON_FRAC_MAX", "DIP_MIN_RATIO", "DIP_DEPTH",
                   "PEAK_FROM", "PEAK_TO"]
WEDGE_CONSTANTS = ["WAVE_POINTS", "ROOT_GRID_POINTS"]
SPIKE_CONSTANTS = ["ON_LEVEL", "UNIFORM_FRAC", "SIZE_AGREE", "GROWTH_MIN", "MIN_BLOB_CELLS"]      # names inside spike_test.py
SIMULATED = ["SPIKE_HEIGHT", "N_SPIKES", "GRID"]


def saved_fields():
    """In: nothing. Out: a dictionary from (ba, bi) to the newest saved (random start field, spike run field)."""
    paths = {}
    for pattern in ("labeling_set*/fields/*.npz", "classify_outputs/*.npz", "sensitivity_fields/*.npz"):
        for path in sorted(glob.glob(os.path.join(HERE, pattern)), key=os.path.basename):
            m = re.match(r"ba([\d.]+)_bi([\d.]+?)(_\d{4}-\d\d-\d\d)?\.npz$", os.path.basename(path))
            if m:
                paths[(float(m[1]), float(m[2]))] = path
    out = {}
    for key, path in paths.items():
        with np.load(path, allow_pickle=True) as d:
            out[key] = (d["final_A"], d["final_A_spike"])
    return out


def field_labels(fields):
    """In: the result of saved_fields. Out: the ungated label of every point with the current constants."""
    out = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for (ba, bi), (A, S) in fields.items():
            out[(ba, bi)] = cr.decide_label(A, S, cr.prepare_regime(ba, bi)["ref"], 1.0)[0]
    return out


@contextlib.contextmanager
def changed(module, name, value):
    """In: a module, the name of a constant and a value. Out: nothing. The value holds inside the with block only."""
    old = getattr(module, name)
    setattr(module, name, value)
    try:
        yield
    finally:
        setattr(module, name, old)


def try_values(module, name, labels_now, count, points):
    """In: a module, a constant, the present labels, a function that works the labels out again, and the points of
    labelled_v2.csv. Out: one row of the table."""
    value = getattr(module, name)
    row = dict(constant=name, value=value)
    for side, factor in (("low", 1 - CHANGE), ("high", 1 + CHANGE)):
        new = int(round(value * factor)) if isinstance(value, int) else value * factor
        with changed(module, name, new):
            again = count()
        moved = [k for k in labels_now if again[k] != labels_now[k]]
        row.update({f"value_{side}": round(new, 6), f"changed_{side}": len(moved),
                    f"changed_in_v2_{side}": sum(k in points for k in moved),
                    f"moves_{side}": "; ".join(f"({k[0]:g}, {k[1]:g}) {labels_now[k]} to {again[k]}" for k in moved[:4])})
    row.update(tested=len(labels_now), tested_in_v2=sum(k in points for k in labels_now))
    return row


def table():
    """In: nothing. Out: the rows of sensitivity.csv."""
    points = {(float(r["ba"]), float(r["bi"])) for r in read_labelled(os.path.join(HERE, "labelled_v2.csv"))}
    fields = saved_fields()
    now = field_labels(fields)
    rows = [try_values(cr, name, now, lambda: field_labels(fields), points) for name in FIELD_CONSTANTS]

    def status():
        """In: nothing. Out: the wedge status of every point with the present constants."""
        return {k: wedge_columns(*k)["wedge_status"] for k in points}

    before = status()
    return rows + [try_values(wedge_gate, name, before, status, points) for name in WEDGE_CONSTANTS]


def print_table(rows):
    """In: the rows. Out: nothing. Prints the table and the two lists."""
    print(f"{'constant':18s} {'value':>8s}  changed at -25% and +25%   tested   of these in labelled_v2.csv")
    for r in rows:
        print(f"{r['constant']:18s} {r['value']:8g}  {r['changed_low']:6d} {r['changed_high']:6d}              {r['tested']:4d}     "
              f"{r['changed_in_v2_low']} and {r['changed_in_v2_high']} of {r['tested_in_v2']}")
        for side in ("low", "high"):
            if r[f"moves_{side}"]:
                print(f"      {side}: {r[f'moves_{side}']}")
    # The larger of two shares: of all tested points, and of the tested points that are in labelled_v2.csv.
    worst = {r["constant"]: max(max(r["changed_low"], r["changed_high"]) / r["tested"],
                                max(r["changed_in_v2_low"], r["changed_in_v2_high"]) / max(r["tested_in_v2"], 1)) for r in rows}
    print("\nno label changes:", ", ".join(k for k, v in worst.items() if v == 0) or "none")
    print("up to 5% change:", ", ".join(f"{k} ({v:.0%})" for k, v in worst.items() if 0 < v <= IMPORTANT) or "none")
    print("more than 5% change:", ", ".join(f"{k} ({v:.0%})" for k, v in worst.items() if v > IMPORTANT) or "none")
    n = max(r["tested_in_v2"] for r in rows if r["constant"] in FIELD_CONSTANTS)
    print(f"\nOnly {n} of the 199 points in labelled_v2.csv have saved fields. For the rest run --make-fields first.")
    print("Need a simulation (--simulate):", ", ".join(SIMULATED))


def make_field(point):
    """In: (ba, bi). Out: the same. Simulates the point and saves both final fields."""
    ba, bi = point
    with contextlib.redirect_stdout(io.StringIO()):
        np.random.seed(42)
        sim = cr.prepare_regime(ba, bi)
        runs = [cr.run_coupled_hex(*cr.simulator_args(sim), **sim[k]) for k in ("kw_first", "kw_second")]
    np.savez_compressed(os.path.join(NEW_FIELDS, f"ba{ba:g}_bi{bi:g}.npz"), final_A=runs[0][0][-1], final_A_spike=runs[1][0][-1],
                        steps_random=runs[0][2], steps_spike=runs[1][2], settle_rule=constants.SETTLE_RULE)
    return point


def simulate_point(job):
    """In: (ba, bi, the name of a constant). Out: ba, bi, and the labels at -25%, at the present value and at +25%."""
    ba, bi, name = job
    labels = []
    for factor in (1 - CHANGE, 1.0, 1 + CHANGE):
        value = getattr(constants, name) * factor
        with contextlib.redirect_stdout(io.StringIO()):
            if name == "SPIKE_HEIGHT":
                cr.SPIKE_HEIGHT = value
            elif name == "N_SPIKES":
                cr.SIM_PARAMS["n_points"] = int(round(value))
            else:
                cr.SIM_PARAMS.update(Ny=int(round(value)), Nx=int(round(value)))
            labels.append(cr.classify_regime(ba, bi, save_fields=False)["label_ungated"])
    return dict(ba=ba, bi=bi, constant=name, label_low=labels[0], label_now=labels[1], label_high=labels[2])


def simulate(name, jobs, n_points):
    """In: a constant, the number of workers and of points. Out: nothing. Writes sensitivity_<name>.csv after every point."""
    known = [r for r in read_labelled(os.path.join(HERE, "labelled_v2.csv")) if r["label_ungated"]]
    sample = [known[int(i * len(known) / n_points)] for i in range(n_points)]
    rows, path = [], f"sensitivity_{name}.csv"
    with Pool(jobs) as pool:
        for row in pool.imap_unordered(simulate_point, [(float(r["ba"]), float(r["bi"]), name) for r in sample]):
            rows.append(row)
            write(path, rows)
            print(f"[{len(rows)}/{n_points}] ba={row['ba']:g} bi={row['bi']:g}  "
                  f"{row['label_low']} / {row['label_now']} / {row['label_high']}", flush=True)
    print(f"{name}: {sum(r['label_low'] != r['label_now'] for r in rows)} labels change at -25% and "
          f"{sum(r['label_high'] != r['label_now'] for r in rows)} at +25%, of {len(rows)}. Saved {path}")


def spike_table(folder):
    """In: a folder with fields saved by spike_test.py. Out: the rows for the constants of that script. A result is the two
    outcome tags and whether the TURING and the IRREGULAR expectation hold. Whether the runs had settled is ignored here."""
    import spike_test as st
    fields = {}
    for path in glob.glob(os.path.join(folder, "spike2_ba*_bi*_N*.npy")):
        m = re.search(r"ba([\d.]+)_bi([\d.]+)_N(\d+)\.npy$", path)
        fields.setdefault((float(m[1]), float(m[2])), {})[int(m[3])] = np.load(path)
    fields = {k: v for k, v in fields.items() if len(v) == 2}
    if not fields:
        raise SystemExit(f"no pairs of fields in {folder}. Run spike_test.py with --save-fields {folder}")

    def outcomes():
        """In: nothing. Out: the result of every point with the present constants."""
        out = {}
        for (ba, bi), pair in fields.items():
            with contextlib.redirect_stdout(io.StringIO()):
                a_ss = cr.prepare_regime(ba, bi)["a_ss"]
            res = []
            for n in sorted(pair):
                tag, info = st.classify_spike(pair[n], a_ss if a_ss > 0 else ba)
                res.append(dict(info, tag=tag, converged=True, r_eq=st.blob_radius(info["largest"])))
            out[(ba, bi)] = "/".join([r["tag"] for r in res] + [st.verdict(x, *res)[0] for x in ("TURING", "IRREGULAR")])
        return out

    now = outcomes()
    return [try_values(st, name, now, outcomes, set(now)) for name in SPIKE_CONSTANTS]


def write(path, rows):
    """In: a file name and rows. Out: nothing."""
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    """In: the command line. Out: nothing."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-fields", action="store_true")
    ap.add_argument("--simulate", choices=SIMULATED)
    ap.add_argument("--spike-fields")
    ap.add_argument("--points", type=int, default=20)
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    if a.simulate:
        simulate(a.simulate, a.jobs, a.points)
    elif a.make_fields:
        os.makedirs(NEW_FIELDS, exist_ok=True)
        have = saved_fields()
        todo = [k for k in ((float(r["ba"]), float(r["bi"])) for r in read_labelled("labelled_v2.csv")) if k not in have]
        print(f"{len(todo)} points to simulate on {a.jobs} worker(s). Finished points are skipped on a restart.", flush=True)
        with Pool(a.jobs) as pool:
            for n, k in enumerate(pool.imap_unordered(make_field, todo), 1):
                print(f"[{n}/{len(todo)}] ba={k[0]:g} bi={k[1]:g}", flush=True)
    elif a.spike_fields:
        rows = spike_table(a.spike_fields)
        write("sensitivity_spike_test.csv", rows)
        for r in rows:
            print(f"{r['constant']:15s} {r['value']:g}: {r['changed_low']} and {r['changed_high']} of {r['tested']} results change")
    else:
        rows = table()
        write("sensitivity.csv", rows)
        print_table(rows)


if __name__ == "__main__":
    main()
