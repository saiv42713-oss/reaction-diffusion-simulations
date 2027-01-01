"""
How many labels change with the paper's settling rule, and with its shorter step cap?

  caffeinate -i python3 settle_compare.py --jobs 8                  20 points of labelled_v2.csv, same start as the old labels
  caffeinate -i python3 settle_compare.py --jobs 8 --noise-max 2 --out settle_compare_noise2.csv     the paper's 2D start

Each point is simulated once to 50,000 steps without stopping. A settling rule only decides when to stop looking, so all
four cases below are read from the same run: old and paper rule, each with a cap of 50,000 and of 5,000 steps.
Unsettled runs are kept with settled = False. Finished points are skipped, so the script can be stopped and restarted.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import contextlib
import csv
import io
from multiprocessing import Pool

import numpy as np

import classify_regime as cr
import constants
from label_columns import read_labelled

CASES = [("old", 50000), ("paper", 50000), ("old", 5000), ("paper", 5000)]      # the first one is what we compare with
EVERY = 200             # the smaller of the two saving gaps. The other one, 1,000, is a multiple of it


def stop_index(change, rule, cap):
    """In: a function that gives the mean change per cell between two snapshots, the rule, and the cap.
    Out: (the number of the snapshot the run would have returned, True if it settled). Snapshot k is taken at step 200 k."""
    gap, least = constants.SETTLE_RULES[rule]["save_every"] // EVERY, constants.SETTLE_RULES[rule]["min_steps"]
    last = (cap - 1) // EVERY // gap * gap
    for k in range(gap, last + 1, gap):
        if k * EVERY > least and change(k - gap, k) < constants.STOPPING:
            return k, True
    return last, False


def compare_point(job):
    """In: (ba, bi, old label, seed, noise_max, cap of the simulation). Out: one row with a label for every case."""
    ba, bi, old_label, seed, noise_max, longest = job
    cr.set_settling("paper", longest)
    cr.SIM_PARAMS["stopping_threshold"] = -1.0           # never stop early, the rules are applied afterwards
    row = dict(ba=ba, bi=bi, noise_max=noise_max, label_in_v2=old_label)
    with contextlib.redirect_stdout(io.StringIO()):
        np.random.seed(seed)
        sim = cr.prepare_regime(ba, bi, noise_max)
        runs = [cr.run_coupled_hex(*cr.simulator_args(sim), **sim[k])[:2] for k in ("kw_first", "kw_second")]
        for rule, cap in CASES:
            ends = []
            for A, I in runs:
                def change(j, k):
                    """In: two snapshot numbers. Out: the mean change per cell between them. Entry 0 of A is the start."""
                    return (np.abs(A[k + 1] - A[j + 1]).sum() + np.abs(I[k + 1] - I[j + 1]).sum()) / (2 * A[0].size)
                k, settled = stop_index(change, rule, min(cap, longest))
                ends.append((A[k + 1], settled, k * EVERY))
            (first, first_settled, first_step), (second, second_settled, second_step) = ends
            res = cr.decide_regime(first, second, sim, first_settled, second_settled)
            name = f"{rule}_{cap}"
            row.update({f"label_{name}": res["label_ungated"], f"settled_{name}": res["settled"],
                        f"steps_{name}": f"{first_step}/{second_step}"})
    return row


def main():
    """In: the command line. Out: nothing. Writes the csv file and prints how many labels change."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", type=int, default=20)            # given by Sai in the request
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)              # the seed of the old labels
    ap.add_argument("--noise-max", type=float, default=constants.OLD_START_NOISE_MAX)
    ap.add_argument("--longest", type=int, default=50000, help="only for a quick test of this script")
    ap.add_argument("--out", default="settle_compare.csv")
    a = ap.parse_args()
    known = [r for r in read_labelled("labelled_v2.csv") if r["label_ungated"]]
    sample = [known[int(i * len(known) / a.points)] for i in range(a.points)]        # evenly spread, nothing picked by hand
    rows = []
    if os.path.exists(a.out):
        with open(a.out, newline="") as f:
            rows = list(csv.DictReader(f))
        if any(float(r["noise_max"]) != a.noise_max for r in rows):
            ap.error(f"{a.out} was made with another noise range")
    done = {(float(r["ba"]), float(r["bi"])) for r in rows}
    jobs = [(float(r["ba"]), float(r["bi"]), r["label_ungated"], a.seed, a.noise_max, a.longest) for r in sample
            if (float(r["ba"]), float(r["bi"])) not in done]
    print(f"{len(sample)} points, {len(jobs)} to run on {a.jobs} worker(s)", flush=True)
    with Pool(a.jobs) as pool:
        for n, row in enumerate(pool.imap_unordered(compare_point, jobs), 1):
            rows.append(row)
            with open(a.out, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(row))
                w.writeheader()
                w.writerows(rows)
            print(f"[{n}/{len(jobs)}] ba={row['ba']:g} bi={row['bi']:g}  " + "  ".join(
                f"{r}_{c}: {row[f'label_{r}_{c}']}{'' if row[f'settled_{r}_{c}'] else ' (not settled)'}" for r, c in CASES), flush=True)
    print(f"\nlabels that differ from the old rule with a cap of 50,000, of {len(rows)} points:")
    for r, c in CASES[1:]:
        print(f"  {r} rule, cap {c}: {sum(x[f'label_{r}_{c}'] != x['label_old_50000'] for x in rows)} changed, "
              f"{sum(str(x[f'settled_{r}_{c}']) == 'True' for x in rows)} settled")
    print(f"  (old rule, cap 50000: {sum(str(x['settled_old_50000']) == 'True' for x in rows)} settled, and "
          f"{sum(x['label_old_50000'] != x['label_in_v2'] for x in rows)} labels differ from labelled_v2.csv)")


if __name__ == "__main__":
    main()
