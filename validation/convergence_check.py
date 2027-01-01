"""
Do the results change if a run gets more steps?

Takes 5 TURING and 5 IRREGULAR points (by label_gated), runs each once for 200,000 steps, and looks at the same run after
50,000, 100,000 and 200,000 steps. Reports the ungated label, the dip ratio and the number of blobs at each length.

  python3 convergence_check.py --jobs 8

An unchanged label is evidence only if the run had converged at both lengths. Otherwise the field was still moving, and the
evidence column says no_evidence. The gated label is saved but not judged, because outside the wedge it can never be TURING.

Writes convergence_results_v2.csv after every point. Finished points are skipped, so it can be stopped and restarted.
The old convergence_results.csv is kept. None of its 20 runs had converged, so it is not evidence that labels are stable.
"""
import os
# One math thread per worker, because every core already has a worker. Must be set before numpy loads.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import contextlib
import csv
import io
from multiprocessing import Pool, cpu_count

import numpy as np

import classify_regime as cr
import constants
from label_columns import LABEL_FIELDS, read_labelled

OUT = "convergence_results_v2.csv"
FIELDS = ["ba", "bi", "seed", "steps"] + LABEL_FIELDS + ["decided_by", "measured_on", "on_fraction", "dip_ratio", "n_blobs",
          "converged_random", "converged_spike", "converged", "label_confident", "settled", "settle_rule", "evidence"]
PER_LABEL, LENGTHS = constants.CONVERGENCE_PER_LABEL, constants.CONVERGENCE_LENGTHS     # sources in constants.py


def _work(job):
    """In: (ba, bi, seed, the list of lengths, the settling rule).
    Out: one row per length."""
    ba, bi, seed, lengths, rule = job
    cr.set_settling(rule, max(lengths))
    every, ka = cr.SIM_PARAMS["save_every"], cr.BASE_PARAMS["act_half_sat"]
    rows = []
    with contextlib.redirect_stdout(io.StringIO()):
        np.random.seed(seed)
        sim = cr.prepare_regime(float(ba), float(bi))
        runs = [cr.run_coupled_hex(*cr.simulator_args(sim), **sim[k]) for k in ("kw_first", "kw_second")]
        for steps in lengths:
            # Entry 0 of the history is the start. One snapshot per save_every steps follows, the first at step 0.
            # So this is exactly the field that a run with this step cap would have returned.
            fields = [run[0][min((steps - 1) // every + 1, len(run[0]) - 1)] for run in runs]
            conv = [run[2] < steps - 1 for run in runs]
            res = cr.decide_regime(*fields, sim, *conv)
            which = 1 if "Check 3b" in res["decided_by"] else 0
            num = cr.pattern_numbers(fields[which], ka)
            rows.append(dict(ba=ba, bi=bi, seed=seed, steps=steps, settle_rule=rule, **{k: res[k] for k in FIELDS if k in res},
                             measured_on=("random start", "spike run")[which], on_fraction=round(num["on_fraction"], 4),
                             dip_ratio=round(num["dip_ratio"], 3), n_blobs=num["n_blobs"]))
    for r in rows:
        r["evidence"] = judge(rows[0], r)
    return rows


def judge(first, now):
    """In: the row of the shortest length and the row of another length, for the same run.
    Out: first_length, no_evidence (one of the two had not converged), label_same or label_changed."""
    if first is now:
        return "first_length"
    if not (first["converged"] and now["converged"]):
        return "no_evidence"
    return "label_same" if first["label_ungated"] == now["label_ungated"] else "label_changed"


def choose_points(path, per_label):
    """In: a labelled csv file and how many points per label.
    Out: a list of (ba, bi), spread evenly over the file so that nothing is picked by hand."""
    rows, points = read_labelled(path), []
    for lab in ("TURING", "IRREGULAR"):
        pool = [r for r in rows if r["label_gated"] == lab]
        points += [(r["ba"], r["bi"]) for r in (pool[int(i * len(pool) / per_label)] for i in range(min(per_label, len(pool))))]
    return points


def summary(rows, lengths):
    """In: all rows and the lengths.
    Out: nothing. Prints how many runs converged at each length and what can be concluded."""
    for steps in lengths:
        mine = [r for r in rows if int(r["steps"]) == steps]
        n = sum(str(r[k]) == "True" for r in mine for k in ("converged_random", "converged_spike"))
        print(f"  {steps:>7} steps: {n} of {2 * len(mine)} runs converged")
        if steps != lengths[0]:
            c = {k: sum(r["evidence"] == k for r in mine) for k in ("label_same", "label_changed", "no_evidence")}
            print(f"           compared with {lengths[0]}: {c['label_same']} labels the same, {c['label_changed']} changed, "
                  f"{c['no_evidence']} give no evidence because a run had not converged")


def main():
    """In: the command line.
    Out: nothing. Writes the results file and prints a summary."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-label", type=int, default=PER_LABEL)
    ap.add_argument("--lengths", type=int, nargs="+", default=LENGTHS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])      # 42 is the seed classify_regime always used
    ap.add_argument("--jobs", type=int, default=max(1, cpu_count() - 1))
    ap.add_argument("--labels", default="labelled_v2.csv")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--settle-rule", choices=sorted(constants.SETTLE_RULES), default=constants.SETTLE_RULE)
    a = ap.parse_args()
    lengths = sorted(a.lengths)
    jobs = [(ba, bi, s, lengths, a.settle_rule) for ba, bi in choose_points(a.labels, a.per_label) for s in a.seeds]
    results = []
    if os.path.exists(a.out):
        with open(a.out, newline="") as f:
            results = list(csv.DictReader(f))
    if any(r.get("settle_rule") != a.settle_rule for r in results):
        ap.error(f"{a.out} was made with another settling rule. Choose another name with --out")
    done = {(r["ba"], r["bi"], int(r["seed"])) for r in results}
    todo = [j for j in jobs if j[:3] not in done]
    print(f"{len(jobs)} runs of a point, {len(jobs) - len(todo)} already done, {len(todo)} to run on {a.jobs} worker(s)", flush=True)
    with Pool(a.jobs) as p:
        for k, rows in enumerate(p.imap_unordered(_work, todo), 1):
            results += rows
            with open(a.out, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                w.writeheader()
                w.writerows(results)
            print(f"[{k}/{len(todo)}] ba={rows[0]['ba']} bi={rows[0]['bi']}  " + "  ".join(
                f"{r['steps']}: {r['label_ungated']} dip {r['dip_ratio']} blobs {r['n_blobs']} converged {r['converged']}"
                for r in rows), flush=True)
    print()
    summary(results, lengths)


if __name__ == "__main__":
    main()
