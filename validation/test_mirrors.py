"""
Test: is a circuit the same model after swapping the names A and B? Simulates circuits 1286, 1287, 1295 and 1296 and their
mirrors at the 3 JAPI wedge points and compares the ungated labels.

  caffeinate -i python3 test_mirrors.py --jobs 8                 20,000 steps, longer than 2 minutes (see AUDIT_FIX_REPORT.md)
  python3 test_mirrors.py --steps 200 --jobs 8                   only shows that the script runs, the labels mean nothing
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import json
import sys
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
CIRCUITS_DIR = os.path.join(HERE, "..", "circuits")
sys.path.insert(0, CIRCUITS_DIR)
import JAPI_Circuit as J   # noqa: E402

CIRCUITS = (1286, 1287, 1295, 1296)


def _job(job):
    """In: (circuit number, mirrored or not, ba, bi, steps). Out: the first four, the ungated label and the ON fraction."""
    i, mirrored, ba, bi, steps = job
    with open(os.path.join(CIRCUITS_DIR, "valid_circuits.json")) as f:
        c = json.load(f)[i]
    labels, A = J.run_circuit(J.mirror_json(c) if mirrored else c, ba, bi, steps=steps)
    return (i, mirrored, ba, bi), labels["label_ungated"], float((A > 1).mean())


def main():
    """In: the command line. Out: nothing. Prints the labels side by side."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    jobs = [(i, m, ba, bi, a.steps) for i in CIRCUITS for ba, bi in J.SWEEP_SETTINGS for m in (False, True)]
    with Pool(a.jobs) as pool:
        res = {k: (lab, p) for k, lab, p in pool.imap_unordered(_job, jobs)}
    differ = 0
    for i in CIRCUITS:
        for ba, bi in J.SWEEP_SETTINGS:
            (l1, p1), (l2, p2) = res[(i, False, ba, bi)], res[(i, True, ba, bi)]
            differ += l1 != l2
            print(f"circuit {i} ba={ba} bi={bi}   original {l1} ({p1:.2f} ON)   mirror {l2} ({p2:.2f} ON)   "
                  f"{'DIFFERENT' if l1 != l2 else 'same'}")
    print(f"\n{differ} of {len(jobs) // 2} pairs have different labels.")
    print("If any pair differs, mirrors are not duplicates and TREAT_MIRRORS_AS_DUPLICATES must stay False.")


if __name__ == "__main__":
    main()
