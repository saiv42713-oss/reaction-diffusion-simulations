"""
Reads the results of spike_test.py and prints how well the spike test agrees with the classifier.

  python3 summarize_spike.py                        reads spike_results_v2.csv
  python3 summarize_spike.py other_results.csv      reads another file

Every point is counted once, in one of four groups, and the match percentage divides by ALL points:
  match          the spike did what the label predicts
  vanished       the spike died on at least one grid, so the label was not confirmed
  mismatch       both runs settled, the spike survived, and the outcome does not fit the label
  not converged  at least one run had not settled
New files hold two labels, so the summary is printed once for label_ungated and once for label_gated.
Nothing is written.
"""
import csv
import sys
from collections import Counter

from spike_test import GROWTH_MIN, SIZE_AGREE

SIDES = ("TURING", "IRREGULAR")
GROUPS = ("match", "mismatch", "vanished", "not converged")


def group(r, verdict):
    """In: one row and its verdict.
    Out: one of the four GROUPS."""
    if verdict == "match":
        return "match"
    if verdict == "not_converged":
        return "not converged"
    return "vanished" if "vanished" in (r["tag_small"], r["tag_big"]) else "mismatch"


def why(r, label):
    """In: one row that is a mismatch, and its label.
    Out: a sentence with the numbers that broke the match rule."""
    tags = f"outcome {r['tag_small']} on the small grid and {r['tag_big']} on the big grid"
    n_small, n_big = int(r["n_blobs_small"]), int(r["n_blobs_big"])
    r_small, r_big = float(r["r_eq_small"]), float(r["r_eq_big"])
    if label == "TURING":
        if r["tag_small"] == r["tag_big"] == "multi_domain":
            return f"blobs {n_small} to {n_big}, growth {n_big / n_small:.2f}, needs at least {GROWTH_MIN}"
        return f"{tags}, needs multi_domain on both (blobs {n_small} and {n_big})"
    if r["tag_small"] == r["tag_big"] == "single_domain":
        return (f"blob radius {r_small:.2f} and {r_big:.2f}, difference {abs(r_small - r_big) / r_big:.0%}, "
                f"may be at most {SIZE_AGREE:.0%}")
    return f"{tags}, needs single_domain on both (blobs {n_small} and {n_big}, radius {r_small:.2f} and {r_big:.2f})"


def count_line(name, groups):
    """In: a name and the list of groups of its points.
    Out: one line with the match share over all points and the four counts."""
    c = Counter(groups)
    return (f"  {name:10s} {c['match']} matches of {len(groups)} points ({c['match'] / len(groups):.0%})   "
            + ", ".join(f"{g} {c[g]}" for g in GROUPS))


def report(rows, label_col, verdict_col):
    """In: the rows, and the names of the label column and of its verdict column.
    Out: nothing. Prints the counts and the mismatches for that label."""
    print(f"\n===== by {label_col} =====")
    judged = [r for r in rows if r[label_col] in SIDES]
    if not judged:
        print("  no point has a TURING or IRREGULAR label")
        return
    print(count_line("all", [group(r, r[verdict_col]) for r in judged]))
    for side in SIDES:
        mine = [r for r in judged if r[label_col] == side]
        if not mine:
            print(f"  {side:10s} no points")
            continue
        print(count_line(side, [group(r, r[verdict_col]) for r in mine]))
        for (small, big), n in Counter((r["tag_small"], r["tag_big"]) for r in mine).most_common():
            print(f"      {n:3d} x  {small} / {big}")
    if len(judged) < len(rows):
        print(f"  {len(rows) - len(judged)} more points have no TURING or IRREGULAR label (or an unknown one) and were not judged")
    bad = [r for r in judged if group(r, r[verdict_col]) in ("mismatch", "vanished")]
    print(f"  Settled points that do not match: {len(bad)}")
    for r in bad:
        print(f"    ba={r['ba']:>4} bi={r['bi']:>4} {r[label_col]:10s} {why(r, r[label_col])}")


def main():
    """In: the results file from the command line.
    Out: nothing. Prints the counts, the mismatches and the runs that did not converge."""
    path = sys.argv[1] if len(sys.argv) > 1 else "spike_results_v2.csv"
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit(f"{path} has no results yet")
    print(f"{path}: {len(rows)} points")
    if "steps_small" not in rows[0]:
        print("WARNING: this file was made by version 1 of the spike test, which was flawed. Do not use these numbers.")
    if "label_gated" in rows[0]:
        report(rows, "label_ungated", "verdict_ungated")
        report(rows, "label_gated", "verdict_gated")
    else:
        print("This is an older file with one label. For spike_pilot.csv it is the gated label.")
        report(rows, "label", "verdict")

    small = sum(r["converged_small"] != "True" for r in rows)
    big = sum(r["converged_big"] != "True" for r in rows)
    print(f"\nRuns that did not converge: {small + big} of {2 * len(rows)} ({small} on the small grid, {big} on the big grid)")
    for r in rows:
        if r["converged_small"] != "True" or r["converged_big"] != "True":
            steps = f", steps {r['steps_small']} and {r['steps_big']}" if "steps_small" in r else ""
            print(f"  ba={r['ba']:>4} bi={r['bi']:>4} {r['tag_small']} / {r['tag_big']}"
                  f" (converged: {r['converged_small']} / {r['converged_big']}{steps})")


if __name__ == "__main__":
    main()
