"""
Did the spot of a long spike test run end steady, growing, shrinking or gone? Reads the tables that spike_test.py writes with
--min-steps and --save-fields, and prints max A and mean A every 5,000 steps. Nothing is simulated or written.

  python3 summarize_trace.py t8_spike_h10_long

The answer compares the last row with the row at least WINDOW steps earlier. It uses mean A of the spot's own run, so a small
spot counts in full. The stopping rule of spike_test.py averages over the grid and can miss it.
"""
import csv
import glob
import os
import sys

from constants import ZERO_TOL

WINDOW = 10000       # chosen by us: two saved rows
CHANGE = 0.01        # chosen by us: less than 1% change of mean A over the window counts as steady


def judge(rows):
    """In: a list of (step, max A, mean A). Out: the answer in words."""
    step, highest, mean = rows[-1]
    if highest < ZERO_TOL:
        return "GONE"
    earlier = [r for r in rows if 0 < r[0] <= step - WINDOW]      # step 0 is the bare spike, not a spot yet
    if not earlier:
        return f"TOO SHORT TO TELL (needs {WINDOW} steps)"
    change = mean / earlier[-1][2] - 1
    if abs(change) < CHANGE:
        word = "STEADY"
    else:
        word = "GROWING" if change > 0 else "SHRINKING"
    return f"{word} (mean A {change:+.2%} from step {earlier[-1][0]} to {step})"


def main():
    """In: the folder, from the command line. Out: nothing. Prints one table per run, then one line per run."""
    if len(sys.argv) != 2:
        raise SystemExit("usage: python3 summarize_trace.py FOLDER")
    paths = sorted(glob.glob(os.path.join(sys.argv[1], "spike2_*_trace.csv")))
    if not paths:
        raise SystemExit(f"no spike2_*_trace.csv in {sys.argv[1]}. Run spike_test.py with --min-steps and --save-fields")
    answers = []
    for path in paths:
        name = os.path.basename(path)[len("spike2_"):-len("_trace.csv")]
        with open(path, newline="") as f:
            rows = [(int(r["step"]), float(r["max_A"]), float(r["mean_A"])) for r in csv.DictReader(f)]
        print(f"\n{name}\n{'step':>8s} {'max A':>11s} {'mean A':>11s}")
        for step, highest, mean in rows:
            print(f"{step:8d} {highest:11.4g} {mean:11.4g}")
        answers.append((name, judge(rows)))
    print()
    for name, answer in answers:
        print(f"{name:18s} {answer}")


if __name__ == "__main__":
    main()
