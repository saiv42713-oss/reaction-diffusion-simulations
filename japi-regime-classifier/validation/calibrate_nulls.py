"""
How often do the pattern cutoffs accept a field that has no pattern? Measured on made-up fields, no simulation.

  python3 calibrate_nulls.py --jobs 4        about 1 to 2 minutes, writes calibration_fields.csv and calibration_summary.csv

200 fields of each kind (mock_fields.py), 100 by 100 hex cells, fixed seed, ON fraction inside the UNCERTAIN band:
  (a) smooth noise   correlation lengths 1, 2, 3, 5 and 8 cells
  (b) random dots    radius 3, 4 or 5 cells, anywhere, overlap allowed
  spaced dots        the same, but the centres stay 2, 2.6, 3 or 3.5 radii apart
  lattice dots       a hex lattice where every dot is moved by a normal step of 10% of the spacing. This one does repeat
  ring fields        mock Turing patterns with JAPI's own wavelength from the linear theory

For each cutoff the statistic is measured on every field. The 1% value is the cutoff that lets at most 1 in 100 null fields
through when it is used ALONE. The classifier uses the cutoffs together, so the rate of the whole rule is printed too.
Nothing in constants.py is changed by this script.
"""
import argparse
import csv
import math
from multiprocessing import Pool

import numpy as np

import classify_regime as cr
import mock_fields as mf

PER_KIND = 200                      # given by Sai in the request for this script
SEED = 20261223                     # the date this was written, fixed before the first run
TARGET_RATE = 0.01                  # given by Sai in the request: 1% false positives
LENGTHS = (1, 2, 3, 5, 8)           # chosen by us: from one cell to a bit less than JAPI's wavelength
RADII = (3, 4, 5)                   # chosen by us: dots of 6 to 10 cells across, the blob sizes in the simulations
SPACINGS = (2, 2.6, 3, 3.5)         # given by Sai in the request
DOT_TARGET = 0.30                   # chosen by us: as in mock_spacing_test.py. Dots kept 3 or more radii apart fill up earlier
JITTER = 0.10                       # given by Sai in the request
WAVELENGTH = 10.1                   # math: median of japi_wavelength over the 81 wedge points of labelled_v2.csv
SPREADS = (0.1, 0.2)                # chosen by us: the clean and the usual ring of the older mock tests
STATS = {"DIP_MIN_RATIO": "dip_ratio", "DIP_DEPTH": "lobe", "NORM_CUTOFF": "peak_ratio"}
KINDS = ([("a", f"smooth noise {s}") for s in LENGTHS] + [("b", "random dots")]
         + [("spaced", f"dots {s} radii apart") for s in SPACINGS] + [("lattice", "lattice dots")]
         + [("ring", f"ring spread {s}") for s in SPREADS])


def make_field(kind, i):
    """In: a kind number and the number of the field. Out: the field. The same two numbers always give the same field."""
    rng = np.random.default_rng([SEED, kind, i])
    group, name = KINDS[kind]
    p, radius = rng.uniform(cr.ON_FRAC_MIN, cr.ON_FRAC_MAX), RADII[i % len(RADII)]
    if group == "a":
        return mf.two_level(mf.smooth_noise(float(name.split()[-1]), rng), p)
    if group == "ring":
        return mf.two_level(mf.ring_field(WAVELENGTH, float(name.split()[-1]), rng), p)
    if group == "lattice":
        spacing = 2 * radius * math.sqrt(math.pi / (2 * math.sqrt(3)) / DOT_TARGET)
        return mf.draw_dots(mf.hex_centres(spacing, JITTER, rng), radius)
    return mf.random_dots(radius, float(name.split()[1]) if group == "spaced" else 0, DOT_TARGET, rng)


def lobe(rac):
    """In: a radial autocorrelation. Out: the largest DIP_DEPTH at which _has_dip would still accept this field."""
    later_max = np.maximum.accumulate(rac[::-1])[::-1]
    return float(np.max(np.minimum(-rac, later_max)))


def measure(field):
    """In: a field. Out: a dictionary with on_fraction, dip_ratio, peak_ratio and lobe."""
    p = float((field > 1).mean())
    radial = cr._radial_and_dip(field)
    return dict(on_fraction=p, dip_ratio=-cr.first_dip_depth(field, radial) / cr.dip_ideal(p),
                peak_ratio=cr.second_peak_height(field, radial) / cr.peak_ceiling(p), lobe=lobe(radial[0]))


def _work(job):
    """In: (kind number, field number). Out: one row."""
    kind, number = job
    group, name = KINDS[kind]
    return dict(group=group, kind=name, number=number, **measure(make_field(kind, number)))


def upper_limit(k, n):
    """In: k accepted fields of n. Out: the upper end of the 95% interval for the true rate (Clopper and Pearson)."""
    from scipy.stats import beta
    return 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))


def one_percent_value(values):
    """In: a statistic on the null fields. Out: the smallest cutoff that at most 1% of them exceed."""
    v = np.sort(values)[::-1]
    return float(v[int(TARGET_RATE * len(v))])


def accepted(rows, ratio, depth, norm, pattern_only=False):
    """In: rows and the three cutoffs. Out: how many rows the TURING rule accepts. pattern_only leaves out DIP_DEPTH, which
    is what JAPI_Circuit.py does."""
    return sum(cr.ON_FRAC_MIN <= r["on_fraction"] <= cr.ON_FRAC_MAX and r["dip_ratio"] > ratio and r["peak_ratio"] > norm
               and (pattern_only or r["lobe"] > depth) for r in rows)


def report(rows):
    """In: all rows. Out: the summary rows. Prints everything."""
    by = {g: [r for r in rows if r["group"] == g] for g in ("a", "b", "spaced", "lattice", "ring")}
    old = {name: getattr(cr, name) for name in STATS}
    out, new = [], {}
    print("\n1% false positive value of each cutoff used alone")
    print("cutoff          now    (a) noise   (b) dots   ring fields kept: now, at (a), at (b)   null fields passing now: (a), (b)")
    for name, stat in STATS.items():
        v = {g: np.array([r[stat] for r in by[g]]) for g in ("a", "b", "ring")}
        cut = {"now": old[name], "a": one_percent_value(v["a"]), "b": one_percent_value(v["b"])}
        new[name] = max(cut["a"], cut["b"])
        kept = {k: int((v["ring"] > c).sum()) for k, c in cut.items()}
        passing = {g: int((v[g] > old[name]).sum()) for g in ("a", "b")}
        n = len(v["ring"])
        print(f"{name:14s} {old[name]:5.2f}  {cut['a']:8.3f}   {cut['b']:8.3f}         {kept['now']}, {kept['a']}, {kept['b']} of {n}"
              f"                {passing['a']} of {len(v['a'])}, {passing['b']} of {len(v['b'])}")
        out.append(dict(cutoff=name, now=old[name], value_1pct_noise=round(cut["a"], 4), value_1pct_dots=round(cut["b"], 4),
                        rings_kept_now=kept["now"], rings_kept_noise_value=kept["a"], rings_kept_dots_value=kept["b"],
                        noise_passing_now=passing["a"], dots_passing_now=passing["b"]))
    rules = {"now": (old["DIP_MIN_RATIO"], old["DIP_DEPTH"], old["NORM_CUTOFF"]),
             "1% values": (new["DIP_MIN_RATIO"], new["DIP_DEPTH"], new["NORM_CUTOFF"])}
    print("\nfields called TURING by the whole rule (Check 3), and by the pattern test without DIP_DEPTH (JAPI_Circuit.py)")
    print(f"{'kind':24s} {'fields':>6s} {'mean ON':>8s}" + "".join(f"{k + ', all':>16s}{k + ', no depth':>22s}" for k in rules))
    for group, kind in KINDS:
        mine = [r for r in rows if r["kind"] == kind]
        print(f"{kind:24s} {len(mine):6d} {np.mean([r['on_fraction'] for r in mine]):8.2f}"
              + "".join(f"{accepted(mine, *c):16d}{accepted(mine, *c, True):22d}" for c in rules.values()))
    for label, g in (("(a) smooth noise", "a"), ("(b) random dots", "b")):
        for extra, flag in (("whole rule", False), ("without DIP_DEPTH", True)):
            k, n = accepted(by[g], *rules["now"], flag), len(by[g])
            print(f"rate now, {label}, {extra}: {k} of {n} = {k / n:.1%} (95% upper limit {upper_limit(k, n):.1%})")
    print("\nDots that only keep a distance pass the pattern test although nothing in them is a Turing instability. No cutoff on")
    print("the autocorrelation can remove this, because such dots really have a preferred distance. So the wedge must stay part")
    print("of the TURING definition.")
    return out


def main():
    """In: the command line. Out: nothing. Writes the two csv files and prints the report."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--per-kind", type=int, default=PER_KIND)
    a = ap.parse_args()
    with Pool(a.jobs) as pool:
        rows = pool.map(_work, [(k, i) for k in range(len(KINDS)) for i in range(a.per_kind)], chunksize=20)
    summary = report(rows)
    for path, table in (("calibration_fields.csv", rows), ("calibration_summary.csv", summary)):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
    hand_part()


def hand_part():
    """In: nothing. Out: nothing. Prints the ROC curve and the best cutoff from real hand labels, if there are enough."""
    try:
        from refit_dip_ratio import MIN_ROWS, hand_rows
    except ModuleNotFoundError:
        print("\nhand labels skipped: refit_dip_ratio.py is released later")
        return
    rows = [r for r in hand_rows() if cr.ON_FRAC_MIN <= r[3] <= cr.ON_FRAC_MAX]
    truth, ratio = np.array([r[2] == "TURING" for r in rows]), np.array([r[4] for r in rows])
    print(f"\nreal hand labels (label_source hand) with a usable ON fraction: {len(rows)}")
    if len(rows) < MIN_ROWS or truth.all() or not truth.any():
        print(f"At least {MIN_ROWS} are needed, with both labels. No ROC curve and no best cutoff.")
        return

    def youden(t, x):
        """In: the labels and the dip ratios. Out: the cutoff with the largest sensitivity + specificity - 1."""
        cuts = np.unique(x)
        cuts = np.concatenate([[cuts[0] - 0.01], (cuts[1:] + cuts[:-1]) / 2, [cuts[-1] + 0.01]])
        return max(cuts, key=lambda c: (x[t] > c).mean() - (x[~t] > c).mean())

    print("cutoff   true positives   false positives")
    for c in np.unique(ratio):
        print(f"{c:6.3f}   {(ratio[truth] >= c).mean():14.2f}   {(ratio[~truth] >= c).mean():15.2f}")
    rng, boot = np.random.default_rng(SEED), []
    while len(boot) < 1000:                       # given by Sai in the request: 1000 resamples
        i = rng.integers(0, len(rows), len(rows))
        if truth[i].any() and not truth[i].all():
            boot.append(youden(truth[i], ratio[i]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"best cutoff (Youden's J): {youden(truth, ratio):.3f}, 95% interval {lo:.3f} to {hi:.3f}")


if __name__ == "__main__":
    main()
