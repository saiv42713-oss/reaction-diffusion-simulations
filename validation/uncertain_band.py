"""
Where should the UNCERTAIN band begin and end? A proposal from geometry and mock spots. Nothing in constants.py is changed.

  python3 uncertain_band.py        about 1 minute, no simulation

Upper limit (MATH). Touching discs on a hex lattice cover pi / (2 sqrt 3) = 0.9069 of the plane. With more cells ON the spots
must merge. Spots of radius r at a distance L cover 0.9069 (2 r / L)^2.
Lower limit (mock spots). Few spots give a poor wavelength. We place k spots on a hex lattice (10% jitter, random shift and
direction) and look for the smallest k from which on the wavelength read from the first dip stays within one cell.
  wavelength = 2 pi / 3.8317 * (distance of the first dip)      math: the first minimum of J0(x) is at x = 3.8317
The dip test is not enough. For sparse spots the first dip sits just outside a spot, so it measures the size of a spot and not
the distance between spots: it is stable and wrong. So a second test is printed next to it: the highest peak after the
first dip, which lies at the distance between neighbours, must be within one cell of the TRUE distance.
  spot radius = wavelength / 4       math: a wave is above its mean for half a wavelength, so a spot is half a wavelength wide
"""
import math

import numpy as np

import classify_regime as cr
import mock_fields as mf
from sensitivity import changed, field_labels, saved_fields

FULL = math.pi / (2 * math.sqrt(3))
WAVELENGTH = 10.1        # math: median of mock_fields.japi_wavelength over the 81 wedge points of labelled_v2.csv
SEEDS = 50               # given by Sai in the request
JITTER = 0.10            # chosen by us: the same as in calibrate_nulls.py
SHARE = 0.95             # chosen by us: "stable" means that 95% of the seeds are within one cell of the median
COUNTS = (4, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 65, 80, 100)


def _bins(field):
    """In: a field. Out: the radial autocorrelation, the index of the first dip (or None), and the distance of each value.
    The first bin holds no cell and is left out, so the distances must come from the table and not from the index."""
    _, df = cr.analyze_image_autocorrelation(field)
    rac, i = cr._radial_and_dip(field)
    return rac, i, df.dropna(subset=["radial_autocorrelation"])["bin_centers"].values


def read_wavelength(field):
    """In: a field. Out: the wavelength read from the first dip, or nan if there is no dip."""
    _, i, distance = _bins(field)
    return float("nan") if i is None else distance[i] * 2 * math.pi / 3.8317


def read_distance(field):
    """In: a field. Out: the distance between neighbours, read from the highest peak after the first dip, or nan."""
    rac, i, distance = _bins(field)
    return float("nan") if i is None else distance[i + int(np.argmax(rac[i:]))]


def smallest_stable(rows, column):
    """In: the rows of the table and a column with shares. Out: the smallest k from which on the share is at least SHARE."""
    good = [row[column] >= SHARE for row in rows]
    return next((row["k"] for i, row in enumerate(rows) if all(good[i:])), None)


def main():
    """In: nothing. Out: nothing. Prints the proposal."""
    radius = WAVELENGTH / 4
    print(f"touching discs on a hex lattice: {FULL:.4f} of the plane")
    print("ON fraction of spots, 0.9069 (2 r / L)^2, for 2 r / L of " + ", ".join(
        f"{x:g}: {FULL * x * x:.3f}" for x in (0.3, 0.4, 0.5, 0.6, 0.8, 1.0)))
    distance = 2 * WAVELENGTH / math.sqrt(3)
    print(f"JAPI: wavelength {WAVELENGTH}, spot radius {radius:.2f}, distance {distance:.2f} (rows one wavelength apart), so ON "
          f"fraction {FULL * (2 * radius / distance) ** 2:.3f}")
    print(f"\n{SEEDS} seeds per row, spots of radius {radius:.2f} cells")
    print("              true      dip test: read      within 1 cell   peak test: read   within 1 cell")
    print("  k   ON   distance  wavelength median  sd  of the median    distance median   of the truth")
    rows = []
    for k in COUNTS:
        d = math.sqrt(2 * mf.AREA / (math.sqrt(3) * k))
        fields = [mf.draw_dots(mf.hex_centres(d, JITTER, np.random.default_rng([k, seed])), radius) for seed in range(SEEDS)]
        waves, dist = np.array([read_wavelength(f) for f in fields]), np.array([read_distance(f) for f in fields])
        p, middle = float(np.mean([(f > 1).mean() for f in fields])), np.nanmedian(waves)
        # A missing dip counts as a failure in both tests.
        rows.append(dict(k=k, dip=float(np.mean(np.abs(waves - middle) <= 1)), peak=float(np.mean(np.abs(dist - d) <= 1))))
        print(f"{k:3d}  {p:.3f}  {d:6.1f}  {middle:12.1f}  {np.nanstd(waves):10.2f}  {rows[-1]['dip']:9.0%}  {np.nanmedian(dist):17.1f}  "
              f"{rows[-1]['peak']:14.0%}")
    limits = {}
    for test in ("dip", "peak"):
        k = smallest_stable(rows, test)
        if k is None:
            print(f"{test} test: no k in the list is good enough")
            continue
        limits[test] = k * math.pi * radius ** 2 / mf.AREA
        print(f"{test} test: smallest k {k}, so the lower limit is {k} * pi * {radius:.2f}^2 / {mf.AREA:.0f} = {limits[test]:.3f}")
    if not limits:
        return
    low = max(limits.values())                                       # both tests must hold
    print(f"\nPROPOSED BAND: {low:.3f} to {FULL:.3f} (now {cr.ON_FRAC_MIN} to {cr.ON_FRAC_MAX})")
    print(f"For OFF holes in an ON field the same count gives {1 - low:.3f} as upper limit instead of {FULL:.3f}.")
    fields = saved_fields()
    for name, which in (("random start", 0), ("spike run", 1)):
        moved = {key: float((f[which] > 1).mean()) for key, f in fields.items()}
        moved = {key: x for key, x in moved.items() if (cr.ON_FRAC_MIN <= x <= cr.ON_FRAC_MAX) != (low <= x <= FULL)}
        print(f"{name}: {len(moved)} of {len(fields)} saved fields change side: "
              + ", ".join(f"({a:g}, {b:g}) {x:.2f}" for (a, b), x in sorted(moved.items())))
    before = field_labels(fields)
    with changed(cr, "ON_FRAC_MIN", low), changed(cr, "ON_FRAC_MAX", FULL):
        after = field_labels(fields)
    diff = [key for key in before if before[key] != after[key]]
    print(f"labels that would change: {len(diff)} of {len(before)}: "
          + "; ".join(f"({a:g}, {b:g}) {before[(a, b)]} to {after[(a, b)]}" for a, b in sorted(diff)))
    print("The band in constants.py is not changed until Sai agrees.")


if __name__ == "__main__":
    main()
