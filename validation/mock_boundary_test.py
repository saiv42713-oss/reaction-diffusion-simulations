"""
Mock test: where does the normalised score (second peak / ceiling for the ON fraction) work, and where is it UNCERTAIN?
No simulation, only made-up fields with known answers. classify_regime.py must be on the python path (run_all.sh sets it).
This script does not change it.

Normalised score = second_peak_height(field) / ceiling(p), p = fraction of cells ON,
  ceiling(p) = 0.3001 * phi(t)^2 / (p (1-p)),  t = Phi^-1(1-p)   (best score a perfect pattern can reach at that p).

Fields (100 x 100, repeat length 18 cells):
  rings  w = 0.10 (tidy), 0.20 (somewhat messy), 0.30 (messy, near the edge of what counts as a pattern)
  blobs  sigma = 5 and 8 (no repeat length at all; the hardest no-pattern case from the earlier mock tests)
each cut so a fraction p is ON, for p from 4% to 90%.

For each p it compares the normalised scores of patterns and no-pattern fields at the candidate cutoff. At the end it
suggests where the UNCERTAIN band should start and end.
"""
import warnings

import numpy as np

from classify_regime import second_peak_height, DIP_MIN_RATIO, NORM_CUTOFF, dip_ideal
from mock_dip_depth_test import LAM, binarize, ceiling, dip_depth, ring_field, smooth_noise

warnings.filterwarnings("ignore", category=RuntimeWarning)

REPS = 60
CUTOFF = NORM_CUTOFF               # the cutoff the classifier uses now. This file was written when it was 0.5
P_LIST = (0.10, 0.15, 0.20, 0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90)   # focus: where does the upper edge sit?
TPR_NEED = 0.90                    # a p counts as "separable" if >= 90% of w=0.20 rings are called patterns ...
FPR_MAX = 0.02                     # ... and <= 2% of blob fields are


def score(make, reps=REPS):
    """Normalised score and dip for reps random fields."""
    norm, dips = [], []
    for s in range(reps):
        f = make(s)
        p = float(np.mean(f > 0.5))
        norm.append(second_peak_height(f) / ceiling(p))
        dips.append(dip_depth(f))
    return np.array(norm), np.array(dips)


def header(title):
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)


def run():
    header(f"normalised score by ON fraction   (cutoff {CUTOFF}; dip rule also needs a dip of {DIP_MIN_RATIO} of the ideal depth for that ON fraction)")
    print(f"{REPS} fields per case.  'call' = share of fields scoring above the cutoff.")
    print("  %ON   ring w=0.10        ring w=0.20        ring w=0.30      blobs (sigma 5+8)         call rate at cutoff            both rules")
    print("        mean [5th pct]     mean [5th pct]     mean [5th pct]   mean [95th] max     rings w.10 w.20 w.30  blobs     w=.20 rings  blobs")
    rows = []
    for p in P_LIST:
        r = {}
        for w in (0.10, 0.20, 0.30):
            r[w] = score(lambda s, w=w, p=p: binarize(ring_field(LAM, w, s), p))
        b5 = score(lambda s, p=p: binarize(smooth_noise(5, s), p), reps=REPS // 2)
        b8 = score(lambda s, p=p: binarize(smooth_noise(8, s), p), reps=REPS // 2)
        bn = np.concatenate([b5[0], b8[0]])
        bd = np.concatenate([b5[1], b8[1]])
        call = {w: float(np.mean(r[w][0] > CUTOFF)) for w in r}
        fpr = float(np.mean(bn > CUTOFF))
        # The old name DIP_MIN_DEPTH was a flat 0.10. It was replaced in classify_regime.py by a share of the ideal depth.
        need = -DIP_MIN_RATIO * dip_ideal(p)
        both_r = float(np.mean((r[0.20][0] > CUTOFF) & (r[0.20][1] < need)))
        both_b = float(np.mean((bn > CUTOFF) & (bd < need)))
        rows.append((p, call[0.20], fpr, both_r, both_b))
        cells = "   ".join(f"{r[w][0].mean():5.2f} [{np.percentile(r[w][0], 5):5.2f}]" for w in (0.10, 0.20, 0.30))
        print(f" {int(round(p * 100)):3d}%   {cells}    {bn.mean():5.2f} [{np.percentile(bn, 95):5.2f}] {bn.max():5.2f}"
              f"     {call[0.10]:4.2f} {call[0.20]:4.2f} {call[0.30]:4.2f}  {fpr:5.2f}      {both_r:5.2f}  {both_b:5.2f}")

    header("SUMMARY  (suggested UNCERTAIN band from these made-up fields; send me the whole printout)")
    # judged on BOTH rules together (score above the cutoff AND dip deep enough), because that is what the classifier uses
    ok = [(p, both_r >= TPR_NEED and both_b <= FPR_MAX) for p, _, _, both_r, both_b in rows]
    for (p, good), (_, _, _, both_r, both_b) in zip(ok, rows):
        print(f"  {int(round(p * 100)):3d}% ON: w=0.20 rings called {both_r:4.2f}, blobs called {both_b:4.2f}  ->  {'separable' if good else 'UNCERTAIN'}")
    good_ps = [p for p, g in ok if g]
    if good_ps:
        print(f"\nSeparable from {int(round(min(good_ps) * 100))}% to {int(round(max(good_ps) * 100))}% ON at cutoff {CUTOFF}"
              f" (need >= {TPR_NEED:.0%} of w=0.20 rings and <= {FPR_MAX:.0%} of blobs).")
        print("Outside that range the classifier should say UNCERTAIN instead of TURING or IRREGULAR.")
    else:
        print("\nNo ON fraction met both conditions at this cutoff. Send me the table; the cutoff needs rethinking.")
    print("Reference from real runs: bi=5 is 28% ON (score about 0.95), bi=3 is 51% ON (about 0.65), bi=12 is 3.6% ON (about 0.72).")


if __name__ == "__main__":
    run()
