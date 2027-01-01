"""
Test of _has_dip in classify_regime.py on fields without any pattern: smooth noise must mostly be refused.

  python3 test_has_dip.py        about 5 seconds

80 smooth noise fields (blobs with no repeat length), 20 for each of 4 smoothing lengths. The old rule passed all 80.
As a control, 20 fields that do repeat (a ring of wavelengths around 18 cells) are also tested.
"""
import sys

import numpy as np

import classify_regime as cr
from mock_dip_depth_test import LAM, ring_field, smooth_noise


def old_rule(field):
    """In: a field. Out: the answer of the old _has_dip."""
    _, df = cr.analyze_image_autocorrelation(field)
    return bool(np.any(df["radial_autocorrelation"].values < 0))


def main():
    """In: nothing. Out: nothing. Prints the counts and stops with an error if noise passes too often."""
    noise = [smooth_noise(sigma, seed) for sigma in (1, 3, 5, 8) for seed in range(20)]
    rings = [ring_field(LAM, 0.10, seed) for seed in range(20)]
    new, old = sum(cr._has_dip(f) for f in noise), sum(old_rule(f) for f in noise)
    print(f"smooth noise: {new} of {len(noise)} pass the new rule, {old} of {len(noise)} passed the old rule")
    print(f"repeating fields: {sum(cr._has_dip(f) for f in rings)} of {len(rings)} pass the new rule")
    ok = new <= len(noise) // 4      # chosen by us: "well below 80" from the request, read as at most a quarter
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
