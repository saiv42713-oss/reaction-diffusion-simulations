"""
Mock test: does the pattern test call randomly placed dots TURING if they only keep a minimum distance? No simulation.

  python3 mock_spacing_test.py        about 1 minute

Dots of radius 3, 4 and 5 cells are placed one by one at random places. A place is refused if it is closer than the minimum
spacing to an earlier dot. There is no wavelength in this rule, so no field here is a Turing pattern. 90 fields per spacing.
"""
import numpy as np

import classify_regime as cr

N = 100                      # same grid size as the classifier
RADII = (3, 4, 5)            # chosen by us: close to the blob sizes in the simulations
SPACINGS = (0, 2, 2.6, 3)    # minimum distance between dot centres, in radii (2 = the dots just touch)
SEEDS = 30                   # 3 radii x 30 seeds = 90 fields per spacing
TARGET = 0.30                # chosen by us: stop at 30% ON, in the middle of the range the pattern test accepts
MAX_TRIES = 20000            # chosen by us: after this many refused or accepted places the field counts as full


def dots(radius, spacing, seed):
    """In: the dot radius, the minimum spacing in radii, and the seed. Out: a field with 3 in the dots and 0 elsewhere."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:N, :N]
    on, centres = np.zeros((N, N), dtype=bool), np.empty((0, 2))
    for y, x in rng.uniform(0, N, (MAX_TRIES, 2)):
        if len(centres) and spacing and np.min(np.hypot(centres[:, 0] - y, centres[:, 1] - x)) < spacing * radius:
            continue
        centres = np.vstack([centres, [y, x]])
        on |= np.hypot(yy - y, xx - x) <= radius
        if on.mean() >= TARGET:
            break
    return 3.0 * on


def main():
    """In: nothing. Out: nothing. Prints the table."""
    print("TURING by the pattern test: classify_pattern alone, which is what JAPI_Circuit.py uses.")
    print("TURING by Check 3: the field must also pass _has_dip, which is what classify_regime.py uses.")
    print("min spacing (radii)   fields   mean ON   TURING by the pattern test   TURING by Check 3")
    for spacing in SPACINGS:
        fields = [dots(r, spacing, s) for r in RADII for s in range(SEEDS)]
        turing = [f for f in fields if cr.classify_pattern(f, 1.0) == "TURING"]
        both = sum(cr._has_dip(f) for f in turing)
        print(f"{spacing:>12}          {len(fields):>5}     {np.mean([(f > 1).mean() for f in fields]):.2f}     {len(turing):>13}     "
              f"{both:>26}")
    print("\nEvery TURING here is a false positive. The pattern test alone cannot tell a Turing pattern from dots that only avoid")
    print("each other. The lobe rule in _has_dip refuses most of these fields, but its value 0.1 has no known source, and it also")
    print("refuses some real patterns with a weak second peak. Between TURING and IRREGULAR, label_gated is decided by the wedge.")


if __name__ == "__main__":
    main()
