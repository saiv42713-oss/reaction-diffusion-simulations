"""
Mock tests for two candidate fixes to second_peak_height (no simulation, made-up fields with known answers).
classify_regime.py must be on the python path (run_all.sh sets it). This script does not change it.
mock_test_clas_reg.py, mock_boundary_test.py and test_has_dip.py use the functions of this file.

Idea 1 (dip depth): a real repeating pattern has a deep first dip in the radial autocorrelation
  (clean ring: about -0.43; bi=5 measured -0.286). Blobs with no repeat length should have a shallow dip.
  Rule tested:  TURING only if  second_peak > SECOND_PEAK_CUTOFF  AND  dip < -D.

Idea 2 (ON fraction): with a fraction p of cells ON, even a perfect pattern cannot score above
  ceiling(p) = 0.3001 * phi(t)^2 / (p (1-p)),  t = Phi^-1(1-p).
  Normalised score = second_peak / ceiling(p), with p = fraction of cells above the ON level.
  bi=5: p = 0.28, bi=12: p = 0.036.

The output shows whether each idea separates patterns from no-pattern fields better than the
plain 0.08 cutoff.
"""
import warnings
from statistics import NormalDist

import numpy as np

from classify_regime import second_peak_height, SECOND_PEAK_CUTOFF
from res_analysis.radial_autocor_npz import analyze_image_autocorrelation

warnings.filterwarnings("ignore", category=RuntimeWarning)

N = 100                 # same box as the real runs
LAM = 18.0              # repeat length in cells (bi=5 had a first dip at index 11 -> about 11/0.61 = 18)
REPS = 40
J0_MAX = 0.3001         # height of the second peak of the Bessel function J0
ND = NormalDist()
DIP_CANDIDATES = (0.10, 0.15, 0.20)


# ------------------------------------------------------------------ field makers
def _freq_grid():
    f = np.fft.fftfreq(N)
    return np.meshgrid(f, f)


def ring_field(lam, w, seed):
    """Gaussian random field whose power sits in a ring at k0 = 1/lam with relative width w."""
    rng = np.random.default_rng(seed)
    kx, ky = _freq_grid()
    k = np.sqrt(kx ** 2 + ky ** 2)
    k0 = 1.0 / lam
    amp = np.exp(-0.5 * ((k - k0) / (w * k0)) ** 2)
    out = np.fft.ifft2(np.fft.fft2(rng.standard_normal((N, N))) * amp).real
    out -= out.mean()
    return out / out.std()


def smooth_noise(sigma, seed):
    """Low-passed white noise: blobs with no repeat length."""
    rng = np.random.default_rng(seed)
    kx, ky = _freq_grid()
    h = np.exp(-2 * (np.pi * sigma) ** 2 * (kx ** 2 + ky ** 2))
    out = np.fft.ifft2(np.fft.fft2(rng.standard_normal((N, N))) * h).real
    out -= out.mean()
    return out / out.std()


def binarize(field, on_frac):
    """The field cut at the level that leaves a fraction on_frac of the cells ON (1.0), the rest 0.0."""
    return (field > np.quantile(field, 1.0 - on_frac)).astype(float)


# ------------------------------------------------------------------ measures
def dip_depth(field):
    """Value at the bottom of the first negative lobe of the radial autocorrelation (0.0 if there is none).
    Uses the same walk-down as second_peak_height, so the two numbers describe the same dip."""
    _, df = analyze_image_autocorrelation(field)
    rac = df["radial_autocorrelation"].values
    rac = rac[~np.isnan(rac)]
    neg = np.where(rac < 0)[0]
    if len(neg) == 0:
        return 0.0
    i = int(neg[0])
    while i + 1 < len(rac) and rac[i + 1] < rac[i]:
        i += 1
    return float(rac[i])


def ceiling(p):
    """Best second-peak height a perfect pattern can reach with a fraction p ON (Idea 2)."""
    p = min(max(p, 1e-3), 1 - 1e-3)
    t = ND.inv_cdf(1 - p)
    return J0_MAX * ND.pdf(t) ** 2 / (p * (1 - p))


def measure(make, reps=REPS):
    """Return arrays of second-peak height, dip depth and fraction ON for reps random fields."""
    peaks, dips, ps = [], [], []
    for s in range(reps):
        f = make(s)
        peaks.append(second_peak_height(f))
        dips.append(dip_depth(f))
        ps.append(float(np.mean(f > 0.5)))
    return np.array(peaks), np.array(dips), np.array(ps)


def header(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


# ------------------------------------------------------------------ tests
def run():
    header("TEST A  no-repeat fields: how often does each rule call them TURING (false positive)?")
    print(f"{REPS} fields per row, cutoff {SECOND_PEAK_CUTOFF}.  Rule = peak > cutoff AND dip < -D.")
    print(" case                       mean peak  mean dip   peak>cut   D=0.10   D=0.15   D=0.20   max peak")
    blob_fp = {d: 0 for d in DIP_CANDIDATES}
    blob_store = {}
    for sig in (3, 5, 8):
        for p in (0.04, 0.28, 0.50):
            pk, dp, ps = measure(lambda s, sig=sig, p=p: binarize(smooth_noise(sig, s), p))
            blob_store[(sig, p)] = (pk, dp, ps)
            base = np.mean(pk > SECOND_PEAK_CUTOFF)
            fps = [np.mean((pk > SECOND_PEAK_CUTOFF) & (dp < -d)) for d in DIP_CANDIDATES]
            for d, v in zip(DIP_CANDIDATES, fps):
                blob_fp[d] += v
            print(f" blobs sigma={sig}, {int(p * 100):2d}% ON       {pk.mean():7.3f}   {dp.mean():7.3f}    {base:6.2f}"
                  f"   {fps[0]:6.2f}   {fps[1]:6.2f}   {fps[2]:6.2f}    {pk.max():6.3f}")

    header("TEST B  repeating fields: how often does each rule still call them TURING (true positive)?")
    print("Ring of repeat length 18 cells, relative width w (bigger = messier). Same rule as above.")
    print("  w    %ON    mean peak  mean dip   peak>cut   D=0.10   D=0.15   D=0.20")
    ring_store = {}
    for w in (0.10, 0.20, 0.30, 0.40):
        for p in (0.04, 0.28, 0.50):
            pk, dp, ps = measure(lambda s, w=w, p=p: binarize(ring_field(LAM, w, s), p))
            ring_store[(w, p)] = (pk, dp, ps)
            base = np.mean(pk > SECOND_PEAK_CUTOFF)
            tps = [np.mean((pk > SECOND_PEAK_CUTOFF) & (dp < -d)) for d in DIP_CANDIDATES]
            print(f" {w:4.2f}   {int(p * 100):2d}%    {pk.mean():7.3f}   {dp.mean():7.3f}    {base:6.2f}"
                  f"   {tps[0]:6.2f}   {tps[1]:6.2f}   {tps[2]:6.2f}")
    print("\nReference from the real runs:  bi=5  peak 0.161, dip -0.286 (28% ON).  bi=12  peak 0.039 (3.6% ON); its dip was not printed.")

    header("TEST C  normalised score = peak / ceiling(p): does it separate patterns from blobs at every ON fraction?")
    print("p is the measured fraction ON of each field.  Larger gap between the two columns = easier cutoff.")
    print("  %ON     ceiling   ring w=0.20: mean [5th pct]    blobs sigma=8: mean [95th pct]    raw cut 0.08 as fraction of ceiling")
    for p in (0.04, 0.28, 0.50):
        rpk, _, rps = ring_store[(0.20, p)]
        bpk, _, bps = blob_store[(8, p)]
        c_r = np.array([ceiling(x) for x in rps])
        c_b = np.array([ceiling(x) for x in bps])
        rn, bn = rpk / c_r, bpk / c_b
        c = ceiling(p)
        print(f"  {int(p * 100):2d}%    {c:6.3f}        {rn.mean():5.2f} [{np.percentile(rn, 5):5.2f}]"
              f"                   {bn.mean():5.2f} [{np.percentile(bn, 95):5.2f}]                      {SECOND_PEAK_CUTOFF / c:5.2f}")
    print("\nIf the raw cutoff's fraction of ceiling differs a lot between rows (0.08/ceiling), the plain cutoff is asking for")
    print("different amounts of order at different ON fractions. A single cutoff on the normalised score would not.")

    header("SUMMARY  (a FAIL means the idea does not work as hoped; send me the whole printout)")
    ring_ok = np.mean((ring_store[(0.20, 0.28)][0] > SECOND_PEAK_CUTOFF) & (ring_store[(0.20, 0.28)][1] < -0.15))
    print(f"[{'PASS' if blob_fp[0.15] == 0 else 'FAIL'}] D = 0.15 removes every false positive from the blob fields "
          f"(sum of false-positive rates {blob_fp[0.15]:.2f}; plain cutoff alone was not zero in the first mock test)")
    print(f"[{'PASS' if ring_ok >= 0.9 else 'FAIL'}] D = 0.15 still calls at least 90% of w=0.20, 28% ON rings TURING (measured {ring_ok:.2f})")


if __name__ == "__main__":
    run()
