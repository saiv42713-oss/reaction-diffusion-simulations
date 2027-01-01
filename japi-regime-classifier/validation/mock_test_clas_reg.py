"""
Mock tests for second_peak_height(). No simulation, only made-up fields with known answers.

Math used (all for a pattern whose power sits in a ring of wavenumber k0, i.e. any stripe / spot / hex
pattern of one repeat length, averaged over directions):

  1. Radial autocorrelation of such a pattern is   rho(r) = J0(k0 r) * exp(-(sigma_k r)^2 / 2)
     J0 = Bessel function, sigma_k = spread of the ring.  w = sigma_k / k0 is the "relative ring width"
     (0 = perfect lattice, bigger = more disordered).
  2. J0 first minimum:  k0 r = 3.8317, value -0.4028   (the "first dip")
     J0 next maximum:   k0 r = 7.0156, value +0.3001   (the "second peak")
     So for a perfect pattern the second peak is 0.3001, NOT 1, and it sits at 1.83 x the dip distance
     (that is why the window is 1.5-2.5 x the dip index).
  3. With disorder the second peak is multiplied by exp(-(w * 7.0156)^2 / 2).
  4. If the field is a two-level ON/OFF picture (a Gaussian field cut at a level so a fraction p is ON),
     the correlation is scaled down:
        median cut (p = 0.5):  rho_bin = (2/pi) * arcsin(rho)                      (exact)
        any p, leading order:  rho_bin ~ rho * phi(t)^2 / (p (1-p)),  t = Phi^-1(1-p), phi = normal density
     so even a PERFECT pattern cannot score above 0.3001 * phi(t)^2 / (p(1-p)) when only a fraction p is ON.
  5. White noise: each lag has std ~ 1/N, radial averaging over ~2*pi*r lags -> noise level ~ 1/(N sqrt(2 pi r)).
"""
import time
import warnings

import numpy as np

from classify_regime import second_peak_height, SECOND_PEAK_CUTOFF
from mock_dip_depth_test import J0_MAX, LAM, N, ND, binarize, header, ring_field, smooth_noise
from res_analysis.radial_autocor_npz import analyze_image_autocorrelation

warnings.filterwarnings("ignore", category=RuntimeWarning)

SEEDS = 10
K_RATIO = 7.0156        # k0 r at the second peak of J0


def warped_hex(lam, disorder, seed):
    """Hex lattice (3 cosines at 60 deg) whose positions are pushed by a smooth random displacement.
    disorder = rms displacement in units of lam."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:N, 0:N].astype(float)
    ux = smooth_noise(lam, rng.integers(1 << 30)) * disorder * lam
    uy = smooth_noise(lam, rng.integers(1 << 30)) * disorder * lam
    xx, yy = x + ux, y + uy
    k = 2 * np.pi / lam
    out = np.zeros((N, N))
    for ang in (0.0, np.pi / 3, 2 * np.pi / 3):
        out += np.cos(k * (np.cos(ang) * xx + np.sin(ang) * yy))
    out -= out.mean()
    return out / out.std()


# ------------------------------------------------------------------ predictions
def pred_cont(w):
    return J0_MAX * np.exp(-0.5 * (w * K_RATIO) ** 2)


def pred_bin_median(w):
    return (2 / np.pi) * np.arcsin(pred_cont(w))


def bin_factor(p):
    t = ND.inv_cdf(1 - p)
    return ND.pdf(t) ** 2 / (p * (1 - p))


def measure(make, seeds=SEEDS):
    h = np.array([second_peak_height(make(s)) for s in range(seeds)])
    return h.mean(), h.std()


# ------------------------------------------------------------------ tests
def test0_sanity():
    header("TEST 0  sanity: what does analyze_image_autocorrelation return?")
    f = ring_field(LAM, 0.10, 0)
    t0 = time.time()
    _, df = analyze_image_autocorrelation(f)
    dt = time.time() - t0
    rac = df["radial_autocorrelation"].values
    print(f"one call took {dt:.3f} s; length {len(rac)}; NaNs {int(np.isnan(rac).sum())}")
    print("first 4 values (value at lag 0 should be 1.0 if it is normalised):", np.round(rac[:4], 3))
    r = rac[~np.isnan(rac)]
    i = int(np.argmin(r[: int(1.2 * LAM)]))
    print(f"lowest value in first 1.2 wavelengths: {r[i]:.3f} at index {i}"
          f"   (math says about -0.40 at about {3.8317 / (2 * np.pi) * LAM:.1f})")


def test1_ring_width():
    header("TEST 1  ring-width sweep: measured second-peak height vs the math")
    print(f"repeat length {LAM:.0f} cells, {SEEDS} random fields per row, cutoff {SECOND_PEAK_CUTOFF}")
    print(" w     pred(cont)  meas(cont)      pred(50% ON)  meas(50% ON)   label(50% ON)")
    rows = []
    for w in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40):
        mc, sc = measure(lambda s, w=w: ring_field(LAM, w, s))
        mb, sb = measure(lambda s, w=w: binarize(ring_field(LAM, w, s), 0.5))
        lab = "TURING" if mb > SECOND_PEAK_CUTOFF else "IRREGULAR"
        rows.append((w, mc, mb))
        print(f"{w:4.2f}   {pred_cont(w):6.3f}    {mc:6.3f}+-{sc:.3f}     {pred_bin_median(w):6.3f}      {mb:6.3f}+-{sb:.3f}     {lab}")
    # ring width at which the 50%-ON prediction crosses the cutoff
    ws = np.linspace(0.01, 0.8, 800)
    cross = ws[np.argmax(pred_bin_median(ws) < SECOND_PEAK_CUTOFF)]
    print(f"\nmath: with 50% of cells ON, a cutoff of {SECOND_PEAK_CUTOFF} means 'IRREGULAR once the ring width "
          f"w exceeds about {cross:.2f}' (ring spread = {cross * 100:.0f}% of k0).")
    return rows


def test2_on_fraction():
    header("TEST 2  the on-fraction confound: same perfect-ish ring (w = 0.10), different fraction ON")
    print("If the measure only reflected order, every row would score alike. Math says it cannot.")
    print(" frac ON   ceiling(w=0)   predicted(w=0.10)   measured")
    w = 0.10
    out = []
    for p in (0.04, 0.10, 0.28, 0.50, 0.70, 0.90):
        pred = pred_cont(w) * bin_factor(p)
        m, s = measure(lambda sd, p=p: binarize(ring_field(LAM, w, sd), p))
        out.append((p, m))
        print(f"  {p:4.2f}      {J0_MAX * bin_factor(p):6.3f}         {pred:6.3f}          {m:6.3f}+-{s:.3f}")
    print(f"\ncutoff = {SECOND_PEAK_CUTOFF}.  Any row whose CEILING is below the cutoff would be called IRREGULAR "
          f"even if the pattern were perfect.")
    print("bi=12 had about 3.6% of cells above ka and bi=5 about 28%: compare with the first and third rows.")
    return out


def test3_positional_disorder():
    header("TEST 3  hex lattice with growing positional disorder (rms push in units of the repeat length)")
    print(" disorder   cont      28% ON     50% ON     label(28% ON)")
    for d in (0.0, 0.05, 0.10, 0.20, 0.30, 0.50):
        mc, _ = measure(lambda s, d=d: warped_hex(LAM, d, s))
        m28, _ = measure(lambda s, d=d: binarize(warped_hex(LAM, d, s), 0.28))
        m50, _ = measure(lambda s, d=d: binarize(warped_hex(LAM, d, s), 0.50))
        lab = "TURING" if m28 > SECOND_PEAK_CUTOFF else "IRREGULAR"
        print(f"  {d:4.2f}    {mc:6.3f}    {m28:6.3f}     {m50:6.3f}     {lab}")


def test4_false_positives():
    header("TEST 4  patterns with NO repeat length: how often do they score above the cutoff?")
    reps = 100
    res = {}
    h = np.array([second_peak_height(np.random.default_rng(s).standard_normal((N, N))) for s in range(reps)])
    res["white noise"] = h
    for sig in (3, 5, 8):
        for p in (0.28, 0.50):
            h = np.array([second_peak_height(binarize(smooth_noise(sig, s), p)) for s in range(reps)])
            res[f"blobs sigma={sig}, {int(p * 100)}% ON"] = h
    print(f"{reps} fields each. noise level predicted by math: about 1/(N*sqrt(2*pi*r)) = "
          f"{1 / (N * np.sqrt(2 * np.pi * 10)):.4f} at r=10")
    print(" case                          mean     max     fraction above cutoff")
    bad = 0
    for k, h in res.items():
        frac = float(np.mean(h > SECOND_PEAK_CUTOFF))
        bad += frac > 0
        print(f" {k:28s} {h.mean():6.3f}  {h.max():6.3f}     {frac:.2f}")
    try:
        z = second_peak_height(np.full((N, N), 0.7))
        print(f" flat field                   {z:6.3f}   (should be 0)")
    except Exception as e:                      # noqa: BLE001
        print(f" flat field raised {type(e).__name__}: {e}   <- tell me, the real runs could hit this")
    return bad


def main():
    test0_sanity()
    rows = test1_ring_width()
    test2_on_fraction()
    test3_positional_disorder()
    bad = test4_false_positives()

    header("SUMMARY  (expectations from the math; a FAIL means the measure or my math is wrong)")
    w05 = [r for r in rows if r[0] == 0.05][0]
    ok1 = abs(w05[1] - pred_cont(0.05)) < 0.06
    ok2 = abs([r for r in rows if r[0] == 0.10][0][2] - pred_bin_median(0.10)) < 0.05
    print(f"[{'PASS' if ok1 else 'FAIL'}] narrow ring, continuous field: measured {w05[1]:.3f} vs math {pred_cont(0.05):.3f}")
    print(f"[{'PASS' if ok2 else 'FAIL'}] w=0.10, 50% ON: measured near the arcsine prediction {pred_bin_median(0.10):.3f}")
    print(f"[{'PASS' if bad == 0 else 'FAIL'}] no false positives from noise or from blobs with no repeat length")


if __name__ == "__main__":
    main()
