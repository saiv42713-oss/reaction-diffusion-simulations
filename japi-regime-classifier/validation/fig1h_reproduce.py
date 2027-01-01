"""
Reproduce the paper's Fig. 1H map for JAPI with our own 1D code.

What this checks: the paper (Methods, Defining Patterning Regimes) sorts each
(ba, bi) point into OFF, ON, TURING or IRREGULAR using two 1D runs:
  (i)  a random start, 5% noise around the ON state (decides TURING)
  (ii) a central spike of activator (decides OFF, ON or IRREGULAR)
We repeat both on the same 10 x 10 grid of integer (ba, bi) points and compare
with the colour of each tile in the paper's Fig. 1H.

Settings are the ones in the Fig. 1H legend: na = ni = 3, gamma = 0.5, Di = 10.
We use ka = ki = 1, da = 1, db = 0.5, dt = 0.01, dx = 1, no flux at the ends.

How to run (about 5 minutes on 8 cores):
    python3 fig1h_reproduce.py --jobs 8 --spike 3
Needs only numpy. It does not touch classify_regime.py or the lab files.

The tile colours were read from the paper's PDF (Fig. 1H) by sampling the pixel
at the centre of each tile. They are written out below so anyone can check them.
"""
import argparse
import csv
from multiprocessing import Pool

import numpy as np

# Model settings (same as the 2D code, in 1D)
DA, DB, DI, HILL = 1.0, 0.5, 10.0, 3
DT = 0.01
SAVE_GAP = 200        # the paper compares saved points 200 steps apart
STOP_BELOW = 1e-4     # the paper's stopping threshold
MAX_STEPS = 50000     # the paper's cap for 1D runs
MIN_STEPS = 1000      # our choice, so a quiet start is not mistaken for settled

# Paper Fig. 1H, rows are bi = 10 down to 1, columns are ba = 1 to 10.
# O = off (grey), I = irregular (blue), P = periodic (orange), N = on (green).
PAPER_ROWS = {
    10: "OOOOOIIIIP", 9: "OOOOOIIIIP", 8: "OOOOOIIIPP", 7: "OOOOIIIPPP",
    6: "OOOOIIIPPP", 5: "OOOIIIPPPP", 4: "OOOIIPPPNN", 3: "OOOIPPNNNN",
    2: "OOIPNNNNNN", 1: "OONNNNNNNN",
}
NAMES = {"O": "OFF", "I": "IRREGULAR", "P": "TURING", "N": "ON"}


def paper_tiles():
    return {(ba, bi): NAMES[row[ba - 1]]
            for bi, row in PAPER_ROWS.items() for ba in range(1, 11)}


# ---------- uniform states and linear stability ----------

def uniform_states(ba, bi):
    """Positive uniform steady states (the h values), from a cubic in h."""
    coeffs = [ba ** 3 + (bi / DB) ** 3, -ba ** 3, 0.0, 1.0]
    roots = np.roots(coeffs)
    real = roots[(abs(roots.imag) < 1e-9) & (roots.real > 1e-9)].real
    return sorted(real)


def jacobian(ba, bi, h, g):
    """2x2 Jacobian at the uniform state. g = cos(q) is the neighbour kernel."""
    A, I = ba * h / DA, bi * h / DB
    u, v = A ** HILL, I ** HILL
    d = (1 + u + v) ** 2
    h_s = HILL * A ** (HILL - 1) * (1 + v) / d
    h_i = -HILL * I ** (HILL - 1) * u / d
    return np.array([[ba * h_s * g - DA, ba * h_i],
                     [bi * h_s * g, bi * h_i - DB - DI * 2 * (1 - g)]])


MARGINAL = 1e-9   # a growth rate this close to zero counts as marginal, not unstable


def stable_on_state(ba, bi):
    """The uniform ON state that is stable without diffusion, or None.

    The tile (10, 10) has its ON state exactly on a Hopf boundary (the trace of
    the Jacobian is 0 there). Rounding decides the sign of a number near 1e-16,
    so different machines disagree. We treat anything within MARGINAL of zero
    as stable, so the answer does not depend on the machine.
    """
    best = None
    for h in uniform_states(ba, bi):
        if max(np.linalg.eigvals(jacobian(ba, bi, h, 1.0)).real) < MARGINAL:
            best = h
    return best


def linear_unstable(ba, bi):
    """True if diffusion destabilises a stable uniform ON state (1D kernel)."""
    h = stable_on_state(ba, bi)
    if h is None:
        return False
    for g in np.linspace(-1, 1, 1500, endpoint=False):
        if max(np.linalg.eigvals(jacobian(ba, bi, h, g)).real) > 1e-9:
            return True
    return False


# ---------- the 1D simulation ----------

def run_line(ba, bi, n, A, I):
    """Explicit Euler on a line of n cells. Returns final A, steps, converged."""
    count = np.full(n, 2.0)
    count[0] = count[-1] = 1.0
    prev = None
    for step in range(1, MAX_STEPS + 1):
        sum_a = np.zeros(n)
        sum_i = np.zeros(n)
        sum_a[1:] += A[:-1]
        sum_a[:-1] += A[1:]
        sum_i[1:] += I[:-1]
        sum_i[:-1] += I[1:]
        s = sum_a / count
        u = s ** HILL
        h = u / (1 + u + I ** HILL)
        A_new = A + DT * (ba * h - DA * A)
        I_new = I + DT * (bi * h - DB * I + DI * (sum_i - count * I))
        A, I = A_new, I_new
        if step % SAVE_GAP == 0:
            if prev is not None and step >= MIN_STEPS:
                change = (np.abs(A - prev[0]) + np.abs(I - prev[1])).sum() / (2 * n)
                if change < STOP_BELOW:
                    return A, step, True
            prev = (A.copy(), I.copy())
    return A, MAX_STEPS, False


def describe(A):
    """Outcome of a spike run: vanished, all_on, single or multi, plus ON width."""
    top = A.max()
    if top < 0.05:
        return "vanished", 0.0
    on = A > 0.5 * top
    pieces = int(np.sum(on[1:] & ~on[:-1]) + on[0])
    if on.mean() > 0.9:
        return "all_on", float(on.sum())
    return ("single" if pieces == 1 else "multi"), float(on.sum())


def spike_outcome(ba, bi, height, n):
    """Central activator spike of the given height on an empty line."""
    A = np.zeros(n)
    A[n // 2] = height
    A, steps, ok = run_line(ba, bi, n, A, np.zeros(n))
    tag, width = describe(A)
    return tag, width, ok


def is_periodic(field):
    """True if the autocorrelation goes clearly negative and then clearly positive again."""
    x = field - field.mean()
    ac = np.correlate(x, x, "full")[len(x) - 1:]
    if ac[0] <= 0:
        return False
    ac = ac / ac[0]
    neg = np.where(ac < -0.1)[0]
    return bool(len(neg) > 0 and (ac[neg[0]:] > 0.1).any())


def random_start_patterned(ba, bi, n=100, seed=12345):
    """5% noise around the stable ON state.

    Returns (patterned, converged, periodic). patterned means the middle of the
    line varies by more than 10%. periodic adds an autocorrelation check, so a
    messy non periodic result is not counted as a Turing pattern.
    """
    h = stable_on_state(ba, bi)
    if h is None:
        return None, None, None
    rng = np.random.default_rng(seed)
    A0, I0 = ba * h / DA, bi * h / DB
    A = A0 * (1 + 0.05 * rng.uniform(-1, 1, n))
    I = I0 * (1 + 0.05 * rng.uniform(-1, 1, n))
    A, steps, ok = run_line(ba, bi, n, A, I)
    inner = A[10:-10]
    patterned = bool(inner.std() / max(inner.mean(), 1e-9) > 0.1)
    return patterned, bool(ok), (is_periodic(inner) if patterned else None)


def noise_start_patterned(ba, bi, n=100, seed=1):
    """Control for tiles with no stable ON state: start from plain noise on 0 to 2.

    These tiles are never tried by the random start above. This shows what
    they do, so a missing TURING call is not just a skipped test.
    """
    rng = np.random.default_rng(seed)
    A = rng.uniform(0, 2, n)
    I = rng.uniform(0, 2, n)
    A, steps, ok = run_line(ba, bi, n, A, I)
    inner = A[10:-10]
    patterned = bool(inner.std() / max(inner.mean(), 1e-9) > 0.1 and inner.mean() > 0.01)
    return patterned, bool(ok), (is_periodic(inner) if patterned else None)


# ---------- one tile ----------

def classify_tile(args):
    ba, bi, height = args
    lsa = linear_unstable(ba, bi)
    # a tile is marginal if its ON state has a growth rate within MARGINAL of zero.
    # This test does not depend on which side rounding lands on, so it is the same on every machine.
    marginal_flag = any(abs(max(np.linalg.eigvals(jacobian(ba, bi, h, 1.0)).real)) < MARGINAL
                        for h in uniform_states(ba, bi))
    noise_note = ""
    if stable_on_state(ba, bi) is None:
        p, ok, per = noise_start_patterned(ba, bi)
        noise_note = f"patterned={p} converged={ok} periodic={per}"
    patterned, rand_ok, rand_periodic = random_start_patterned(ba, bi)
    if patterned and rand_periodic:
        label, how = "TURING", "random start"
        spike_note = ""
    else:
        runs = [spike_outcome(ba, bi, height, n) for n in (100, 200)]
        (t1, w1, c1), (t2, w2, c2) = runs
        spike_note = f"{t1}/{t2}"
        if t1 != t2:
            label = "UNSTABLE"
        elif t1 == "vanished":
            label = "OFF"
        elif t1 == "all_on":
            label = "ON"
        elif t1 == "single" and abs(w1 - w2) <= 0.2 * max(w1, w2):
            label = "IRREGULAR"
        else:
            label = "OTHER:" + t1
        how = "spike"
    return {"ba": ba, "bi": bi, "ours": label, "decided_by": how,
            "linear_unstable": lsa, "random_start_patterned": patterned,
            "random_start_converged": rand_ok, "random_start_periodic": rand_periodic,
            "noise_start_note": noise_note, "needs_marginal_rule": marginal_flag,
            "spike_100_200": spike_note}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--spike", type=float, default=3.0, help="central spike height")
    ap.add_argument("--out", default="fig1h_reproduce_results.csv")
    a = ap.parse_args()

    paper = paper_tiles()
    jobs = [(ba, bi, a.spike) for bi in range(1, 11) for ba in range(1, 11)]
    with Pool(a.jobs) as pool:
        rows = pool.map(classify_tile, jobs)
    for r in rows:
        r["paper"] = paper[(r["ba"], r["bi"])]
        r["agree"] = r["ours"] == r["paper"]

    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    code = {"OFF": "O", "ON": "N", "TURING": "P", "IRREGULAR": "I"}
    table = {(r["ba"], r["bi"]): r for r in rows}
    n_marg = [r for r in rows if r["needs_marginal_rule"]]
    n_agree = sum(r["agree"] for r in rows)
    n_clean = sum(r["agree"] for r in rows if not r["needs_marginal_rule"])
    print(f"\nspike height {a.spike}: {n_agree} of 100 tiles agree with Fig. 1H")
    print(f"Without the tie rule: {n_clean} of {100 - len(n_marg)} non marginal tiles agree; "
          f"{len(n_marg)} marginal tile(s) {[(r['ba'], r['bi']) for r in n_marg]} depend on rounding.")
    print("rows are bi = 10 down to 1, columns ba = 1 to 10. Capital = agrees, lower case or ? = differs\n")
    for bi in range(10, 0, -1):
        line = []
        for ba in range(1, 11):
            r = table[(ba, bi)]
            c = code.get(r["ours"], "?")
            line.append(c if r["agree"] else c.lower())
        print(f"{bi:2d} " + " ".join(line))
    lsa_p = {(r["ba"], r["bi"]) for r in rows if r["linear_unstable"]}
    paper_p = {k for k, v in paper.items() if v == "TURING"}
    sim_p = {(r["ba"], r["bi"]) for r in rows if r["random_start_patterned"]}
    print(f"\nPaper TURING tiles: {len(paper_p)}. Linear stability finds {len(lsa_p)} "
          f"({len(lsa_p & paper_p)} shared). Random start patterns {len(sim_p)} "
          f"({len(sim_p & paper_p)} shared).")
    rs = [r for r in rows if r["random_start_patterned"]]
    print(f"Random start runs that patterned: {len(rs)}. Reached the paper's stopping rule: "
          f"{sum(bool(r['random_start_converged']) for r in rs)}. Periodic: "
          f"{sum(bool(r['random_start_periodic']) for r in rs)}.")
    print("Random start only runs where a stable ON state exists, and it agrees with linear "
          "stability, so these count as one line of evidence, not two.")
    skipped = [r for r in rows if r["noise_start_note"]]
    pat = [r for r in skipped if "patterned=True" in r["noise_start_note"]]
    print(f"Tiles with no stable ON state (never random started): {len(skipped)}. "
          f"Plain noise start patterned on {len(pat)}; paper labels on those: "
          f"{sorted({paper[(r['ba'], r['bi'])] for r in pat})}.")
    print(f"Results written to {a.out}")


if __name__ == "__main__":
    main()