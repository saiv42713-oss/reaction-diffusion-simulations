"""
Made-up fields with known answers, and the wavelength that the linear theory gives for JAPI. No simulation is run here.
calibrate_nulls.py and uncertain_band.py use these functions.

Every field is 100 by 100 cells on the hex grid of simulation_2D.py: rows are sqrt(3)/2 apart and even rows sit half a cell
to the right. Distances are real distances on that grid. ON cells have the value 3 and OFF cells 0, close to the two levels
in the simulations. The edges do not wrap around, as in the simulations.
"""
import numpy as np

from wedge_gate import WAVE_MIN, _hill, _uniform_states

N = 100                                      # research plan, Phase 2: 100 x 100 hexagonal grid
_r, _c = np.mgrid[:N, :N]
X, Y = _c + 0.5 * (_r % 2 == 0), _r * np.sqrt(3) / 2
WIDTH, HEIGHT = float(N), N * np.sqrt(3) / 2
AREA = WIDTH * HEIGHT
WAVES = 300                                  # chosen by us: how many random waves are added up to make one smooth field
ON_VALUE = 3.0


def two_level(field, p):
    """In: a field and an ON fraction. Out: the field with its highest cells set to 3, so that a fraction p is ON."""
    return ON_VALUE * (field > np.quantile(field, 1 - p))


def _add_waves(kx, ky, rng):
    """In: the wave vectors and a random generator. Out: the sum of these waves with random phases, on the hex grid.
    x depends only on the column and on whether the row is even, y only on the row. So each half of the grid is one matrix
    product, which is much faster than adding the waves cell by cell."""
    phase, out = rng.uniform(0, 2 * np.pi, len(kx)), np.empty((N, N))
    for first in (0, 1):
        x, y = X[first], Y[first::2, 0]
        out[first::2] = (np.exp(1j * (np.outer(y, ky) + phase)) @ np.exp(1j * np.outer(kx, x))).real
    return out


def smooth_noise(length, rng):
    """In: the correlation length in cells. Out: smooth random noise whose correlation falls as exp(-d^2 / (2 length^2)).
    Math: such noise is a sum of waves whose vectors follow a normal distribution of width 1/length. No length repeats."""
    k = rng.normal(0, 1 / length, (2, WAVES))
    return _add_waves(*k, rng)


def ring_field(wavelength, spread, rng):
    """In: the wavelength in cells and its relative spread. Out: a mock Turing pattern: waves of one length, all directions."""
    k = 2 * np.pi / wavelength * (1 + spread * rng.standard_normal(WAVES))
    angle = rng.uniform(0, 2 * np.pi, WAVES)
    return _add_waves(k * np.cos(angle), k * np.sin(angle), rng)


def draw_dots(centres, radius):
    """In: a list of (x, y) and the dot radius. Out: a field with 3 in the dots."""
    on = np.zeros((N, N), dtype=bool)
    for x, y in centres:
        on |= (X - x) ** 2 + (Y - y) ** 2 <= radius ** 2
    return ON_VALUE * on


def random_dots(radius, spacing, target, rng):
    """In: the dot radius, the minimum distance between centres in radii (0 = none), and the ON fraction to stop at.
    Out: a field of dots placed one after another on random cells. It stops earlier if no cell is left."""
    on, free = np.zeros((N, N), dtype=bool), np.ones((N, N), dtype=bool)
    for i in rng.permutation(N * N):
        r, c = divmod(int(i), N)
        if not free[r, c]:
            continue
        d2 = (X - X[r, c]) ** 2 + (Y - Y[r, c]) ** 2
        on |= d2 <= radius ** 2
        if spacing:
            free &= d2 >= (spacing * radius) ** 2
        if on.mean() >= target:
            break
    return ON_VALUE * on


def hex_centres(spacing, jitter, rng):
    """In: the distance L between neighbours, the jitter as a fraction of L, and a random generator.
    Out: the centres of a hex lattice with a random shift and a random direction, each moved by a normal step."""
    n = int(np.ceil(1.5 * (WIDTH + HEIGHT) / spacing)) + 2
    a, b = np.mgrid[-n:n + 1, -n:n + 1]
    a, b = a + rng.random(), b + rng.random()
    x, y = spacing * (a + 0.5 * b).ravel(), spacing * (b * np.sqrt(3) / 2).ravel()
    t = rng.uniform(0, np.pi / 3)
    x, y = x * np.cos(t) - y * np.sin(t) + WIDTH / 2, x * np.sin(t) + y * np.cos(t) + HEIGHT / 2
    x, y = x + rng.normal(0, jitter * spacing, x.size), y + rng.normal(0, jitter * spacing, y.size)
    keep = (x >= 0) & (x <= WIDTH) & (y >= 0) & (y <= HEIGHT)
    return np.column_stack([x[keep], y[keep]])


def japi_wavelength(ba, bi, params):
    """In: ba, bi and the other circuit parameters.
    Out: the wavelength in cells of the fastest growing wave, or None outside the wedge.
    Math: the wave number g of wedge_gate.py is the mean of cos(q . d) over the 6 neighbours. Averaged over all directions
    of the wave this is J0(q), so q solves J0(q) = g and the wavelength is 2 pi / q. This is linear theory: it holds at the
    start of the growth, and the final pattern can be coarser."""
    from scipy.optimize import brentq
    from scipy.special import j0
    da, db, di = params["act_decay_rate"], params["inh_decay_rate"], params["inh_diffusion"]
    ka, ki, n, m = (params[k] for k in ("act_half_sat", "inh_half_sat", "act_hill_coeff", "inh_hill_coeff"))
    best = (0.0, None)
    for H in _uniform_states(ba / da, bi / db, ka, ki, n, m):
        _, hs, hi = _hill(ba / da * H, bi / db * H, ka, ki, n, m)
        g = np.linspace(max(WAVE_MIN, -0.40), 1.0, 20001)        # J0 is never below -0.4028
        J = np.empty((len(g), 2, 2))
        J[:, 0, 0], J[:, 0, 1] = ba * hs * g - da, ba * hi
        J[:, 1, 0], J[:, 1, 1] = bi * hs * g, bi * hi - db - 6 * di * (1 - g)
        growth = np.linalg.eigvals(J).real.max(axis=1)
        if growth[-1] >= 1e-9:
            continue
        i = int(np.argmax(growth[:-1]))
        if growth[i] > best[0]:
            best = (float(growth[i]), float(g[i]))
    if best[1] is None:
        return None
    return 2 * np.pi / brentq(lambda q: j0(q) - best[1], 1e-6, 3.83)
