"""
Asks one question about a circuit, without any simulation: is there a uniform ON state that is stable by itself, but that
a wave across the cells can destabilise? If yes, the circuit is inside the Turing wedge.

The equations are the same as in simulation_2D.py:
  dA/dt = ba*h(S, I) - da*A          S = mean activator of the 6 neighbours
  dI/dt = bi*h(S, I) - db*I + Di*(sum of the 6 neighbours' I - 6*I)
For a wave, S becomes g*A and the diffusion term becomes -6*Di*(1 - g)*I. The number g depends on the wavelength.
This is the paper's Supp. Note 1, Eq. 24, with g for the hex grid in place of cos(q) for a line of cells.
"""
import numpy as np

# The numbers and their sources are in constants.py.
# MARGINAL: a uniform state whose own growth rate is this close to zero counts as stable. At ba = bi = 10 the trace of the
# Jacobian is exactly 0, so rounding would decide its sign. The rule was added after the Fig. 1H comparison had shown a
# mismatch at (10, 10), so that tile is not independent evidence.
from constants import BISECTION_STEPS, GROWTH_TOL, MARGINAL, ROOT_GRID_POINTS, WAVE_MAX, WAVE_MIN, WAVE_POINTS


def _hill(S, I, ka, ki, n, m):
    """In: activator signal S, inhibitor I, the half saturation levels and the Hill powers.
    Out: the Hill response h, its slope in S, and its slope in I."""
    u = (S / ka) ** n
    v = (I / ki) ** m
    D = 1.0 + u + v
    h = u / D
    hS = (n * u / S) * (1.0 + v) / D**2 if S > 0 else 0.0
    hI = -(m * u * v / I) / D**2 if I > 0 else 0.0
    return h, hS, hI


def _uniform_states(ra, ri, ka, ki, n, m):
    """In: ra = ba/da, ri = bi/db, the half saturation levels and the Hill powers.
    Out: a list of every H above 0 with H = h(ra*H, ri*H). Each one is a uniform steady state."""
    def f(H):
        """In: a trial value H.
        Out: h minus H, which is 0 at a steady state."""
        return _hill(ra * H, ri * H, ka, ki, n, m)[0] - H

    # Find where f changes sign. The whole grid is done at once because a python loop over it is slow.
    grid = np.linspace(1e-6, 1.0, ROOT_GRID_POINTS)
    u, v = (ra * grid / ka) ** n, (ri * grid / ki) ** m
    vals = u / (1.0 + u + v) - grid
    roots = []
    for k in np.where(vals[:-1] * vals[1:] < 0)[0]:
        lo, hi = grid[k], grid[k + 1]
        for _ in range(BISECTION_STEPS):         # keep the half where the sign changes
            mid = 0.5 * (lo + hi)
            if f(lo) * f(mid) <= 0:
                hi = mid
            else:
                lo = mid
        roots.append(0.5 * (lo + hi))
    return roots


def japi_wedge_status(params):
    """In: the parameter dictionary of a circuit.
    Out: 'turing_unstable', 'uniform_stable' or 'no_uniform_on_state'."""
    return japi_wedge_info(params)["wedge_status"]


def japi_wedge_info(params):
    """In: the parameter dictionary of a circuit.
    Out: a dictionary with wedge_status (one of the three words above) and needs_marginal_rule, which is True if the
    status would be different without the MARGINAL rule."""
    status = _wedge_status(params, MARGINAL)
    return dict(wedge_status=status, needs_marginal_rule=status != _wedge_status(params, 0.0))


def _wedge_status(params, marginal):
    """In: the parameter dictionary, and how close to zero a growth rate may be and still count as stable.
    Out: one of the three status words."""
    ba, da = params["act_prod_rate"], params["act_decay_rate"]
    bi, db, Di = params["inh_prod_rate"], params["inh_decay_rate"], params["inh_diffusion"]
    ka, ki = params["act_half_sat"], params["inh_half_sat"]
    n, m = params["act_hill_coeff"], params["inh_hill_coeff"]
    ra, ri = ba / da, bi / db

    def growth_rate(H, gs):
        """In: a steady state H and an array of wave numbers g.
        Out: the fastest growth rate over those waves. Positive means a small disturbance grows."""
        _, hS, hI = _hill(ra * H, ri * H, ka, ki, n, m)
        J = np.empty((len(gs), 2, 2))            # one 2x2 matrix of the linearised equations per wave
        J[:, 0, 0], J[:, 0, 1] = ba * hS * gs - da, ba * hI
        J[:, 1, 0], J[:, 1, 1] = bi * hS * gs, bi * hI - db - Di * 6.0 * (1.0 - gs)
        return np.linalg.eigvals(J).real.max()

    status = "no_uniform_on_state"
    for H in _uniform_states(ra, ri, ka, ki, n, m):
        if growth_rate(H, np.array([WAVE_MAX])) >= marginal:
            continue                             # this state is not even stable without a wave, so it does not count
        waves = np.linspace(WAVE_MIN, WAVE_MAX, WAVE_POINTS)[:-1]      # leave out g = 1, which was just tested
        if growth_rate(H, waves) > GROWTH_TOL:
            return "turing_unstable"
        status = "uniform_stable"
    return status


if __name__ == "__main__":
    base = {"act_half_sat": 1.0, "inh_half_sat": 1.0, "act_decay_rate": 1.0, "inh_decay_rate": 0.5,
            "inh_diffusion": 10.0, "act_hill_coeff": 3, "inh_hill_coeff": 3}
    for ba, bi in [(6.5, 4.0), (6.5, 5.0), (6.5, 6.0), (3.5, 1.5), (10.0, 2.0)]:
        print(ba, bi, japi_wedge_status({**base, "act_prod_rate": ba, "inh_prod_rate": bi}))
