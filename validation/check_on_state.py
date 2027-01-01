"""
Checks the uniform ON states that classify_regime.py gets from the lab's solver (finding_steady_states.py, not edited).

  python3 check_on_state.py          about 10 seconds, no simulation

At a true steady state both reaction equations are 0:  ba*h(A, I) - da*A = 0  and  bi*h(A, I) - db*I = 0.
Two questions are asked for every point where the solver reports an ON state:
  strict    is the larger of the two residuals below RESIDUAL_MAX at the numbers the solver returned?
  exists    is there any exact steady state within NEAR of them that is stable without a wave? If not, the state is false.
The solver rounds A and I to 3 decimals, so strict fails for almost every point. That alone does not mean the state is wrong.
A point that fails exists is the real problem: the classifier then starts near a state that is not there.
Writes on_state_check.csv.
"""
import collections
import csv

import numpy as np

import classify_regime as cr
from finding_steady_states import fast_stable_steady_state, hill_with_grads
from wedge_gate import _uniform_states, japi_wedge_info

RESIDUAL_MAX = 1e-9    # given by Sai in the audit fix request. No other source
NEAR = 0.05            # chosen by us: the solver stops at 5 * 5e-4 in H, and A = ba * H, so A can be off by about ba * 0.0025


def residual(params, a, i):
    """In: the circuit and a state. Out: the larger of the two reaction residuals."""
    h = hill_with_grads(a, i, params["act_half_sat"], params["inh_half_sat"], params["act_hill_coeff"], params["inh_hill_coeff"])[0]
    return max(abs(params["act_prod_rate"] * h - params["act_decay_rate"] * a),
               abs(params["inh_prod_rate"] * h - params["inh_decay_rate"] * i))


def check(ba, bi):
    """In: ba and bi. Out: a row, or None if the solver reports no ON state."""
    p = {**cr.BASE_PARAMS, "act_prod_rate": ba, "inh_prod_rate": bi}
    a, i, _ = fast_stable_steady_state(p, activator_type="juxtacrine")
    if a <= 0:
        return None
    ra, ri = ba / p["act_decay_rate"], bi / p["inh_decay_rate"]
    roots = _uniform_states(ra, ri, p["act_half_sat"], p["inh_half_sat"], p["act_hill_coeff"], p["inh_hill_coeff"])
    exact = min((ra * H for H in roots), key=lambda x: abs(x - a), default=float("nan"))
    near = bool(abs(exact - a) < NEAR)
    wedge = japi_wedge_info(p)
    r0 = residual(p, a, i)
    return dict(ba=ba, bi=bi, solver_A=a, solver_I=i, residual=f"{r0:.2e}", strict_ok=bool(r0 < RESIDUAL_MAX),
                nearest_exact_A=round(exact, 6), exact_residual=f"{residual(p, exact, ri / ra * exact):.1e}" if near else "",
                exists=near and wedge["wedge_status"] != "no_uniform_on_state", **wedge)


def main():
    """In: nothing. Out: nothing. Writes the csv file and prints a summary."""
    grid = [(float(a), float(b)) for a in np.arange(1.0, 10.01, 0.5) for b in np.arange(1.0, 32.01, 0.5)]
    rows = [r for r in (check(a, b) for a, b in grid) if r]
    with open("on_state_check.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(grid)} points checked, the solver reports an ON state at {len(rows)}")
    print(f"strict: {sum(not r['strict_ok'] for r in rows)} of {len(rows)} have a residual of {RESIDUAL_MAX} or more "
          f"(largest {max(float(r['residual']) for r in rows):.1e}). The solver rounds to 3 decimals.")
    false = [r for r in rows if not r["exists"]]
    print(f"false ON states (no exact stable state within {NEAR}): {len(false)}")
    for ba in sorted({r["ba"] for r in false}):
        mine = [r for r in false if r["ba"] == ba]
        print(f"  ba={ba:g}: bi from {mine[0]['bi']:g} to {mine[-1]['bi']:g}, {len(mine)} points, solver A at most "
              f"{max(r['solver_A'] for r in mine)}")
    false_points = {(r["ba"], r["bi"]) for r in false}
    for bi in (9.5, 10.0, 10.5):
        print(f"ba=1.5 bi={bi:g} is {'one of them' if (1.5, bi) in false_points else 'not one of them'}")
    print("by wedge status:", dict(collections.Counter(r["wedge_status"] for r in false)))


if __name__ == "__main__":
    main()
