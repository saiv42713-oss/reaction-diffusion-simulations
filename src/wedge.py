"""
Draws the map of the Turing wedge: for each pair (ba, bi) it asks wedge_gate.py which of three cases applies.
  turing_unstable      a stable uniform ON state exists and a wave destabilises it, so the point is inside the wedge
  uniform_stable       a stable uniform ON state exists and no wave destabilises it
  no_uniform_on_state  there is no stable uniform ON state
No simulation is run.

  python3 wedge.py                                   writes wedge.csv and wedge.png (ba and bi 1 to 10, the range of Fig. 1H)
  python3 wedge.py --extrapolate                     bi up to 32. This is extrapolation, the paper never screened it
  python3 wedge.py --bi-max 8 --bi-step 0.5          another range or step
  python3 wedge.py --compare ../circuits/results/japi_linear_grid.csv     also compares with an older table
"""
import argparse
import collections
import csv
import os

import numpy as np

import constants
from wedge_gate import japi_wedge_info, japi_wedge_status

# Same values as BASE_PARAMS in classify_regime.py, where the source of each number is given.
P = {"act_half_sat": 1.0, "inh_half_sat": 1.0, "act_decay_rate": 1.0, "inh_decay_rate": 0.5,
     "inh_diffusion": 10.0, "act_hill_coeff": 3, "inh_hill_coeff": 3}


def status(ba, bi, p=P):
    """In: the activator and inhibitor production rates, and the other parameters.
    Out: one of the three words listed at the top of this file."""
    return japi_wedge_status({**p, "act_prod_rate": ba, "inh_prod_rate": bi})


def draw_map(st, bas, bis, ba_step, bi_step, path):
    """In: the status of every point, the two axes, their steps, and the file name.
    Out: nothing. Saves the picture."""
    import matplotlib
    matplotlib.use("Agg")                        # draw to a file, do not open a window
    import matplotlib.pyplot as plt
    import matplotlib.patches as mp
    from matplotlib.colors import ListedColormap
    code = {"no_uniform_on_state": 0, "uniform_stable": 1, "turing_unstable": 2}
    Z = np.array([[code[st[(float(ba), float(bi))]] for ba in bas] for bi in bis])
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    ax.imshow(Z, origin="lower", cmap=ListedColormap(["#d9d9d9", "#9ecae1", "#d7301f"]), vmin=0, vmax=2, aspect="auto",
              extent=[bas[0] - ba_step / 2, bas[-1] + ba_step / 2, bis[0] - bi_step / 2, bis[-1] + bi_step / 2])
    ax.set_xlabel("ba (activator production)")
    ax.set_ylabel("bi (inhibitor production)")
    ax.set_title("JAPI linear-stability wedge (hex lattice)")
    ax.legend(handles=[mp.Patch(color="#d7301f", label="Turing-unstable (wedge)"),
                       mp.Patch(color="#9ecae1", label="uniform ON stable"),
                       mp.Patch(color="#d9d9d9", label="no stable uniform ON")], loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=150)


def compare_with(path, st):
    """In: a csv file with columns ba, bi, status, and our own results.
    Out: nothing. Prints how many shared points differ, and the first 20 of them."""
    if not os.path.exists(path):
        print("Cannot find", path)
        return
    with open(path) as f:
        theirs = {(round(float(r["ba"]), 3), round(float(r["bi"]), 3)): r["status"] for r in csv.DictReader(f)}
    shared = [k for k in theirs if k in st]
    differ = [k for k in shared if theirs[k] != st[k]]
    print(f"compare: {len(shared)} shared points, {len(differ)} differ")
    for k in differ[:20]:
        print(f"  ba={k[0]:g} bi={k[1]:g}  yours={theirs[k]}  wedge.py={st[k]}")


def main():
    """In: the command line.
    Out: nothing. Writes the csv file and the picture."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--ba-max", type=float, default=constants.BA_MAX)
    ap.add_argument("--ba-step", type=float, default=constants.BA_STEP)
    ap.add_argument("--bi-max", type=float, default=constants.BI_MAX)
    ap.add_argument("--extrapolate", action="store_true", help="bi up to 32, beyond the range of the paper")
    ap.add_argument("--bi-step", type=float, default=constants.BI_STEP)
    ap.add_argument("--out", default="wedge")
    ap.add_argument("--compare", default=None)
    a = ap.parse_args()
    if a.extrapolate:
        a.bi_max = constants.OLD_BI_MAX
    if a.bi_max > 10 or a.ba_max > 10:
        print("EXTRAPOLATION: the paper screens production rates from 1 to 10 only (Methods, Fig. 1H)")
    bas = np.arange(1.0, a.ba_max + 1e-9, a.ba_step)          # the 1e-9 makes sure the last value is included
    bis = np.arange(1.0, a.bi_max + 1e-9, a.bi_step)
    rows = []
    for ba in bas:
        for bi in bis:
            info = japi_wedge_info({**P, "act_prod_rate": float(ba), "inh_prod_rate": float(bi)})
            rows.append((float(ba), float(bi), info["wedge_status"], info["needs_marginal_rule"]))
    with open(a.out + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        # needs_marginal_rule is True where the status depends on the MARGINAL rule in wedge_gate.py
        w.writerow(["ba", "bi", "status", "needs_marginal_rule"])
        w.writerows(rows)
    print(f"{len(rows)} points saved to {a.out}.csv:", dict(collections.Counter(r[2] for r in rows)))

    st = {(ba, bi): s for ba, bi, s, _ in rows}
    draw_map(st, bas, bis, a.ba_step, a.bi_step, a.out + ".png")
    print(f"picture saved to {a.out}.png")
    if a.compare:
        compare_with(a.compare, st)


if __name__ == "__main__":
    main()
