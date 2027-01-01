"""
The label columns that every regime table in this project carries, and how to read the older tables.

  label_ungated  from the simulated fields alone
  label_gated    TURING becomes IRREGULAR outside the linear Turing wedge
  wedge_status   from (ba, bi) alone, no simulation

Older tables have one column "label". What it meant:
  labelled.csv                                    ungated (made before the gate existed)
  labelled_gated.csv, labelled_extra.csv, points_v2.csv, points_v3.csv, spike_pilot.csv    gated

A gated label can be turned back into the ungated one except when it is IRREGULAR: that may have been TURING or IRREGULAR.
In that case label_ungated is left empty, which means unknown. It is never guessed.

  python3 label_columns.py      joins the three old labelled files into labelled_v2.csv (no simulation, 1 second)
"""
import csv
import os

from classify_regime import BASE_PARAMS, apply_wedge_gate
from wedge_gate import japi_wedge_info

LABEL_FIELDS = ["label_ungated", "label_gated", "wedge_status", "needs_marginal_rule"]


def wedge_columns(ba, bi):
    """In: ba and bi.
    Out: a dictionary with wedge_status and needs_marginal_rule."""
    return japi_wedge_info({**BASE_PARAMS, "act_prod_rate": float(ba), "inh_prod_rate": float(bi)})


def upgrade_row(row, old_label_is):
    """In: a csv row, and what an old "label" column means in that file: "gated" or "ungated".
    Out: a dictionary with the four LABEL_FIELDS. New rows are returned with their own values."""
    if "label_gated" in row:
        return {k: row.get(k, "") for k in LABEL_FIELDS}
    old = (row.get("label") or "").strip().upper()
    wedge = wedge_columns(row["ba"], row["bi"])
    if old_label_is == "ungated":
        return dict(label_ungated=old, label_gated=apply_wedge_gate(old, wedge["wedge_status"]), **wedge)
    if old == "IRREGULAR":
        # Where the marginal rule moved the point into the wedge, the old gated label no longer holds either.
        return dict(label_ungated="", label_gated="" if wedge["needs_marginal_rule"] else old, **wedge)
    return dict(label_ungated=old, label_gated=old, **wedge)


def read_labelled(path):
    """In: a labelled csv file, old or new.
    Out: its rows, each with the four LABEL_FIELDS added."""
    meaning = "ungated" if os.path.basename(path) == "labelled.csv" else "gated"
    with open(path, newline="") as f:
        return [{**r, **upgrade_row(r, meaning)} for r in csv.DictReader(f)]


def main():
    """In: nothing.
    Out: nothing. Writes labelled_v2.csv."""
    points = {}
    for path in ("labelled_gated.csv", "labelled_extra.csv", "labelled.csv"):
        for r in read_labelled(path):
            new = {k: r[k] for k in LABEL_FIELDS}
            old = points.setdefault((float(r["ba"]), float(r["bi"])), dict(ba=r["ba"], bi=r["bi"], **new))
            old["label_ungated"] = old["label_ungated"] or new["label_ungated"]
    # The old runs did not save whether they converged, so that is unknown and the labels are not confident.
    for p in points.values():
        p.update(converged="", label_confident=False)
    with open("labelled_v2.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["ba", "bi"] + LABEL_FIELDS + ["converged", "label_confident"])
        w.writeheader()
        w.writerows(points.values())
    unknown = sum(not p["label_ungated"] for p in points.values())
    print(f"{len(points)} points written to labelled_v2.csv, {unknown} of them with an unknown ungated label")


if __name__ == "__main__":
    main()
