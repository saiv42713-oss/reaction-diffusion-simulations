"""
Checks that a code change did not change any result. It runs the current code and compares it with saved references.

  python3 regression_check.py                 compare everything (about 4 minutes with 4 jobs)
  python3 regression_check.py --fields-only   only the short cell by cell field checks (10 seconds to 1 minute)
  python3 regression_check.py --quick         the field checks and the two short extra points (about 1 minute)
  python3 regression_check.py --jobs 4        how many points run at the same time (default 4)

Files in regression_reference/ (read only, made once from the original code, never overwritten):
  reference_results.json   8 points at full length
  fields_*.npy             final fields of 3 points at 5,000 and 1,000 steps
  reference_extra.json     one OFF point and one ON point at a short step cap

The references were made with the old constants, so every check runs with CONSTANTS_SET=old (see constants.py).

Level A means bit identical: same fields, labels, final steps, summary numbers and printed text.
Level B means the same labels and flags, and 1,000 step fields that agree within LEVEL_B_TOL.
Level B is weak. Snapshots are saved every 1,000 steps starting at step 0, so a run with a cap of 1,000 only keeps the
field after its first step, and a run with a cap of 5,000 keeps the field at step 4,000. Trust level A, not level B.
"""
import os
# One math thread per process, so that several processes do not fight over the cores. Must be set before numpy loads.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import contextlib
import io
import json
import platform
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
REF_DIR = os.path.join(HERE, "regression_reference")
REF_JSON = os.path.join(REF_DIR, "reference_results.json")
EXTRA_JSON = os.path.join(REF_DIR, "reference_extra.json")
ORIGINAL_CODE = os.path.join(HERE, "backup_before_speedup")   # the classifier as it was before any speed-up

# Points chosen by us to cover Turing, irregular, ON and the edge of the wedge.
REF_POINTS = [(6.5, 4.0), (6.5, 5.0), (6.5, 6.0), (4.5, 3.5), (7.0, 8.5), (2.5, 1.0), (10.0, 2.0), (9.5, 6.5)]
FIELD_POINTS = [(6.5, 4.0), (4.5, 3.5), (10.0, 2.0)]   # chosen by us: one Turing, one irregular, one ON
FIELD_STEPS = (5000, 1000)    # chosen by us: short enough to be quick
LEVEL_B_TOL = 1e-9            # chosen by us: far smaller than any number the classifier looks at
EXTRA_POINTS = [(3.0, 12.0), (5.0, 1.0)]   # chosen by us: one OFF and one ON, because the first set has no OFF point
EXTRA_STEPS = 10000           # chosen by us: both extra points stop by themselves at step 6,000
RUNS = ("random", "spike")


def _key(ba, bi):
    """In: ba and bi.
    Out: the text used as the name of this point in the json files."""
    return f"{ba:g},{bi:g}"


def _field_path(ba, bi, steps, run, which):
    """In: the point, the step cap, the run (random or spike) and the field (A or I).
    Out: the path of the saved reference field."""
    return os.path.join(REF_DIR, f"fields_ba{ba:g}_bi{bi:g}_steps{steps}_{run}_{which}.npy")


# ---------- one point, in its own python process ----------
def _worker(ba, bi, steps, code_dir, fields_out):
    """In: the point, the step cap, the folder to load the classifier from, and a file name for the fields (or "").
    Out: nothing is returned. The result is printed as one json line, which _run_job reads."""
    sys.path.insert(0, code_dir)          # first place python looks, so the original code can be loaded instead
    import numpy as np
    import classify_regime as cr
    cr.SIM_PARAMS["steps"] = steps
    runs = []
    # We need the fields, but classify_regime only returns a label. So we wrap the function that runs the simulations
    # and keep a copy of what it returns. The original code has no _run_both and calls run_coupled_hex twice.
    target = "_run_both" if hasattr(cr, "_run_both") else "run_coupled_hex"
    original_function = getattr(cr, target)

    def recording(*args, **kwargs):
        """In: whatever the wrapped function takes.
        Out: exactly what it returns, after saving a copy in runs."""
        out = original_function(*args, **kwargs)
        runs.extend(out if target == "_run_both" else [out])
        return out

    setattr(cr, target, recording)
    printed = io.StringIO()
    start = time.perf_counter()
    with contextlib.redirect_stdout(printed):
        label = cr.classify_regime(ba, bi, save_fields=False)
    if isinstance(label, dict):           # the current code returns a dictionary, the original code the gated label
        info = {k: label[k] for k in ("decided_by", "converged_random", "converged_spike")}
        label = label["label_gated"]
        info["label"] = label
    else:
        info = dict(cr.LAST_RUN_INFO)
    seconds = time.perf_counter() - start
    assert len(runs) == 2, f"expected 2 simulations, recorded {len(runs)}"

    ka = cr.BASE_PARAMS["act_half_sat"]
    res = dict(label=label, info=info, stdout=printed.getvalue(), seconds=round(seconds, 2),
               steps_cap=steps)
    fields = {}
    for name, (A_hist, I_hist, final_step, _, _) in zip(RUNS, runs):
        A = A_hist[-1]
        res[f"final_step_{name}"] = int(final_step)
        res[f"summary_{name}"] = dict(mean=float(np.mean(A)), std=float(np.std(A)), max=float(np.max(A)),
                                     n_on=int(np.sum(A > ka)))
        fields[f"{name}_A"], fields[f"{name}_I"] = A, I_hist[-1]
    if fields_out:
        np.savez(fields_out, **fields)
    print(json.dumps(res))


def _run_job(ba, bi, steps, want_fields, code_dir=HERE):
    """In: the point, the step cap, whether the fields are needed, and which classifier folder to use.
    Out: ((ba, bi, steps), result dictionary)."""
    fd, path = tempfile.mkstemp(suffix=".npz")
    os.close(fd)
    cmd = [sys.executable, os.path.abspath(__file__), "--worker", str(ba), str(bi), str(steps), code_dir,
           path if want_fields else ""]
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE,
                       env={**os.environ, "CONSTANTS_SET": "old"})
    if p.returncode != 0:
        raise RuntimeError(f"worker ba={ba} bi={bi} steps={steps} failed:\n{p.stderr[-3000:]}")
    res = json.loads(p.stdout.strip().splitlines()[-1])
    if want_fields:
        import numpy as np
        with np.load(path) as d:
            res["fields"] = {k: d[k].copy() for k in d.files}
    os.remove(path)
    return (ba, bi, steps), res


def _run_all(jobs, n_jobs):
    """In: a list of _run_job arguments and how many may run at once.
    Out: a dictionary from (ba, bi, steps) to the result."""
    with ThreadPoolExecutor(max_workers=n_jobs) as ex:
        return dict(ex.map(lambda j: _run_job(*j), jobs))


# ---------- make the references (each one only once) ----------
def _meta(full_steps, seconds, n_jobs):
    """In: the step cap, the time taken and the number of jobs.
    Out: a dictionary saying when and with which versions a reference was made."""
    import numpy as np
    return dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), python=sys.version.split()[0], numpy=np.__version__,
                machine=platform.platform(), full_steps=full_steps, wall_seconds_all_jobs=round(seconds, 1), jobs=n_jobs)


def _refuse_if_exists(path):
    """In: the path of a reference file.
    Out: nothing. Stops the program if the file is already there."""
    if os.path.exists(path):
        sys.exit(f"{path} already exists. It is never overwritten. Delete it by hand only if you really mean to.")


def make_reference(n_jobs):
    """In: how many points run at once.
    Out: nothing. Writes reference_results.json and the fields_*.npy files from the original code."""
    import numpy as np
    import classify_regime as cr
    _refuse_if_exists(REF_JSON)
    os.makedirs(REF_DIR, exist_ok=True)
    full = cr.SIM_PARAMS["steps"]
    jobs = [(ba, bi, full, False, ORIGINAL_CODE) for ba, bi in REF_POINTS]
    jobs += [(ba, bi, s, True, ORIGINAL_CODE) for s in FIELD_STEPS for ba, bi in FIELD_POINTS]
    start = time.perf_counter()
    out = _run_all(jobs, n_jobs)
    ref = dict(meta=_meta(full, time.perf_counter() - start, n_jobs), points={}, field_points={})
    for ba, bi, steps, want_fields, _ in jobs:
        r = out[(ba, bi, steps)]
        if want_fields:
            for name, field in r.pop("fields").items():
                run, which = name.split("_")
                np.save(_field_path(ba, bi, steps, run, which), field)
            ref["field_points"][f"{_key(ba, bi)}@{steps}"] = r
        else:
            ref["points"][_key(ba, bi)] = r
    with open(REF_JSON, "w") as f:
        json.dump(ref, f, indent=1)
    print(f"reference written to {REF_DIR}")


def make_extra_reference(n_jobs):
    """In: how many points run at once.
    Out: nothing. Writes reference_extra.json from the original code and makes it read only."""
    _refuse_if_exists(EXTRA_JSON)
    jobs = [(ba, bi, EXTRA_STEPS, False, ORIGINAL_CODE) for ba, bi in EXTRA_POINTS]
    start = time.perf_counter()
    out = _run_all(jobs, n_jobs)
    ref = dict(meta=_meta(EXTRA_STEPS, time.perf_counter() - start, n_jobs),
               points={_key(ba, bi): out[(ba, bi, EXTRA_STEPS)] for ba, bi in EXTRA_POINTS})
    with open(EXTRA_JSON, "w") as f:
        json.dump(ref, f, indent=1)
    os.chmod(EXTRA_JSON, 0o444)
    for k, r in ref["points"].items():
        print(f"  {k:>6}  {r['label']:<5} {r['info']}  steps {r['final_step_random']}/{r['final_step_spike']}")
    print(f"extra reference written to {EXTRA_JSON}")


# ---------- compare the current code with the references ----------
def _compare_fields(out):
    """In: the results of all jobs.
    Out: (True if every 5,000 step field is bit identical, True if every 1,000 step field is within LEVEL_B_TOL)."""
    import numpy as np
    identical_5000, close_1000 = True, True
    print("\nfields, cell by cell")
    for steps in FIELD_STEPS:
        for ba, bi in FIELD_POINTS:
            worst, equal = 0.0, True
            for name, now in out[(ba, bi, steps)]["fields"].items():
                run, which = name.split("_")
                ref = np.load(_field_path(ba, bi, steps, run, which))
                equal &= bool(np.array_equal(ref, now))
                worst = max(worst, float(np.max(np.abs(ref - now))))
            if steps == 5000:
                identical_5000 &= equal
            else:
                close_1000 &= worst <= LEVEL_B_TOL
            if equal:
                verdict = "PASS (A, bit-identical)"
            elif steps == 5000:
                verdict = "not bit-identical"
            else:
                verdict = "PASS (B, within 1e-9)" if worst <= LEVEL_B_TOL else "FAIL"
            print(f"  ba={ba:<4g} bi={bi:<4g} {steps:>5} steps  max |diff| = {worst:.3e}   {verdict}")
    return identical_5000, close_1000


def _compare_points(out, points, steps, ref_points):
    """In: the results, the points to look at, their step cap, and the saved reference for them.
    Out: (True if everything is identical, True if at least the labels and flags are identical)."""
    exact_keys = ("final_step_random", "final_step_spike", "summary_random", "summary_spike", "stdout")
    all_exact, all_labels = True, True
    for ba, bi in points:
        now, ref = out[(ba, bi, steps)], ref_points[_key(ba, bi)]
        same_label = now["label"] == ref["label"] and now["info"] == ref["info"]
        exact = same_label and all(now[k] == ref[k] for k in exact_keys)
        all_labels &= same_label
        all_exact &= exact
        worst = max(abs(now[f"summary_{n}"][q] - ref[f"summary_{n}"][q]) for n in RUNS for q in ("mean", "std", "max", "n_on"))
        if exact:
            tag = "PASS (A, identical)"
        else:
            tag = "PASS (B, same labels)" if same_label else "FAIL"
        print(f"  ba={ba:<4g} bi={bi:<4g} {now['label']:<12} ref {ref['label']:<12} {now['info']['decided_by'][:40]:<40} "
              f"max summary diff {worst:.2e}  {now['seconds']:6.1f} s  {tag}")
        if not same_label:
            print(f"      LABEL OR FLAGS DIFFER: now {now['info']}\n                             ref {ref['info']}")
        elif now["stdout"] != ref["stdout"]:
            print("      printed text differs from the reference")
    return all_exact, all_labels


def compare(n_jobs, fields_only, quick=False):
    """In: how many points run at once, and whether to do only the short field checks, or those and the extra points.
    Out: 0 if the check passed, 1 if it failed."""
    if not os.path.exists(REF_JSON):
        sys.exit("No reference yet. Run  python3 regression_check.py --make-reference  first.")
    with open(REF_JSON) as f:
        ref = json.load(f)
    extra = None
    if os.path.exists(EXTRA_JSON):
        with open(EXTRA_JSON) as f:
            extra = json.load(f)
    full = ref["meta"]["full_steps"]
    jobs = [(ba, bi, s, True) for s in FIELD_STEPS for ba, bi in FIELD_POINTS]
    if not fields_only:
        if not quick:
            jobs += [(ba, bi, full, False) for ba, bi in REF_POINTS]
        if extra:
            jobs += [(ba, bi, EXTRA_STEPS, False) for ba, bi in EXTRA_POINTS]
    start = time.perf_counter()
    out = _run_all(jobs, n_jobs)
    wall = time.perf_counter() - start

    level_a, level_b = _compare_fields(out)
    if not fields_only:
        if not quick:
            print(f"\nfull length ({full} step cap), {len(REF_POINTS)} points")
            exact, labels = _compare_points(out, REF_POINTS, full, ref["points"])
            level_a, level_b = level_a and exact, level_b and labels
        if extra:
            print(f"\nextra points ({EXTRA_STEPS} step cap)")
            exact, labels = _compare_points(out, EXTRA_POINTS, EXTRA_STEPS, extra["points"])
            level_a, level_b = level_a and exact, level_b and labels
        else:
            print("\nno extra reference yet, so the OFF and ON points were not checked")

    print(f"\nwall time for all jobs: {wall:.1f} s with {n_jobs} jobs at once")
    name = "OVERALL:"
    if fields_only:
        name = "OVERALL (fields only):"
    elif quick:
        name = "OVERALL (quick, no full length points):"
    if level_a:
        outcome = "PASS level A (bit-identical)"
    else:
        outcome = "PASS level B" if level_b else "FAIL"
    print(name, outcome)
    return 0 if (level_a or level_b) else 1


def main():
    """In: the command line.
    Out: nothing. Runs a worker, makes a reference, or compares."""
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        ba, bi, steps, code_dir, fields_out = sys.argv[2:7]
        _worker(float(ba), float(bi), int(steps), code_dir, fields_out)
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-reference", action="store_true")
    ap.add_argument("--make-extra-reference", action="store_true")
    ap.add_argument("--fields-only", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    if a.make_reference:
        make_reference(a.jobs)
    elif a.make_extra_reference:
        make_extra_reference(a.jobs)
    else:
        sys.exit(compare(a.jobs, a.fields_only, a.quick))


if __name__ == "__main__":
    main()
