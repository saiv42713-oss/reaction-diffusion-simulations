#!/bin/bash
# Runs every validation step in order and skips the steps that already finished (listed in .run_all_done).
# LAB_DIR must be the 2D_simulations folder of the lab repository, with both patches from lab_patches/ applied:
#   LAB_DIR=/path/to/lab/2D_simulations caffeinate -i ./run_all.sh
ROOT="$(cd "$(dirname "$0")" && pwd)"
LAB_DIR="$(cd "${LAB_DIR:?Set LAB_DIR to the patched 2D_simulations folder of the lab repository}" && pwd)" || exit 1
export PYTHONPATH="$ROOT/src:$ROOT/validation:$ROOT/circuits:$ROOT/rater_study:$LAB_DIR"
STATE="$ROOT/.run_all_done"
cd "$ROOT/validation" || exit 1

step() {
  local name="$1" code
  shift
  if grep -qx "$name" "$STATE" 2>/dev/null; then
    echo "SKIP (already done) $name"
    return
  fi
  echo
  echo "===== $(date '+%a %H:%M') $name"
  "$@"
  code=$?
  echo "----- exit code $code ($name)"
  if [ $code -eq 0 ]; then
    echo "$name" >> "$STATE"
  fi
}

step s01_settle_noise2   python3 settle_compare.py --jobs 8 --noise-max 2 --out settle_compare_noise2.csv
step s02_regression      python3 regression_check.py --jobs 4
step s03_spike_h10       python3 spike_test.py points_pilot.csv spike_pilot_h10.csv --spike-value 10 --sizes 100 200 --max-steps 200000 --jobs 6 --save-fields spike_pilot_h10
step s04_summary_h10     python3 summarize_spike.py spike_pilot_h10.csv
step s05_sens_spike      python3 sensitivity.py --spike-fields spike_pilot_h10
step s06_calibrate       env ROW_SPACING=hex python3 calibrate_nulls.py --jobs 6
step s07_band            env ROW_SPACING=hex python3 uncertain_band.py
# Released later, because it needs circuits/JAPI_Circuit.py:
# step s08_mirrors         python3 test_mirrors.py --jobs 8
step s09_make_fields     python3 sensitivity.py --make-fields --jobs 8
step s10_sensitivity     python3 sensitivity.py
step s11_convergence     python3 convergence_check.py --jobs 4
# Released later (t8_runner.py):
# step s12_t8              env ROW_SPACING=hex python3 t8_runner.py --jobs 8
# Released later (circuits/JAPI_Circuit.py):
# step s13_sweep_wedge     python3 ../circuits/JAPI_Circuit.py sweep japi_wedge_points wide
# step s14_sweep_shared    python3 ../circuits/JAPI_Circuit.py sweep shared_points
# step s15_rank            python3 ../circuits/JAPI_Circuit.py rank
echo
echo "ALL DONE $(date '+%a %H:%M')"
