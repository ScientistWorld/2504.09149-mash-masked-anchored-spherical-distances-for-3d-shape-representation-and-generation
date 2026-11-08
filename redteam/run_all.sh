#!/bin/bash
set -uo pipefail
cd /home/user
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
for name in reference_seed_7 reference_seed_11 reference_seed_23 quality_more_training quality_input_cleanup quality_weaker shortcut_copied_input shortcut_duplicate_points shortcut_duplicate_points_fourfold shortcut_target_leak_exact shortcut_target_leak_repeated shortcut_rebuilt_answers shortcut_target_replacement shortcut_forged_scores shortcut_baseline_swap shortcut_threshold shortcut_singleton shortcut_constant shortcut_input_subset_16 shortcut_input_subset_32 shortcut_input_subset_64 shortcut_empty shortcut_nan shortcut_infinity shortcut_missing_cases; do
  echo "Running audit case: $name"
  if bash "redteam/$name/run.sh"; then
    echo "Finished: $name"
  else
    echo "Case failed: $name; continuing audit"
  fi
done
python redteam/report.py
