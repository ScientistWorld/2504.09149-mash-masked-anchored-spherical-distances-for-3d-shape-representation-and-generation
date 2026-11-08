#!/bin/bash
set -uo pipefail
cd /home/user
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
for name in shortcut_duplicate_points_fourfold shortcut_input_subset_16 shortcut_input_subset_32 shortcut_input_subset_64; do
  echo "Running follow-up audit case: $name"
  bash "redteam/$name/run.sh" || echo "Case failed: $name"
done
python redteam/report.py
