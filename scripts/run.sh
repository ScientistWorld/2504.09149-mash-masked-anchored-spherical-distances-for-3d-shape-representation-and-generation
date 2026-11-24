#!/bin/bash
# Final bundled audit: fresh reference/baselines on train and hidden test from
# the final code, paired better/weaker variants, and the affected shortcuts.
# final_audit.py rewrites this file to the plain reproduction when it succeeds.
set -euo pipefail
cd /home/user
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u scripts/hardening/final_audit.py
python validate.py
