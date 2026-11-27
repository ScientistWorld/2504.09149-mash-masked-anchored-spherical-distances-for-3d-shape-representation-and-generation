#!/bin/bash
# Noise audit: refit the unchanged reference with seed 11 and with seed 7 on
# this job's GPU, score both on the hidden test, rank against the stored
# reference. Restored to the plain reproduction (scripts/reproduce.sh) after.
set -euo pipefail
cd /home/user
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u scripts/hardening/seed_audit.py
