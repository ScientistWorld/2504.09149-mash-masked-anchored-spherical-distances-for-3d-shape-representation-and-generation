#!/bin/bash
# Reproduce the reference end to end (data, baselines, the paper's method, train and test scores).
set -euo pipefail
cd /home/user
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
bash scripts/reproduce.sh
