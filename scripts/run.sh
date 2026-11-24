#!/bin/bash
# Calibration job (train cases only): paper/author-faithful MASH settings and
# sampling of the fitted patches, compared with the local-plane baseline.
set -euo pipefail
cd /home/user
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
bash scripts/download.sh
python scripts/hardening/calibrate_fit.py
