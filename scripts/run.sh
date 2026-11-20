#!/bin/bash
# One bundled final hardening verification. On completion the driver restores
# this entry point to scripts/reproduce.sh for normal reference reproduction.
# Retry after repairing namespace discovery; scientific settings are unchanged.
set -euo pipefail
cd /home/user
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/hardening/final_audit.py
python validate.py
