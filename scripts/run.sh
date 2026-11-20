#!/bin/bash
# One bundled final hardening verification. On completion the driver restores
# this entry point to scripts/reproduce.sh for normal reference reproduction.
# Retry after restoring SH nonnegativity and set-valued output serialization.
set -euo pipefail
cd /home/user
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/hardening/final_audit.py
python validate.py
