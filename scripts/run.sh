#!/bin/bash
# Final hardening job: checks, parallel prefit (one worker per GPU), train and
# hidden-test evaluation of the reference (MASH + M+M), baselines, variants,
# the seed-11 noise audit and the shortcuts; publishes scoring/*.json and
# restores this file to the plain end-to-end reproduction.
set -euo pipefail
cd /home/user
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
AUDIT_GPUS=2 python -u scripts/hardening/final_audit.py
