#!/bin/bash
# Final hardening job (one GPU): checks; prefit of the reference (MASH + M+M) on
# the visible train and hidden test inputs, the denoised variant and the seed-11
# refits, several workers sharing the GPU while the CPU scores the baselines;
# then train and hidden-test evaluation of the reference, variants and
# shortcuts in parallel evaluator processes. Publishes scoring/*.json and
# restores this file to the plain end-to-end reproduction.
set -euo pipefail
cd /home/user
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u scripts/hardening/final_audit.py
