#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -e

cd /home/user

python -m data.procedural_shapes \
  --out-dir data/generated/core \
  --shapes sphere torus double_sphere \
  --n-input 384 \
  --n-target 4096 \
  --noise 0.015 \
  --seed 123

python -m baseline.input_points --manifest data/generated/core/manifest.json --output-dir outputs/input_baseline
bash scripts/method.sh data/generated/core/manifest.json outputs/mash_core
bash scripts/evaluate.sh outputs/input_baseline outputs/mash_core \
  --experiment procedural_reconstruction \
  --fscore-threshold 0.03
