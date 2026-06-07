#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 0 GB
# Estimated disk usage after extraction: <1 MB before generated experiment outputs
#
# This paper's scaled benchmark is procedural, so the script materializes the
# deterministic benchmark arrays locally and performs no network fetches.

set -e

cd /home/user

mkdir -p data/downloads data/generated

if [ ! -f data/generated/core/manifest.json ]; then
  python -m data.procedural_shapes \
    --out-dir data/generated/core \
    --shapes sphere torus double_sphere \
    --n-input 384 \
    --n-target 4096 \
    --noise 0.015 \
    --seed 123
fi

if [ ! -f data/generated/sparse_noisy/manifest.json ]; then
  python -m data.procedural_shapes \
    --out-dir data/generated/sparse_noisy \
    --shapes sphere torus double_sphere \
    --n-input 256 \
    --n-target 4096 \
    --noise 0.03 \
    --seed 987
fi

echo "No external downloads are required; procedural benchmark data is ready."
