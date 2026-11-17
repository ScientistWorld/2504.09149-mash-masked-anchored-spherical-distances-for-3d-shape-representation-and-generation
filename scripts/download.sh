#!/bin/bash
# Materialize all data needed by this environment.
#
# Estimated total download size: 0 GB (no external downloads)
# Estimated disk usage after generation: ~170 MB (data/generated/train)
#
# The benchmark is procedural: the visible train split is generated
# deterministically by data/procedural_shapes.py (fixed visible seed) into
# data/generated/train/<experiment>/. The held-out test cases are not written
# here; eval/test/ generates them in memory at test time. No pretrained models
# or external datasets are used. Idempotent: existing manifests are kept.

set -e

cd /home/user

mkdir -p data/downloads data/generated

python -m data.procedural_shapes --out-root data/generated/train
