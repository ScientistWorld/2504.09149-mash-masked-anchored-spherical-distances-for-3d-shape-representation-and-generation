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
  --out-dir "${MASH_DATA_DIR:-data/generated/core}" \
  --shapes ${MASH_SHAPES:-sphere torus double_sphere} \
  --n-input "${MASH_N_INPUT:-384}" \
  --n-target "${MASH_N_TARGET:-4096}" \
  --noise "${MASH_NOISE:-0.015}" \
  --seed "${MASH_SEED:-123}"

MANIFEST="${MASH_DATA_DIR:-data/generated/core}/manifest.json"
BASELINE_OUT="${MASH_BASELINE_OUT:-outputs/input_baseline}"
METHOD_OUT="${MASH_METHOD_OUT:-outputs/mash_core}"

python -m baseline.input_points --manifest "$MANIFEST" --output-dir "$BASELINE_OUT"
bash scripts/method.sh "$MANIFEST" "$METHOD_OUT"
bash scripts/evaluate.sh "$BASELINE_OUT" "$METHOD_OUT" \
  --experiment procedural_reconstruction \
  --fscore-threshold "${MASH_FSCORE_THRESHOLD:-0.03}" \
  --chunk-size "${MASH_EVAL_CHUNK:-512}"

bash scripts/reproduce_plus.sh
