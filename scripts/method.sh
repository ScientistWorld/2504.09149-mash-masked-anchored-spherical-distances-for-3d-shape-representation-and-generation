#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

MANIFEST="${1:-data/generated/core/manifest.json}"
OUT_DIR="${2:-outputs/mash_core}"
ANCHORS="${MASH_ANCHORS:-48}"
DIRS="${MASH_DIRS:-192}"
STEPS="${MASH_STEPS:-220}"
LR="${MASH_LR:-0.035}"

python -m method.mash \
  --manifest "$MANIFEST" \
  --output-dir "$OUT_DIR" \
  --anchors "$ANCHORS" \
  --dirs "$DIRS" \
  --steps "$STEPS" \
  --lr "$LR"

bash scripts/evaluate.sh "$OUT_DIR" --experiment procedural_reconstruction --fscore-threshold 0.03
