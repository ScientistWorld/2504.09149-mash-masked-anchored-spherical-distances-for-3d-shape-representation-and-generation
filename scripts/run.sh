#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

export MASH_PLUS_N_INPUT="${MASH_PLUS_N_INPUT:-256}"
export MASH_PLUS_N_TARGET="${MASH_PLUS_N_TARGET:-4096}"
export MASH_PLUS_NOISE="${MASH_PLUS_NOISE:-0.03}"
export MASH_PLUS_ANCHORS="${MASH_PLUS_ANCHORS:-72}"
export MASH_PLUS_DIRS="${MASH_PLUS_DIRS:-224}"
export MASH_PLUS_SAMPLE_DIRS="${MASH_PLUS_SAMPLE_DIRS:-1280}"
export MASH_PLUS_SAMPLE_MIN_WEIGHT="${MASH_PLUS_SAMPLE_MIN_WEIGHT:-0.08}"
export MASH_PLUS_STEPS="${MASH_PLUS_STEPS:-520}"

bash scripts/reproduce_plus.sh
