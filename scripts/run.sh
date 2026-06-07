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

export MASH_SHAPES="${MASH_SHAPES:-sphere torus double_sphere}"
export MASH_N_INPUT="${MASH_N_INPUT:-384}"
export MASH_N_TARGET="${MASH_N_TARGET:-4096}"
export MASH_ANCHORS="${MASH_ANCHORS:-64}"
export MASH_DIRS="${MASH_DIRS:-192}"
export MASH_SAMPLE_DIRS="${MASH_SAMPLE_DIRS:-1024}"
export MASH_SAMPLE_MIN_WEIGHT="${MASH_SAMPLE_MIN_WEIGHT:-0.08}"
export MASH_STEPS="${MASH_STEPS:-420}"

bash scripts/reproduce.sh
