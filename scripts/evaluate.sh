#!/bin/bash
# Standard evaluation entry point: score methods on the visible train split
# and write scoring/scores.json.
#
# Every method is a directory outputs/<run>/ with a method.json whose
# "command" reconstructs the point clouds listed in {inputs} into
# {outputs}/<id>.npy (see eval/train/evaluate.py). With no run arguments,
# every outputs/*/method.json is scored. Uses only code in eval/ and data/.
#
# Usage:
#   bash scripts/evaluate.sh                      # all registered methods
#   bash scripts/evaluate.sh outputs/my_run       # selected runs
#   bash scripts/evaluate.sh --reuse-predictions  # reuse existing train predictions

set -e

cd /home/user

mkdir -p scoring

python -m eval.train.evaluate --output scoring/scores.json "$@"
