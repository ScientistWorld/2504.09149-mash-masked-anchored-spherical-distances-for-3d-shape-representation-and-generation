#!/bin/bash
# Evaluate the held-out test slice of method output artifacts.
#
# Contract mirrors scripts/evaluate.sh. With no run arguments, this scores every
# method entry present in scoring/scores_train.json; if that file does not yet
# exist, it falls back to enumerating method output directories under outputs/.

set -e

cd /home/user

mkdir -p scoring

python -m eval.test.evaluate "$@"
