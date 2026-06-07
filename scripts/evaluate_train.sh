#!/bin/bash
# Evaluate the visible train slice of method output artifacts.
#
# Contract mirrors scripts/evaluate.sh: pass run names under outputs/ or direct
# output directories plus the same optional evaluator flags. With no run
# arguments, all method output directories under outputs/ are enumerated.

set -e

cd /home/user

mkdir -p scoring

python -m eval.train.evaluate "$@"
