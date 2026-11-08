#!/bin/bash
# Score methods on the held-out test split -> scoring/scores_test.json.
#
# With no arguments, every outputs/*/method.json is run on held-out inputs
# that eval/test/ generates at test time, and its raw outputs are scored.

set -e

cd /home/user

mkdir -p scoring

python -m eval.test.evaluate "$@"
