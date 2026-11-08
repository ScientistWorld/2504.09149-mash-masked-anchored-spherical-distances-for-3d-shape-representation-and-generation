#!/bin/bash
# Score methods on the visible train split -> scoring/scores_train.json.
#
# With no run arguments, every outputs/*/method.json is run on the train
# inputs and scored. Pass run directories to score (and merge) only those.

set -e

cd /home/user

mkdir -p scoring

python -m eval.train.evaluate "$@"
