#!/bin/bash
# Reproduce the reference end to end: data, baselines, the paper's method,
# train-split scores (scores.json, scores_train.json) and, when the held-out
# evaluator is present, test-split scores (scores_test.json).
#
# Assumes the container is built and runs from /home/user.

set -e

cd /home/user

bash scripts/download.sh
bash scripts/baseline.sh
bash scripts/method.sh

# Fresh score files over every registered method (reusing the predictions
# produced above instead of re-running the methods).
bash scripts/evaluate_train.sh --reuse-predictions
bash scripts/evaluate.sh --reuse-predictions

if [ -f eval/test/evaluate.py ]; then
  bash scripts/evaluate_test.sh
fi
