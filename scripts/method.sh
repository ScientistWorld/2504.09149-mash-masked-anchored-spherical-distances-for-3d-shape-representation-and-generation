#!/bin/bash
# Register the paper's method (MASH fitting at the paper's settings) as a runnable method
# and score it on the visible train split.
#
# A method is registered by writing outputs/<run>/method.json; the evaluators
# run its command on each experiment's input point clouds (see
# eval/train/evaluate.py for the interface).
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

RUN_DIR=outputs/mash
mkdir -p "$RUN_DIR"
cat > "$RUN_DIR/method.json" <<'JSON'
{
  "name": "mash",
  "description": "Paper method: differentiable MASH fitting with the paper settings (M=400 anchors, K=3, L=2, two-stage optimization until convergence, seed 7), followed by the paper's M+M surface extraction; the extracted surface is returned as dense points.",
  "command": ["python", "-m", "method.mash", "--input-manifest", "{inputs}", "--output-dir", "{outputs}", "--experiment", "{experiment}"]
}
JSON

bash scripts/evaluate_train.sh "$RUN_DIR"
