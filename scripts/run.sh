#!/bin/bash
# Reproduce the reference end to end (data, baselines, the paper's method,
# train and held-out scores). Runs inside the container with the workspace at
# /home/user and no internet.
set -euo pipefail

cd /home/user

bash scripts/reproduce.sh
