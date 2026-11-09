#!/bin/bash
# Hardening job 2: reference end to end from the final code (determinism check
# against job 1), the one audit entry that hit the old /tmp scratch limit, and a
# CPU timing of the reference for the hidden-test cost estimate.
set -euo pipefail

cd /home/user

bash scripts/reproduce.sh
python scripts/hardening/run_all.py shortcut_duplicate_jitter_x8
python scripts/hardening/cpu_timing.py
