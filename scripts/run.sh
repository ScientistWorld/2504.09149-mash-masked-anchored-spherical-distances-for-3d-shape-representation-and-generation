#!/bin/bash
# Hardening job: fail-fast smoke checks, the reference reproduction, then the
# resumable audit of variants and shortcuts through the unchanged evaluators.
set -euo pipefail

cd /home/user

python scripts/hardening/smoke.py
bash scripts/reproduce.sh
python scripts/hardening/run_all.py
