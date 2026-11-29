#!/bin/bash
# Calibration job 5 (visible train split only): M+M with spanning-tree patch
# orientation, piece- or patch-level refinement chosen by off-surface probes, vs raw samples vs disk_splat on
# 8 visible cases per condition (notes/hardening/calib_mm4). No hidden case is used.
set -euo pipefail
cd /home/user
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
bash scripts/download.sh
mkdir -p notes/hardening/calib_mm4
python - <<'PY'
import json, traceback
from pathlib import Path
try:
    from scripts.hardening.method_checks import check_mm_extraction, check
    res = dict(mm=check_mm_extraction(), algebra=check())
except Exception:
    res = {'error': traceback.format_exc()}
print('checks:', json.dumps(res, default=str), flush=True)
Path('notes/hardening/calib_mm4/checks.json').write_text(json.dumps(res, indent=1, default=str) + '\n')
PY
CALIB_OUT=notes/hardening/calib_mm4 CALIB_CASES=8 python -u scripts/hardening/calib_mm.py
