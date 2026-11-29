#!/bin/bash
# Smoke/calibration job (train split only): synthetic M+M extraction checks, the
# method CLI on one visible case, then raw vs M+M vs disk_splat on 4 visible
# cases per condition (notes/hardening/calib_mm). Never reads eval/test.
set -euo pipefail
cd /home/user
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
bash scripts/download.sh
nvidia-smi || true
python - <<'PY'
import json, traceback
from pathlib import Path
out = Path('notes/hardening/calib_mm'); out.mkdir(parents=True, exist_ok=True)
try:
    from scripts.hardening.method_checks import check_mm_extraction
    res = check_mm_extraction()
except Exception:
    res = {'error': traceback.format_exc()}
print('M+M synthetic check:', json.dumps(res, indent=1), flush=True)
(out / 'synthetic_check.json').write_text(json.dumps(res, indent=1) + '\n')
m = json.loads(Path('data/generated/train/procedural_noisy_reconstruction/manifest.json').read_text())
Path('tmp/smoke').mkdir(parents=True, exist_ok=True)
Path('tmp/smoke/inputs.json').write_text(json.dumps({'experiment': 'procedural_noisy_reconstruction', 'cases': [{'id': m['cases'][5]['id'], 'input': m['cases'][5]['input']}]}))
PY
time python -m method.mash --input-manifest tmp/smoke/inputs.json --output-dir tmp/smoke/out --experiment procedural_noisy_reconstruction
cp tmp/smoke/out/_history/*.json notes/hardening/calib_mm/cli_history.json
python -u scripts/hardening/calib_mm.py
