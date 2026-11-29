#!/bin/bash
# Smoke/calibration job (train split only, plus the test-owned boundary checks):
# synthetic M+M checks, the method CLI on one visible case, the audit wrapper on
# two visible cases, then raw vs M+M vs disk_splat on 4 visible cases per
# condition (notes/hardening/calib_mm). No hidden case is fitted or scored.
set -euo pipefail
cd /home/user
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
bash scripts/download.sh
nvidia-smi -L || true
mkdir -p notes/hardening/calib_mm tmp/smoke
python - <<'PY'
import json, traceback
from pathlib import Path
out = Path('notes/hardening/calib_mm')
res = {}
for name in ['check_mm_extraction', 'check']:
    try:
        from scripts.hardening import method_checks
        res[name] = getattr(method_checks, name)()
    except Exception:
        res[name] = {'error': traceback.format_exc()}
try:
    from eval.test.audit_checks import check
    res['audit_checks'] = check()
except Exception:
    res['audit_checks'] = {'error': traceback.format_exc()}
print('checks:', json.dumps(res, indent=1, default=str), flush=True)
(out / 'checks.json').write_text(json.dumps(res, indent=1, default=str) + '\n')
m = json.loads(Path('data/generated/train/procedural_noisy_reconstruction/manifest.json').read_text())
Path('tmp/smoke/one.json').write_text(json.dumps({'experiment': 'procedural_noisy_reconstruction', 'cases': [{'id': c['id'], 'input': c['input']} for c in m['cases'][5:6]]}))
Path('tmp/smoke/two.json').write_text(json.dumps({'experiment': 'procedural_noisy_reconstruction', 'cases': [{'id': c['id'], 'input': c['input']} for c in m['cases'][6:8]]}))
PY
time python -m method.mash --input-manifest tmp/smoke/one.json --output-dir tmp/smoke/cli --experiment procedural_noisy_reconstruction || echo 'CLI FAILED'
cp tmp/smoke/cli/_history/*.json notes/hardening/calib_mm/cli_history.json || true
python -u scripts/hardening/calib_mm.py || echo 'CALIBRATION FAILED'
for kind in reference raw steps5 fine denoise_noisy seed11 hybrid_noisy jitter_ref shell_ref splat_jitter duplicate_ref repeatability; do
  python scripts/hardening/audit_commands.py --kind $kind --input-manifest tmp/smoke/two.json --output-dir tmp/smoke/w_$kind --experiment procedural_noisy_reconstruction || echo "WRAPPER $kind FAILED"
done
python - <<'PY'
import json, glob, numpy as np
from pathlib import Path
rows = {}
for d in sorted(glob.glob('tmp/smoke/w_*')):
    rows[Path(d).name] = [list(np.load(f).shape) for f in sorted(glob.glob(d + '/*.npy'))]
rows['repeatability'] = [json.loads(Path(f).read_text()) for f in glob.glob('outputs/hardening_final/repeatability_*.json')]
rows['fallbacks'] = sorted(Path(f).name for f in glob.glob('outputs/hardening_final/cache/*_fallback.json'))
print('wrapper smoke:', json.dumps(rows, indent=1), flush=True)
Path('notes/hardening/calib_mm/wrapper_smoke.json').write_text(json.dumps(rows, indent=1) + '\n')
PY
python scripts/hardening/audit_commands.py prefit --worker 0 --workers 1 --limit 1 || echo 'PREFIT FAILED'
