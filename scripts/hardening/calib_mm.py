"""Train-only check of the restored M+M surface extraction (smoke job, visible split only).

Fits MASH (reference settings, seed 7) to the first cases of every visible train
condition, then scores, with the train metrics, the raw patch samples, the M+M
surface for a few extraction settings, disk_splat and the copied input. Writes
notes/hardening/calib_mm/results.json. Never touches eval/test/.
"""
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from method import mash  # noqa: E402
from baseline.disk_splat import splat  # noqa: E402
from eval.train import metrics as M  # noqa: E402

OUT = ROOT / 'notes/hardening/calib_mm'
CASES = int(os.environ.get('CALIB_CASES', '4'))
EXPORTS = {
    'raw': dict(export='fibonacci'),
    'mm_w1_v008': dict(export='mm', mm_width=1.0, mm_voxel=0.008),
    'mm_w2_v008': dict(export='mm', mm_width=2.0, mm_voxel=0.008),
    'mm_w1_v005': dict(export='mm', mm_width=1.0, mm_voxel=0.005),
    'mm_w3_v008': dict(export='mm', mm_width=3.0, mm_voxel=0.008),
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device', device, torch.cuda.get_device_name() if device == 'cuda' else '', flush=True)
    results = {}
    path = OUT / 'results.json'
    if path.is_file():
        results = json.loads(path.read_text())
    for exp in ['procedural_noisy_reconstruction', 'procedural_reconstruction',
                'procedural_sparse_reconstruction', 'procedural_nonuniform_reconstruction']:
        manifest = json.loads((ROOT / 'data/generated/train' / exp / 'manifest.json').read_text())
        for case in manifest['cases'][:CASES]:
            key = f"{exp}/{case['id']}"
            if key in results:
                continue
            x = np.load(case['input']).astype(np.float32)
            target = M.prepare_target(np.load(case['target']))
            row = {}
            t0 = time.time()
            _, info = mash.fit_mash(x, replace(mash.MashConfig(), export='fibonacci'), device, seed=7, keep_model=True)
            model = info.pop('model')
            row['fit_seconds'] = round(time.time() - t0, 1)
            row['steps'] = info['steps']
            for name, upd in EXPORTS.items():
                cfg = replace(mash.MashConfig(), **upd)
                t0 = time.time()
                einfo = {}
                try:
                    p = mash.export_surface(model, cfg, 7, info=einfo)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    row[name] = dict(M.case_metrics(p, target), points=int(len(p)),
                                     seconds=round(time.time() - t0, 2), **einfo)
                except Exception as exc:  # noqa: BLE001 - report and continue
                    row[name] = dict(error=repr(exc))
            row['disk_splat'] = M.case_metrics(splat(x), target)
            row['input_points'] = M.case_metrics(x, target)
            results[key] = row
            path.write_text(json.dumps(results, indent=1) + '\n')
            print(key, 'fit', row['fit_seconds'], 's', {n: (round(r['fscore'], 4) if 'fscore' in r else r.get('error'))
                                                     for n, r in row.items() if isinstance(r, dict)}, flush=True)
    summary = {}
    for exp in sorted({k.split('/')[0] for k in results}):
        rows = [r for k, r in results.items() if k.startswith(exp + '/')]
        summary[exp] = {}
        for name in list(EXPORTS) + ['disk_splat', 'input_points']:
            ok = [r[name] for r in rows if 'fscore' in r.get(name, {})]
            if ok:
                summary[exp][name] = {m: round(float(np.mean([r[m] for r in ok])), 5)
                                      for m in M.METRIC_NAMES + (('seconds',) if 'seconds' in ok[0] else ())}
                summary[exp][name]['n'] = len(ok)
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    for exp, d in summary.items():
        print('==', exp)
        for name, v in d.items():
            print(f"  {name:14s} F={v['fscore']:.4f} P={v['precision']:.4f} R={v['recall']:.4f} "
                  f"CD1={v['chamfer_l1']:.5f} thick={v['surface_thickness']:.5f} ang={v['normal_angle']:.2f} "
                  f"H={v['hausdorff']:.4f} n={v['n']} {('t=%.1fs' % v['seconds']) if 'seconds' in v else ''}")


if __name__ == '__main__':
    main()
