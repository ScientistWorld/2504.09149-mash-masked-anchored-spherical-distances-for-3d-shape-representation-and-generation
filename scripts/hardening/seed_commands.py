"""Input-only reference refits for the noise audit (seed and hardware).

Fits the unchanged reference MASH (method/mash.py defaults) with a given seed.
Complete fits are cached by method source, seed, tag and input bytes so a
preempted job resumes; the GPU model of every fit is recorded. No evaluator
imports or target access.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from method import mash  # noqa: E402

CACHE = ROOT / 'outputs' / 'hardening_final' / 'seed_cache'
VERSION = hashlib.sha256((ROOT / 'method/mash.py').read_bytes()).hexdigest()[:16]


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--seed', type=int, required=True)
    a.add_argument('--tag', required=True)
    a.add_argument('--input-manifest', required=True)
    a.add_argument('--output-dir', required=True)
    a.add_argument('--experiment', required=True)
    args = a.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    device = os.environ.get('MASH_DEVICE', 'cuda')
    import torch
    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu'
    for case in json.loads(Path(args.input_manifest).read_text())['cases']:
        x = np.load(case['input']).astype(np.float32)
        key = f"{VERSION}_{args.tag}_s{args.seed}_{hashlib.sha256(x.tobytes()).hexdigest()}"
        path = CACHE / f'{key}.npy'
        p = None
        if path.is_file():
            try:
                p = np.load(path, allow_pickle=False)
                if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
                    p = None
            except (OSError, ValueError, EOFError):
                p = None
        if p is None:
            p, info = mash.fit_mash(x, mash.MashConfig(), device, seed=args.seed)
            tmp = path.with_name(path.name + '.partial')
            with tmp.open('wb') as f:
                np.save(f, p, allow_pickle=False)
            tmp.replace(path)
            (CACHE / f'{key}.json').write_text(json.dumps(dict(gpu=gpu, steps=info['steps'],
                                                                converged=info['converged'])) + '\n')
            print(case['id'], 'fitted on', gpu, info['steps'], flush=True)
        np.save(out / f"{case['id']}.npy", p.astype(np.float32))


if __name__ == '__main__':
    main()
