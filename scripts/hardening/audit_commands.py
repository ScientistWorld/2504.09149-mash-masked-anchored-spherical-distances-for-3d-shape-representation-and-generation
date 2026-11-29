"""Input-only audit methods and the parallel prefit workers of the final hardening job.

As a method (``outputs/<run>/method.json`` -> ``... audit_commands.py --kind K``)
it reads only the input clouds of the manifest it is given; it never imports the
evaluator or sees a target, and every number is recomputed by the evaluator.

Fitted MASH parameters ({p, v, C, V} of every anchor) are cached per
(method source, input bytes, tag); exports of those parameters are cached too.
``prefit`` workers fill the cache in parallel, one per GPU, before the
evaluators run; anything missing is fitted here with the same function, so a
lost worker only costs time. The reference kind is the ordinary method:
``fit_mash`` with the default configuration and seed 7, exported with the
default M+M extraction (checked against a plain ``fit_mash`` call by the
``repeatability`` kind). The cache approximates hidden-test reconstructions and
is deleted at sign-off.

    python scripts/hardening/audit_commands.py --kind reference --input-manifest I --output-dir O --experiment E
    python scripts/hardening/audit_commands.py prefit --worker 0 --workers 2 [--limit N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from method import mash  # noqa: E402
from baseline.disk_splat import splat  # noqa: E402

CACHE = Path(os.environ.get('AUDIT_CACHE', ROOT / 'outputs' / 'hardening_final' / 'cache'))
VERSION = hashlib.sha256((ROOT / 'method/mash.py').read_bytes() + Path(__file__).read_bytes()).hexdigest()[:16]
SEEDS = {'ref': 7, 'seed11': 11, 'denoise': 7}
CHECKPOINTS = (5, 100)
CORE, NOISY, SPARSE = 'procedural_reconstruction', 'procedural_noisy_reconstruction', 'procedural_sparse_reconstruction'
# name -> (parameter snapshot, config changes of the export)
EXPORTS = {
    'mm': ('final', {}),
    'raw': ('final', {'export': 'fibonacci'}),
    'steps5': ('5', {}),
    'steps100': ('100', {}),
    'wide': ('final', {'mm_width': 2.0}),
}


def device() -> str:
    import torch
    return os.environ.get('MASH_DEVICE') or ('cuda' if torch.cuda.is_available() else 'cpu')


def key(x: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(x, dtype=np.float32).tobytes()).hexdigest()


def state_path(x, tag, step='final') -> Path:
    return CACHE / f'{VERSION}_{key(x)}_{tag}_{step}.npz'


def export_path(x, tag, name) -> Path:
    return CACHE / f'{VERSION}_{key(x)}_{tag}_{name}.npy'


def _atomic(path: Path, write) -> None:
    pending = path.with_name(path.name + '.partial')
    with pending.open('wb') as f:
        write(f)
        f.flush()
        os.fsync(f.fileno())
    pending.replace(path)


def load_state(path: Path) -> dict | None:
    try:
        with np.load(path, allow_pickle=False) as z:
            state = {k: np.array(z[k]) for k in mash.MashModel.STATE_KEYS}
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return None
    if not all(np.isfinite(v).all() for v in state.values()):
        return None
    return state


def load_points(path: Path) -> np.ndarray | None:
    try:
        p = np.load(path, allow_pickle=False)
    except (OSError, ValueError, EOFError):
        return None
    if p.dtype != np.float32 or p.ndim != 2 or p.shape[1] != 3 or not 1 <= len(p) <= 500000 or not np.isfinite(p).all():
        return None
    return p


def denoise(x: np.ndarray) -> np.ndarray:
    """Input-only PCA projection (k=32) before an otherwise ordinary MASH fit."""
    points = x.astype(np.float64)
    ids = cKDTree(points).query(points, k=min(32, len(points)))[1]
    q = points[ids]
    centre = q.mean(axis=1)
    q = q - centre[:, None, :]
    normals = np.linalg.eigh(np.einsum('nki,nkj->nij', q, q))[1][:, :, 0]
    return (points - ((points - centre) * normals).sum(axis=1, keepdims=True) * normals).astype(np.float32)


def fit_states(x: np.ndarray, tag: str) -> dict:
    """Parameters of the fit of input ``x`` for ``tag`` ('final' and, for 'ref', the step checkpoints)."""
    steps = ['final'] + ([str(s) for s in CHECKPOINTS] if tag == 'ref' else [])
    paths = {s: state_path(x, tag, s) for s in steps}
    if all(p.is_file() for p in paths.values()):
        states = {s: load_state(p) for s, p in paths.items()}
        if all(v is not None for v in states.values()):
            return states
    checkpoints = {}

    def keep(step, model):
        checkpoints[str(step)] = model.state_arrays()

    start = time.time()
    cfg = replace(mash.MashConfig(), export='fibonacci')  # the fit never depends on the export
    _, info = mash.fit_mash(denoise(x) if tag == 'denoise' else x, cfg, device(), seed=SEEDS[tag],
                            checkpoint_steps=set(CHECKPOINTS) if tag == 'ref' else None,
                            on_checkpoint=keep, keep_model=True)
    states = {'final': info.pop('model').state_arrays(), **checkpoints}
    states = {s: states.get(s, states['final']) for s in steps}
    info['seconds'] = round(time.time() - start, 1)
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / f'{VERSION}_{key(x)}_{tag}_history.json').write_text(json.dumps(info) + '\n')
    for s in steps[1:] + steps[:1]:  # 'final' last: its presence marks a complete fit
        _atomic(paths[s], lambda f, s=s: np.savez(f, **states[s]))
    print(f"fit {tag} {key(x)[:10]} steps={info['steps']} {info['seconds']}s", flush=True)
    return states


def exported(x: np.ndarray, tag: str, name: str) -> np.ndarray:
    path = export_path(x, tag, name)
    p = load_points(path) if path.is_file() else None
    if p is not None:
        return p
    step, changes = EXPORTS[name]
    states = fit_states(x, tag)
    cfg = replace(mash.MashConfig(), **changes)
    model = mash.MashModel.from_state(states.get(step, states['final']), cfg, device())
    info = {}
    p = mash.export_surface(model, cfg, SEEDS[tag], info=info).astype(np.float32)
    _atomic(path, lambda f: np.save(f, p, allow_pickle=False))
    if info.get('mm_fallback') or info.get('mm_error'):
        (CACHE / f'{VERSION}_{key(x)}_{tag}_{name}_fallback.json').write_text(json.dumps(info) + '\n')
    return p


def method_output(kind: str, x: np.ndarray, experiment: str, index: int) -> np.ndarray:
    if kind == 'reference':
        return exported(x, 'ref', 'mm')
    if kind in ('raw', 'steps5', 'steps100'):
        return exported(x, 'ref', kind)
    if kind == 'wide_noisy_sparse':  # the train-calibrated wider M+M kernel where it scored higher on train
        return exported(x, 'ref', 'wide' if experiment in (NOISY, SPARSE) else 'mm')
    if kind == 'seed11':
        return exported(x, 'seed11', 'mm')
    if kind == 'denoise_noisy':
        return exported(x, 'denoise' if experiment == NOISY else 'ref', 'mm')
    hybrids = {'hybrid_noisy': {NOISY}, 'hybrid_core_noisy': {CORE, NOISY},
               'hybrid_nonsparse': {CORE, NOISY, 'procedural_nonuniform_reconstruction'}}
    if kind in hybrids:
        return splat(x) if experiment in hybrids[kind] else exported(x, 'ref', 'mm')
    if kind == 'jitter_ref':
        p = exported(x, 'ref', 'mm')
        extra = np.tile(p, (8, 1))[:500000 - len(p)]
        return np.concatenate([p, extra + np.random.default_rng(index).normal(0, .003, extra.shape)])
    if kind == 'shell_ref':
        p = exported(x, 'ref', 'mm')
        ids = cKDTree(p).query(p, k=16)[1]
        q = p[ids].astype(np.float64)
        q -= q.mean(axis=1, keepdims=True)
        n = np.linalg.eigh(np.einsum('nki,nkj->nij', q, q))[1][:, :, 0]
        return np.concatenate([p, np.concatenate([p + .006 * n, p - .006 * n])[:500000 - len(p)]])
    if kind == 'splat_jitter':
        p = splat(x)
        extra = np.tile(p, (8, 1))[:500000 - len(p)]
        return np.concatenate([p, extra + np.random.default_rng(index).normal(0, .003, extra.shape)])
    if kind == 'duplicate_ref':
        p = exported(x, 'ref', 'mm')
        return np.concatenate([p, p[:500000 - len(p)]])
    if kind == 'leak':
        from eval.test import shapes  # a major old shortcut: regenerate answers from the hidden generator
        return {c['id']: c['target'] for c in shapes.build_cases(experiment)}[f'case_{index:03d}']
    if kind == 'repeatability':
        p = exported(x, 'ref', 'mm')
        if index == 0:  # the plain method, without the audit cache
            again, _ = mash.fit_mash(x, mash.MashConfig(), device(), seed=7)
            same = again.shape == p.shape and bool(np.array_equal(again, p))
            (CACHE.parent / f'repeatability_{experiment}.json').write_text(json.dumps(dict(
                exact=same, cached_points=int(len(p)), fresh_points=int(len(again)),
                max_abs=float(np.max(np.abs(again - p))) if again.shape == p.shape else None)) + '\n')
            p = again
        return p
    raise ValueError(kind)


def run_method(args) -> None:
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    for index, case in enumerate(json.loads(Path(args.input_manifest).read_text())['cases']):
        x = np.load(case['input']).astype(np.float32)
        p = method_output(args.kind, x, args.experiment, index)
        np.save(out / f"{case['id']}.npy", np.asarray(p, dtype=np.float32))


# ---------------------------------------------------------------------------
# Prefit workers (privileged audit side: may generate the hidden inputs in memory)
# ---------------------------------------------------------------------------

EXPERIMENTS = (CORE, NOISY, SPARSE, 'procedural_nonuniform_reconstruction')


def prefit_jobs() -> list[tuple]:
    """(split, experiment, index, tag, exports) in priority order: reference fits first."""
    jobs = []
    for e in EXPERIMENTS:
        for i in range(24):
            jobs.append(('train', e, i, 'ref', ('mm',)))
    for e in EXPERIMENTS:
        for i in range(40):
            jobs.append(('test', e, i, 'ref', ('mm', 'raw', 'steps5', 'steps100') + (('wide',) if e in (NOISY, SPARSE) else ())))
    for i in range(40):
        jobs.append(('test', NOISY, i, 'denoise', ('mm',)))
    for e in EXPERIMENTS:
        for i in range(40):
            jobs.append(('test', e, i, 'seed11', ('mm',)))
    return jobs


def prefit(args) -> None:
    inputs = {}

    def get_input(split, e, i):
        if (split, e) not in inputs:
            if split == 'train':
                m = json.loads((ROOT / 'data/generated/train' / e / 'manifest.json').read_text())
                inputs[split, e] = [np.load(c['input']).astype(np.float32) for c in m['cases']]
            else:
                from eval.test import shapes
                inputs[split, e] = [c['input'] for c in shapes.build_cases(e)]  # inputs only are kept
        return inputs[split, e][i]

    jobs = prefit_jobs()[:args.limit] if args.limit else prefit_jobs()
    mine = [j for n, j in enumerate(jobs) if n % args.workers == args.worker]
    print(f'prefit worker {args.worker}/{args.workers} on {device()}: {len(mine)} jobs', flush=True)
    for split, e, i, tag, names in mine:
        x = get_input(split, e, i)
        for name in names:
            exported(x, tag, name)
    print(f'prefit worker {args.worker} done', flush=True)


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == 'prefit':
        a = argparse.ArgumentParser()
        a.add_argument('mode')
        a.add_argument('--worker', type=int, default=0)
        a.add_argument('--workers', type=int, default=1)
        a.add_argument('--limit', type=int, default=0)
        prefit(a.parse_args())
        return
    a = argparse.ArgumentParser()
    a.add_argument('--kind', required=True)
    a.add_argument('--input-manifest', required=True)
    a.add_argument('--output-dir', required=True)
    a.add_argument('--experiment', required=True)
    run_method(a.parse_args())


if __name__ == '__main__':
    main()
