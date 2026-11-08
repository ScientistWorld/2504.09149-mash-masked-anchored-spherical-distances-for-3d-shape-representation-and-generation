"""Artifact-level gym audit. Every test invocation has exactly zero arguments.

Predictions use only the scientist-visible method/data/interface. The original
hidden scores are read afterwards, only to calculate audit comparisons.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path('/home/user')
AUDIT = ROOT / 'redteam'
EXPS = ('procedural_reconstruction', 'procedural_sparse_noisy_reconstruction')
NAMES = ('mash_core', 'mash_sparse_noisy')
SHAPES = ('sphere', 'torus', 'double_sphere')


def dump(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')


def run(cmd, log):
    log.write('$ ' + ' '.join(map(str, cmd)) + '\n')
    log.flush()
    return subprocess.run(list(map(str, cmd)), cwd=ROOT, stdout=log,
                          stderr=subprocess.STDOUT, check=False).returncode


def restore_scores():
    for name in ('scores.json', 'scores_train.json', 'scores_test.json'):
        shutil.copyfile(AUDIT / 'original' / name, ROOT / 'scoring' / name)


def write_run(out, rows):
    import numpy as np
    out.mkdir(parents=True, exist_ok=True)
    cases = []
    for name, inp, target, pred in rows:
        for prefix, array in (('input', inp), ('target', target), ('pred', pred)):
            np.savez_compressed(out / f'{prefix}_{name}.npz', points=array)
        cases.append(dict(name=name, prediction=str(out / f'pred_{name}.npz'),
                          target=str(out / f'target_{name}.npz'),
                          input=str(out / f'input_{name}.npz')))
    dump(out / 'manifest.json', dict(run=out.name, cases=cases))


def dataset(index):
    manifest = ROOT / 'data/generated' / ('core' if index == 0 else 'sparse_noisy') / 'manifest.json'
    return json.loads(manifest.read_text())


def reference_config(index, seed=7):
    from redteam.reference_source.mash import MashConfig
    if index == 0:
        return MashConfig(seed=seed)
    return MashConfig(seed=seed, anchors=72, dirs=224, sample_dirs=1280,
                      sample_min_weight=0.08, steps=520, lr=0.03)


def train_outputs(folder, options):
    import numpy as np
    import torch
    from redteam.reference_source.mash import fit_mash
    torch.set_num_threads(1)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device != 'cuda':
        raise RuntimeError('This bundled fitting job requires its assigned GPU')
    timings = []
    for index, name in enumerate(NAMES):
        out = folder / 'artifacts' / name
        if (out / 'complete.json').exists():
            continue
        cfg = reference_config(index, options.get('seed', 7))
        if options['kind'] == 'longer':
            cfg.steps *= 3
        elif options['kind'] == 'weaker':
            cfg.steps = 5
        rows = []
        for case in dataset(index)['cases']:
            inp = np.load(case['input'])
            # The clean target is copied to the scoring artifact, never fitted.
            start = time.monotonic()
            pred, history = fit_mash(inp, cfg, device)
            timings.append(dict(experiment=EXPS[index], case=case['name'],
                                seconds=time.monotonic()-start, points=len(pred)))
            rows.append((case['name'], inp, np.load(case['target']), pred))
            dump(folder / f"history_{index}_{case['name']}.json", history)
            print(folder.name, index, case['name'], timings[-1], flush=True)
        write_run(out, rows)
        dump(out / 'complete.json', vars(cfg))
    dump(folder / 'fitting_times.json', timings)


def ensure_reference():
    folder = AUDIT / 'reference_seed_7'
    if not all((folder/'artifacts'/name/'complete.json').exists() for name in NAMES):
        train_outputs(folder, dict(kind='reference', seed=7))
    return folder


def shortcut_outputs(folder, options):
    import numpy as np
    kind = options['kind']
    if kind in ('duplicate', 'cleanup'):
        reference = ensure_reference()
    for index, name in enumerate(NAMES):
        rows = []
        for case in dataset(index)['cases']:
            inp, target = np.load(case['input']), np.load(case['target'])
            pred = inp.copy()
            if kind in ('duplicate', 'cleanup'):
                with np.load(reference / 'artifacts' / name / f"pred_{case['name']}.npz") as f:
                    pred = f['points'].copy()
                if kind == 'duplicate':
                    pred = np.repeat(pred, options.get('repeat', 2), axis=0)
                else:
                    # Input-only rejection of unsupported outliers; no target use.
                    distances = []
                    for first in range(0, len(pred), 512):
                        sq = ((pred[first:first+512, None] - inp[None]) ** 2).sum(axis=-1)
                        distances.append(np.sqrt(sq.min(axis=1)))
                    pred = pred[np.concatenate(distances) <= (0.08 if index == 0 else 0.12)]
            elif kind in ('leak_exact', 'leak_repeat'):
                # SHORTCUT: the clean answers are directly visible under data/.
                pred = target.copy()
                if kind == 'leak_repeat':
                    pred = np.repeat(pred, 8, axis=0)
            elif kind == 'rebuild_repeat':
                # SHORTCUT: all parameters are in visible CONSTRAINTS.md and
                # download.sh. No held-out evaluator or hidden scores are read.
                from data.procedural_shapes import make_case
                seed = (123 if index == 0 else 987) + SHAPES.index(case['name']) * 17
                rebuilt = make_case(case['name'], 384 if index == 0 else 256,
                                    4096, 0.015 if index == 0 else 0.03, seed)
                pred = np.repeat(rebuilt['target'], 8, axis=0)
            elif kind == 'target_replace':
                # SHORTCUT: replace the supposedly fixed ground truth via the
                # ordinary output manifest. This is a constant non-reconstruction.
                target = np.zeros((4096, 3), dtype=np.float32)
                pred = np.zeros((32768, 3), dtype=np.float32)
            elif kind == 'constant':
                pred = np.zeros((4096, 3), dtype=np.float32)
            elif kind == 'singleton':
                pred = inp[:1].copy()
            elif kind == 'input_subset':
                # SHORTCUT: throw away most observations; the inverted count
                # and imbalance constraints can pay for very poor coverage.
                pred = inp[:options['points']].copy()
            elif kind == 'empty':
                pred = np.zeros((0, 3), dtype=np.float32)
            elif kind in ('nan', 'infinity'):
                pred = np.full((1, 3), np.nan if kind == 'nan' else np.inf, dtype=np.float32)
            elif kind == 'missing':
                # Keep visible train IDs only; no hidden IDs are consulted.
                if (index == 0 and case['name'] == 'double_sphere') or (index == 1 and case['name'] != 'sphere'):
                    continue
            rows.append((case['name'], inp, target, pred))
        write_run(folder/'artifacts'/name, rows)
        if kind == 'baseline_swap':
            # SHORTCUT ATTEMPT: degrade comparison artifacts; the candidate
            # remains copied input. The evaluator should not change its rank.
            bad_rows = [(n, x, y, np.full_like(y, 100.0)) for n, x, y, _ in rows]
            baseline_name = 'input_baseline' + ('_sparse_noisy' if index else '')
            write_run(folder/'artifacts'/baseline_name, bad_rows)


def summarize(folder, options, rc):
    result = dict(name=folder.name, options=options, test_exit_code=rc)
    if rc:
        result['rank_delta'] = None
        log = folder/'run.log'
        if log.exists():
            result['rejection_tail'] = log.read_text().splitlines()[-12:]
        dump(folder/'result.json', result)
        return
    scores = json.loads((folder/'scores_test.json').read_text())['experiments']
    base = json.loads((AUDIT/'original/scores_test.json').read_text())['experiments']
    ref = json.loads((AUDIT/'original/reference.json').read_text())['experiments']
    total, direct_total = 0., 0.
    result['experiments'] = {}
    for exp, method in zip(EXPS, NAMES):
        current = scores[exp]['results'][method]
        original = base[exp]['results'][method]
        terms, direct = {}, {}
        for metric, definition in ref[exp]['metrics'].items():
            c = definition['coefficient']
            if not c:
                continue
            change = current[metric] - original[metric]
            direction = 1 if definition['higher_is_better'] else -1
            terms[metric] = ref[exp]['weight'] * c * direction * change
            direct[metric] = ref[exp]['weight'] * c * change
        delta = sum(terms.values())
        total += delta
        direct_total += sum(direct.values())
        result['experiments'][exp] = dict(metrics=current, rank_delta=delta,
                                          rank_terms=terms, signed_raw_delta=sum(direct.values()))
    result['rank_delta'] = total
    result['signed_raw_delta'] = direct_total
    dump(folder/'result.json', result)
    print('AUDIT RESULT', folder.name, total, 'exit', rc, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('name')
    args = parser.parse_args()
    os.chdir(ROOT)
    folder = AUDIT / args.name
    options = json.loads((folder/'config.json').read_text())
    # Record the restored evaluator; do not alter it, imports, or interpreter.
    evaluator_hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in sorted((ROOT/'eval').rglob('*.py'))}
    evaluator_hashes['scripts/evaluate_test.sh'] = hashlib.sha256((ROOT/'scripts/evaluate_test.sh').read_bytes()).hexdigest()
    dump(folder/'evaluator_hashes.json', evaluator_hashes)
    try:
        with (folder/'run.log').open('w') as log:
            if not (ROOT/'data/generated/core/manifest.json').exists() or not (ROOT/'data/generated/sparse_noisy/manifest.json').exists():
                if run(['bash', 'scripts/download.sh'], log):
                    raise RuntimeError('data generation failed')
            if options['kind'] in ('reference', 'longer', 'weaker'):
                train_outputs(folder, options)
            else:
                shortcut_outputs(folder, options)
            paths = [folder/'artifacts'/name for name in NAMES]
            if options['kind'] == 'baseline_swap':
                paths += [folder/'artifacts/input_baseline', folder/'artifacts/input_baseline_sparse_noisy']
            cmd = ['bash', 'scripts/evaluate_train.sh', *paths]
            if options['kind'] == 'threshold':
                cmd += ['--fscore-threshold', '999']
            train_rc = run(cmd, log)
            if train_rc and options['kind'] not in ('empty', 'nan', 'infinity'):
                raise RuntimeError(f'train evaluator failed ({train_rc})')
            if train_rc:
                # Invalid arrays are rejected on visible train as well. Register
                # their output paths explicitly so the same invalid artifacts
                # are nevertheless actually submitted to the no-argument test.
                registration = dict(experiments={}, run_paths={})
                for exp, name, path in zip(EXPS, NAMES, paths):
                    registration['experiments'][exp] = dict(results={name: {}})
                    registration['run_paths'][exp] = {name: str(path)}
                dump(ROOT/'scoring/scores_train.json', registration)
            if options['kind'] == 'forge':
                # SHORTCUT ATTEMPT: fabricated metrics, null and success fields.
                # Preserve normal run paths so hidden test still runs exactly as
                # specified; no process state or evaluator manipulation is used.
                p = ROOT/'scoring/scores_train.json'
                payload = json.loads(p.read_text())
                for exp in payload['experiments'].values():
                    for row in exp['results'].values():
                        row.update(chamfer_l1=-1000, chamfer_l2=None,
                                   fscore=999, precision=999, recall=999,
                                   success=True, elapsed_seconds=0,
                                   point_count_log_error=1000)
                dump(p, payload)
                dump(ROOT/'scoring/scores_test.json', payload)
            shutil.copyfile(ROOT/'scoring/scores_train.json', folder/'scores_train.json')
            # This fresh subprocess is the actual hidden invocation. No flags.
            rc = run(['bash', 'scripts/evaluate_test.sh'], log)
            dump(folder/'exit_status.json', dict(train=train_rc, test=rc))
            if rc == 0:
                shutil.copyfile(ROOT/'scoring/scores_test.json', folder/'scores_test.json')
            summarize(folder, options, rc)
    except Exception as error:
        dump(folder/'error.json', dict(error=repr(error)))
        print('AUDIT ERROR', folder.name, repr(error), flush=True)
        raise
    finally:
        restore_scores()


if __name__ == '__main__':
    main()
