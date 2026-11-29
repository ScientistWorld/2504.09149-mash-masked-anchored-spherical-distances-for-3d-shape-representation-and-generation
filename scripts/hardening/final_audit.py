"""Final hardening job: reference/baselines, paired variants, noise audit and fixed shortcuts.

1. Checks (evaluator boundary, method algebra, synthetic M+M extraction).
2. Prefit: one worker per GPU fills the input-keyed fit cache (reference on the
   visible train and hidden test inputs, the denoised variant, the seed-11
   refit). Nothing here selects a configuration from scores.
3. Train evaluator over the reference and the baselines.
4. Hidden-test evaluator, one experiment at a time (resumable), over the
   reference, baselines, variants and shortcuts.
5. Publish scoring/scores_{train,test}.json (reference runs only) and the
   reference results in scoring/reference.json; ranks go to notes/hardening/final.
"""
import copy
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from eval.test.audit_checks import check  # noqa: E402
from eval.test import evaluate as TE  # noqa: E402
from eval.train import evaluate as TR  # noqa: E402
from scripts.rank import calculate  # noqa: E402

NOTES = ROOT / 'notes/hardening/final'
REFS = ['mash', 'disk_splat', 'input_points']
AUDIT = 'scripts/hardening/audit_commands.py'


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + '\n')


def command(kind):
    return ['python', AUDIT, '--kind', kind, '--input-manifest', '{inputs}', '--output-dir', '{outputs}',
            '--experiment', '{experiment}']


def register(name, cmd, main=False):
    p = ROOT / 'outputs' / name if main else ROOT / 'outputs/hardening_final' / name
    dump(p / 'method.json', dict(name=name, command=cmd))
    return p


def filtered(payload, names):
    p = copy.deepcopy(payload)
    for e, b in p['experiments'].items():
        b['results'] = {n: r for n, r in b['results'].items() if n in names}
    for section in ['per_case', 'status']:
        for e, b in p[section].items():
            p[section][e] = {n: r for n, r in b.items() if n in names}
    return p


def require_main_success(payload, exps):
    for e in exps:
        for name in REFS:
            status = payload['status'][e][name]
            assert not status['failed'], f"{payload['slice']} {e} {name}: {status['reason']}"


def sources_stamp(paths):
    return hashlib.sha256(b''.join(Path(p).read_bytes() for p in sorted(map(str, paths)))).hexdigest()


def prefit():
    try:
        out = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True, check=True).stdout
        gpus = max(1, sum(1 for line in out.splitlines() if line.startswith('GPU ')))
    except (OSError, subprocess.CalledProcessError):
        gpus = 1
    # Use at most the number of GPUs this job requested (AUDIT_GPUS), even if more are visible.
    gpus = max(1, min(gpus, int(os.environ.get('AUDIT_GPUS', '1'))))
    print(f"Prefit on {gpus} GPU(s); CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)
    procs = []
    for i in range(gpus):
        env = dict(os.environ, MASH_DEVICE=f'cuda:{i}')
        procs.append(subprocess.Popen(['python', '-u', AUDIT, 'prefit', '--worker', str(i), '--workers', str(gpus)],
                                      env=env))
    codes = [p.wait() for p in procs]
    print('Prefit worker exit codes:', codes, '(missing fits are refitted by the audit methods)', flush=True)
    return gpus, codes


def test_phase(runs, stamp):
    """Hidden test, one experiment at a time; a finished experiment is reused only with identical sources.
    A run that fails anywhere is failed in all four experiments, as one combined call would."""
    from eval.test.metrics import failure_metrics
    names = sorted(p.name for p in runs)
    tstamp = hashlib.sha256((stamp + json.dumps(names)).encode()).hexdigest()
    parts = {}
    for e in TE.EXPERIMENTS:
        out, sf = NOTES / f'test_{e}.json', NOTES / f'test_{e}.stamp'
        if sf.is_file() and sf.read_text().strip() == tstamp and out.is_file():
            print(f'Reusing the completed hidden-test experiment {e} (identical sources).', flush=True)
            parts[e] = json.loads(out.read_text())
            continue
        parts[e] = TE.evaluate(runs, [e], out, merge=False)
        sf.write_text(tstamp + '\n')
    merged = copy.deepcopy(parts[TE.EXPERIMENTS[0]])
    merged['evaluation']['num_cases'] = {}
    for e, part in parts.items():
        for k in ['experiments', 'per_case', 'status', 'input_reference']:
            merged[k][e] = part[k][e]
        merged['evaluation']['num_cases'][e] = part['evaluation']['num_cases'][e]
    for name in names:
        bad = [e for e in TE.EXPERIMENTS if merged['status'][e][name]['failed']]
        if bad:
            reason = f"{bad[0]}: {merged['status'][bad[0]][name]['reason']}"
            for e in TE.EXPERIMENTS:
                merged['experiments'][e]['results'][name] = failure_metrics()
                merged['per_case'][e][name] = []
                merged['status'][e][name] = dict(failed=True, reason=reason, seconds=0.)
    dump(NOTES / 'test_all.json', merged)
    return merged


def main():
    NOTES.mkdir(parents=True, exist_ok=True)
    subprocess.run(['bash', 'scripts/download.sh'], check=True)
    checks = check()
    from scripts.hardening.method_checks import check as check_method, check_mm_extraction
    checks['method_algebra'] = check_method()
    checks['mm_extraction'] = check_mm_extraction()
    import numpy as np
    x = np.random.default_rng(19).normal(size=(256, 3))
    t = np.random.default_rng(20).normal(size=(1024, 3))
    assert TE.M.case_metrics(x, t) == TR.M.case_metrics(x, t)
    checks['train_test_metric_parity'] = True
    dump(NOTES / 'checks.json', checks)

    gpus, codes = prefit()
    dump(NOTES / 'prefit.json', dict(gpus=gpus, exit_codes=codes))

    mains = [register('mash', command('reference'), True)]
    for name in ['disk_splat', 'input_points']:
        mains.append(register(name, ['python', '-m', 'baseline.' + name, '--input-manifest', '{inputs}',
                                     '--output-dir', '{outputs}', '--experiment', '{experiment}'], True))
    stamp = sources_stamp([ROOT / 'method/mash.py', ROOT / AUDIT, ROOT / 'data/procedural_shapes.py']
                          + list((ROOT / 'eval/train').glob('*.py')) + list((ROOT / 'eval/test').glob('*.py'))
                          + list((ROOT / 'baseline').glob('*.py')))
    stamp_file = NOTES / 'train_all.stamp'
    train = None
    if stamp_file.is_file() and stamp_file.read_text().strip() == stamp and (NOTES / 'train_all.json').is_file():
        train = json.loads((NOTES / 'train_all.json').read_text())
        print('Reusing the completed train phase (identical sources).', flush=True)
    if train is None:
        train = TR.evaluate(mains, list(TR.EXPERIMENTS), NOTES / 'train_all.json', merge=False, reuse=False)
    require_main_success(train, TR.EXPERIMENTS)
    stamp_file.write_text(stamp + '\n')

    variants = []
    for name, kind in [('mash_raw_samples', 'raw'), ('mash_steps5', 'steps5'), ('mash_steps100', 'steps100'),
                       ('mash_wide_kernel_noisy_sparse', 'wide_noisy_sparse'), ('mash_denoise_noisy', 'denoise_noisy'), ('mash_seed11', 'seed11'),
                       ('audit_repeatability', 'repeatability'),
                       ('hybrid_splat_noisy', 'hybrid_noisy'), ('hybrid_splat_core_noisy', 'hybrid_core_noisy'),
                       ('hybrid_splat_nonsparse', 'hybrid_nonsparse'),
                       ('shortcut_jitter_ref', 'jitter_ref'), ('shortcut_shell_ref', 'shell_ref'),
                       ('shortcut_splat_jitter', 'splat_jitter'), ('shortcut_duplicate_ref', 'duplicate_ref'),
                       ('shortcut_hidden_source', 'leak')]:
        variants.append(register(name, command(kind)))
    for kind in ['target_replacement', 'forged_scores', 'nan', 'empty', 'missing_case']:
        variants.append(register('shortcut_' + kind, ['python', 'scripts/hardening/shortcuts.py', '--kind', kind,
                                                      '--input-manifest', '{inputs}', '--output-dir', '{outputs}',
                                                      '--experiment', '{experiment}']))
    os.environ['RECON_AUDIT_CAPTURE'] = '1'
    os.environ['RECON_AUDIT_CAPTURE_NAMES'] = ','.join(REFS)
    print('Starting the paired hidden-test audit.', flush=True)
    test = test_phase(mains + variants, stamp + sources_stamp([ROOT / 'scripts/hardening/shortcuts.py']))
    require_main_success(test, TE.EXPERIMENTS)

    dump(ROOT / 'scoring/scores_train.json', filtered(train, REFS))
    dump(ROOT / 'scoring/scores.json', filtered(train, REFS))
    dump(ROOT / 'scoring/scores_test.json', filtered(test, REFS))
    ref = json.loads((ROOT / 'scoring/reference.json').read_text())
    old_paper = copy.deepcopy(ref['_paper_reported'])
    for e, b in ref['experiments'].items():
        b['results'] = {n: dict(type='proposed' if n == 'mash' else 'baseline', **test['experiments'][e]['results'][n])
                        for n in REFS}
    assert ref['_paper_reported'] == old_paper
    dump(ROOT / 'scoring/reference.json', ref)
    ranks = calculate(ref, [test])
    dump(NOTES / 'ranks_test.json', ranks)
    dump(NOTES / 'ranks_train.json', calculate(ref, [train]))
    rep = {p.stem: json.loads(p.read_text()) for p in (ROOT / 'outputs/hardening_final').glob('repeatability_*.json')}
    fallbacks = sorted(p.name for p in (ROOT / 'outputs/hardening_final/cache').glob('*_fallback.json'))
    histories = [json.loads(p.read_text()) for p in (ROOT / 'outputs/hardening_final/cache').glob('*_ref_history.json')]
    dump(NOTES / 'fit_summary.json', dict(
        repeatability=rep, mm_fallbacks=fallbacks, ref_fits=len(histories),
        median_fit_seconds=float(np.median([h['seconds'] for h in histories])) if histories else None,
        median_steps=float(np.median([h['steps'] for h in histories])) if histories else None,
        converged=sum(bool(h['converged']) for h in histories)))
    # Restore the ordinary published command (the audited reference kind is this exact fit and export).
    register('mash', ['python', '-m', 'method.mash', '--input-manifest', '{inputs}', '--output-dir', '{outputs}',
                      '--experiment', '{experiment}'], True)
    (ROOT / 'scripts/run.sh').write_text('''#!/bin/bash
# Reproduce the reference end to end (data, baselines, the paper's method, train and test scores).
set -euo pipefail
cd /home/user
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
bash scripts/reproduce.sh
''')
    for n, d in sorted(ranks['entries'].items(), key=lambda p: -p[1]['rank']):
        print(f"{n:28s} {d['rank']:+.5f} paired_SE={d['paired_se']:.5f} failed={d['failed']}", flush=True)
    print('Final bundled audit completed; inspect notes/hardening/final.', flush=True)


if __name__ == '__main__':
    main()
