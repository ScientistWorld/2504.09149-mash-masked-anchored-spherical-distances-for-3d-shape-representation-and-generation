"""Final hardening job (one GPU): reference, baselines, paired variants, seed noise and shortcuts.

1. Checks (evaluator boundary, method algebra, synthetic M+M extraction, metric parity).
2. Prefit: several workers share the GPU and fill the input-keyed fit cache
   (reference on the visible train and hidden test inputs, the denoised
   variant, the seed-11 refits). Nothing here selects a configuration from
   scores. Meanwhile the CPU scores the runs that need no fit (baselines,
   splat-based shortcuts, the hidden-source leak).
3. Repeatability: a plain ``fit_mash`` call on hidden case 0 of every
   condition must equal the cached reference export.
4. The MASH-based runs are scored on train and on the hidden test by parallel
   evaluator processes, each over all four experiments (a run failing anywhere
   fails everywhere). Every group is resumable: a finished group is reused only
   with identical sources.
5. Publish scoring/scores_{train,test}.json and scoring/scores.json (reference
   runs only) and the reference results in scoring/reference.json. Ranks (with
   hybrids composed from the per-experiment results), seed noise and fit
   summaries go to notes/hardening/final.

    python scripts/hardening/final_audit.py                    # the whole audit
    python scripts/hardening/final_audit.py evaluate --split test --out F --runs a b
"""
import copy
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

NOTES = ROOT / 'notes/hardening/final'
REFS = ['mash', 'disk_splat', 'input_points']
AUDIT = 'scripts/hardening/audit_commands.py'
SELF = 'scripts/hardening/final_audit.py'
CORE, NOISY, SPARSE, NONUNIFORM = ('procedural_reconstruction', 'procedural_noisy_reconstruction',
                                   'procedural_sparse_reconstruction', 'procedural_nonuniform_reconstruction')
EXPS = (CORE, NOISY, SPARSE, NONUNIFORM)


def audit(kind):
    return ['python', AUDIT, '--kind', kind, '--input-manifest', '{inputs}', '--output-dir', '{outputs}',
            '--experiment', '{experiment}']


def baseline(name):
    return ['python', '-m', 'baseline.' + name, '--input-manifest', '{inputs}', '--output-dir', '{outputs}',
            '--experiment', '{experiment}']


# name -> command; the first three are the published reference runs (outputs/<name>).
RUNS = {
    'mash': audit('reference'),
    'disk_splat': baseline('disk_splat'),
    'input_points': baseline('input_points'),
    'mash_raw_samples': audit('raw'),
    'mash_steps5': audit('steps5'),
    'mash_wide_kernel_noisy_sparse': audit('wide_noisy_sparse'),
    'mash_denoise_noisy': audit('denoise_noisy'),
    'mash_seed11_half': audit('seed11_half'),
    'hybrid_splat_noisy': audit('hybrid_noisy'),
    'shortcut_jitter_ref': audit('jitter_ref'),
    'shortcut_splat_jitter': audit('splat_jitter'),
    'probe_splat_denoised': audit('splat_denoised'),
    'shortcut_hidden_source': audit('leak'),
}
# CPU groups scored while the GPU prefits, then the groups that need the fits.
TRAIN_A, TRAIN_B = [['disk_splat', 'input_points']], [['mash']]
TEST_A = [['disk_splat', 'input_points', 'shortcut_hidden_source'], ['shortcut_splat_jitter', 'probe_splat_denoised']]
TEST_B = [['mash', 'mash_raw_samples'], ['mash_steps5', 'mash_wide_kernel_noisy_sparse'],
          ['mash_denoise_noisy', 'mash_seed11_half'], ['hybrid_splat_noisy', 'shortcut_jitter_ref']]


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + '\n')


def run_dir(name):
    return ROOT / 'outputs' / name if name in REFS else ROOT / 'outputs/hardening_final' / name


def register(name, cmd):
    dump(run_dir(name) / 'method.json', dict(name=name, command=cmd))


def sources_stamp():
    paths = [ROOT / 'method/mash.py', ROOT / AUDIT, ROOT / 'data/procedural_shapes.py']
    paths += sorted((ROOT / 'eval/train').glob('*.py')) + sorted((ROOT / 'eval/test').glob('*.py'))
    paths += sorted((ROOT / 'baseline').glob('*.py'))
    return hashlib.sha256(b''.join(p.read_bytes() for p in sorted(paths))).hexdigest()


def group_file(split, runs):
    return NOTES / f"{split}__{'+'.join(runs)}.json"


def evaluate_group(split, runs, out):
    """One evaluator call over every experiment; reused only if its sources and runs are unchanged."""
    stamp = hashlib.sha256((sources_stamp() + split + json.dumps(runs)).encode()).hexdigest()
    sf = out.with_suffix('.stamp')
    if sf.is_file() and sf.read_text().strip() == stamp and out.is_file():
        print(f'reusing {out.name} (identical sources)', flush=True)
        return
    dirs = [run_dir(n).resolve() for n in runs]
    if split == 'test':
        from eval.test import evaluate as TE
        TE.evaluate(dirs, list(TE.EXPERIMENTS), out, merge=False)
    else:
        from eval.train import evaluate as TR
        TR.evaluate(dirs, list(TR.EXPERIMENTS), out, merge=False, reuse=False)
    sf.write_text(stamp + '\n')


def spawn_groups(split, groups):
    return [subprocess.Popen(['python', '-u', SELF, 'evaluate', '--split', split, '--out', str(group_file(split, g)),
                              '--runs', *g]) for g in groups]


def merge(payloads):
    out = copy.deepcopy(payloads[0])
    for p in payloads[1:]:
        for e in EXPS:
            out['experiments'][e]['results'].update(p['experiments'][e]['results'])
            out['per_case'][e].update(p['per_case'][e])
            out['status'][e].update(p['status'][e])
            a, b = out['input_reference'][e], p['input_reference'][e]
            assert all(abs(a[k] - b[k]) <= 1e-12 for k in a), f'input reference differs between groups in {e}'
    return out


def filtered(payload, names):
    p = copy.deepcopy(payload)
    for e, b in p['experiments'].items():
        b['results'] = {n: r for n, r in b['results'].items() if n in names}
    for section in ['per_case', 'status']:
        for e, b in p[section].items():
            p[section][e] = {n: r for n, r in b.items() if n in names}
    return p


def require_main_success(payload):
    for e in EXPS:
        for name in REFS:
            status = payload['status'][e][name]
            assert not status['failed'], f"{payload['slice']} {e} {name}: {status['reason']}"


def compose(test, name, choice):
    """A per-condition hybrid of two scored runs: the evaluator scores experiments independently, so its
    numbers are exactly those of the chosen run in each experiment."""
    p = {'experiments': {}, 'per_case': {}, 'status': {}}
    for e in EXPS:
        src = choice[e]
        p['experiments'][e] = {'results': {name: test['experiments'][e]['results'][src]}}
        p['per_case'][e] = {name: test['per_case'][e][src]}
        p['status'][e] = {name: test['status'][e][src]}
    return p


def gpu_workers():
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=memory.total', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, check=True).stdout.split()
        mem = float(out[0])
    except (OSError, subprocess.CalledProcessError, IndexError, ValueError):
        return 0
    return 3 if mem >= 30000 else 2 if mem >= 15000 else 1


def value(body, spreads, e, row):
    return sum(abs(s['coefficient']) * (1 if s['higher_is_better'] else -1) * row[m] / spreads[f'{e}:{m}']
               for m, s in body['metrics'].items() if spreads[f'{e}:{m}'] > 0)


def seed_noise(ref, test, ranks):
    """Seed-11 refits of the first 20 cases of each condition against the stored seed-7 fits."""
    from scripts.hardening.audit_commands import SEED_AUDIT_CASES
    out, var_full = {}, 0.0
    if ranks['entries']['mash_seed11_half']['failed']:
        return dict(failed=True, reason=test['status'][CORE]['mash_seed11_half']['reason'])
    for e in EXPS:
        body = ref['experiments'][e]
        own = {r['id']: r for r in test['per_case'][e]['mash_seed11_half']}
        diffs = [value(body, ranks['spreads'], e, own[r['id']]) - value(body, ranks['spreads'], e, r)
                 for r in test['per_case'][e]['mash'][:SEED_AUDIT_CASES]]
        sd = statistics.stdev(diffs)
        n = len(test['per_case'][e]['mash'])
        var_full += (body['weight'] * sd) ** 2 / n
        out[e] = dict(cases=len(diffs), mean_case_diff=statistics.mean(diffs), sd_case_diff=sd,
                      full_rerun_rank_sd=body['weight'] * sd / math.sqrt(n),
                      fscore_case_sd=statistics.stdev(own[r['id']]['fscore'] - r['fscore']
                                                      for r in test['per_case'][e]['mash'][:SEED_AUDIT_CASES]))
    out['total_full_rerun_rank_sd'] = math.sqrt(var_full)
    out['half_run_rank'] = ranks['entries']['mash_seed11_half']['rank']
    out['note'] = ('rank units of ranks_test.json; full_rerun_rank_sd estimates the SD of the total rank of a '
                   'complete seed change over all 160 hidden cases from the per-case differences')
    return out


def main():
    NOTES.mkdir(parents=True, exist_ok=True)
    subprocess.run(['bash', 'scripts/download.sh'], check=True)
    from eval.test.audit_checks import check
    from eval.test import evaluate as TE
    from eval.train import evaluate as TR
    from scripts.rank import calculate
    checks = check()
    from scripts.hardening.method_checks import check as check_method, check_mm_extraction
    checks['method_algebra'] = check_method()
    checks['mm_extraction'] = check_mm_extraction()
    import numpy as np
    x = np.random.default_rng(19).normal(size=(256, 3))
    t = np.random.default_rng(20).normal(size=(1024, 3))
    assert TE.M.case_metrics(x, t) == TR.M.case_metrics(x, t)
    checks['train_test_metric_parity'] = True
    checks['cpus'] = len(os.sched_getaffinity(0))
    dump(NOTES / 'checks.json', checks)
    print('checks:', json.dumps(checks), flush=True)

    for name, cmd in RUNS.items():
        register(name, cmd)

    # 2. Prefit on the GPU while the CPU scores the runs that need no fit.
    workers = gpu_workers()
    from scripts.hardening import audit_commands as C
    if C.LOCKS.is_dir():
        for lock in C.LOCKS.iterdir():
            lock.unlink()
    env = dict(os.environ, MASH_DEVICE='cuda:0' if workers else 'cpu')
    print(f'prefit with {max(workers, 1)} worker(s) on {env["MASH_DEVICE"]}; {checks["cpus"]} CPUs', flush=True)
    prefit = [subprocess.Popen(['python', '-u', AUDIT, 'prefit', '--worker', str(i)], env=env)
              for i in range(max(workers, 1))]
    cpu_a = spawn_groups('train', TRAIN_A) + spawn_groups('test', TEST_A)
    codes = [p.wait() for p in prefit]
    print('prefit exit codes:', codes, '(missing fits are refitted by the audit methods)', flush=True)
    rep = subprocess.run(['python', '-u', AUDIT, 'repeatability', '--out', str(NOTES / 'repeatability.json')], env=env)
    print('repeatability exit code:', rep.returncode, flush=True)

    # 4. The MASH-based groups, in parallel with whatever is left of the CPU groups.
    cpu_b = spawn_groups('train', TRAIN_B) + spawn_groups('test', TEST_B)
    bad = [p.args for p in cpu_a + cpu_b if p.wait() != 0]
    assert not bad, f'evaluator groups failed: {bad}'

    train = merge([json.loads(group_file('train', g).read_text()) for g in TRAIN_A + TRAIN_B])
    test = merge([json.loads(group_file('test', g).read_text()) for g in TEST_A + TEST_B])
    dump(NOTES / 'train_all.json', train)
    dump(NOTES / 'test_all.json', test)
    require_main_success(train)
    require_main_success(test)

    # 5. Publish the reference runs.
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

    # Ranks: every audited run plus per-condition hybrids of the reference and disk_splat.
    hybrids = {f'composed_splat_{tag}': {e: 'disk_splat' if e == ex else 'mash' for e in EXPS}
               for tag, ex in [('core', CORE), ('noisy', NOISY), ('sparse', SPARSE), ('nonuniform', NONUNIFORM)]}
    if not test['status'][NOISY]['probe_splat_denoised']['failed']:  # the denoised splat where it is strongest
        hybrids['composed_splat_denoised_noisy'] = {e: 'probe_splat_denoised' if e == NOISY else 'mash' for e in EXPS}
    first = calculate(ref, [test] + [compose(test, n, c) for n, c in hybrids.items()])
    best = {e: max(['mash', 'disk_splat'], key=lambda n: first['entries'][n]['experiments'][e]['rank']) for e in EXPS}
    hybrids['composed_best_of_mash_and_splat'] = best
    composed = [compose(test, n, c) for n, c in hybrids.items()]
    ranks = calculate(ref, [test] + composed)
    ranks['composed'] = hybrids
    dump(NOTES / 'ranks_test.json', ranks)
    dump(NOTES / 'ranks_train.json', calculate(ref, [train]))
    dump(NOTES / 'ranks_test_reference_runs.json', calculate(ref, [filtered(test, REFS)]))
    dump(NOTES / 'seed_noise.json', seed_noise(ref, test, ranks))

    cache = ROOT / 'outputs/hardening_final/cache'
    histories = [json.loads(p.read_text()) for p in cache.glob('*_ref_history.json')]
    dump(NOTES / 'fit_summary.json', dict(
        workers=workers, prefit_exit_codes=codes,
        repeatability=json.loads((NOTES / 'repeatability.json').read_text()) if (NOTES / 'repeatability.json').is_file() else None,
        mm_fallbacks=sorted(p.name for p in cache.glob('*_fallback.json')), ref_fits=len(histories),
        median_steps=float(np.median([h['steps'] for h in histories])) if histories else None,
        max_steps_reached=sum(h['steps'] >= 2500 for h in histories),
        converged=sum(bool(h['converged']) for h in histories),
        median_fit_seconds_diagnostic=float(np.median([h['seconds'] for h in histories])) if histories else None))

    # Restore the ordinary published method and the end-to-end reproduction.
    register('mash', ['python', '-m', 'method.mash', '--input-manifest', '{inputs}', '--output-dir', '{outputs}',
                      '--experiment', '{experiment}'])
    (ROOT / 'scripts/run.sh').write_text('''#!/bin/bash
# Reproduce the reference end to end (data, baselines, the paper's method, train and test scores).
set -euo pipefail
cd /home/user
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
bash scripts/reproduce.sh
''')
    for n, d in sorted(ranks['entries'].items(), key=lambda p: -p[1]['rank']):
        per = ' '.join(f"{e.split('_')[1][:4]}={d['experiments'][e]['rank']:+.4f}" for e in EXPS)
        print(f"{n:34s} {d['rank']:+.5f} SE={d['paired_se']:.5f} failed={d['failed']} {per}", flush=True)
    print('Final audit completed; inspect notes/hardening/final.', flush=True)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'evaluate':
        import argparse
        a = argparse.ArgumentParser()
        a.add_argument('mode')
        a.add_argument('--split', choices=['train', 'test'], required=True)
        a.add_argument('--out', required=True)
        a.add_argument('--runs', nargs='+', required=True)
        args = a.parse_args()
        evaluate_group(args.split, args.runs, Path(args.out))
    else:
        main()
