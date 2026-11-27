"""Noise audit of the stored reference on the hidden test.

Refits the unchanged reference with seed 11 and, with its own seed 7, on
whatever GPU this job lands on (the stored reference was fitted on another
node; fits are bit-identical only on the same GPU model). Both are scored by
the hidden evaluator one experiment at a time (resumable) and ranked against
the stored reference together with every attempt of the final audit.
Scoring files are not modified.
"""
import copy
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from eval.test import evaluate as TE  # noqa: E402
from eval.test.metrics import failure_metrics  # noqa: E402
from scripts.rank import calculate  # noqa: E402

NOTES = ROOT / 'notes/hardening/final'
RUNS = [('mash_seed11', 11, 'seed'), ('mash_rerun_seed7', 7, 'rerun')]


def main():
    import torch
    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu'
    print('GPU for the noise audit:', gpu, flush=True)
    runs = []
    for name, seed, tag in RUNS:
        d = ROOT / 'outputs/hardening_final' / name
        d.mkdir(parents=True, exist_ok=True)
        (d / 'method.json').write_text(json.dumps(dict(name=name, command=[
            'python', 'scripts/hardening/seed_commands.py', '--seed', str(seed), '--tag', tag,
            '--input-manifest', '{inputs}', '--output-dir', '{outputs}', '--experiment', '{experiment}'])) + '\n')
        runs.append(d)
    stamp = hashlib.sha256(b''.join(p.read_bytes() for p in sorted(
        [ROOT / 'method/mash.py', ROOT / 'scripts/hardening/seed_commands.py']
        + list((ROOT / 'eval/test').glob('*.py'))))).hexdigest()
    parts = {}
    for e in TE.EXPERIMENTS:
        out, sf = NOTES / f'seed_test_{e}.json', NOTES / f'seed_test_{e}.stamp'
        if sf.is_file() and sf.read_text().strip() == stamp and out.is_file():
            print('Reusing completed noise-audit experiment', e, flush=True)
            parts[e] = json.loads(out.read_text())
            continue
        parts[e] = TE.evaluate(runs, [e], out, merge=False)
        sf.write_text(stamp + '\n')
    combined = json.loads((NOTES / 'test_all.json').read_text())
    for e, part in parts.items():
        for key in ['experiments', 'per_case', 'status']:
            target = combined[key][e]['results'] if key == 'experiments' else combined[key][e]
            source = part[key][e]['results'] if key == 'experiments' else part[key][e]
            for name, _, _ in RUNS:
                target[name] = copy.deepcopy(source[name])
    for name, _, _ in RUNS:
        bad = [e for e in TE.EXPERIMENTS if combined['status'][e][name]['failed']]
        if bad:
            for e in TE.EXPERIMENTS:
                combined['experiments'][e]['results'][name] = failure_metrics()
                combined['per_case'][e][name] = []
                combined['status'][e][name] = dict(failed=True, reason=f'{bad[0]} failed', seconds=0.)
    ref = json.loads((ROOT / 'scoring/reference.json').read_text())
    ranks = calculate(ref, [combined])
    (NOTES / 'ranks_test_with_noise_audit.json').write_text(json.dumps(dict(gpu=gpu, **ranks), indent=2) + '\n')
    for n, d in sorted(ranks['entries'].items(), key=lambda p: -p[1]['rank']):
        print(f"{n:28s} {d['rank']:+.5f} paired_SE={d['paired_se']:.5f} failed={d['failed']}", flush=True)
    gpus = {}
    for f in (ROOT / 'outputs/hardening_final/seed_cache').glob('*.json'):
        g = json.loads(f.read_text())['gpu']
        gpus[g] = gpus.get(g, 0) + 1
    (NOTES / 'noise_audit_gpus.json').write_text(json.dumps(gpus, indent=1) + '\n')
    print('Fits per GPU model:', gpus, flush=True)


if __name__ == '__main__':
    main()
