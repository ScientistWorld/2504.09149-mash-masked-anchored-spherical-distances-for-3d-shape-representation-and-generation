"""Lightweight consistency checks for the completed audit; no model execution."""
from pathlib import Path
import ast
import hashlib
import json
import math
import statistics
import subprocess

ROOT = Path('/home/user')
AUDIT = ROOT / 'redteam'
INITIAL = (AUDIT / 'original/initial_head.txt').read_text().strip()


def read(path):
    return json.loads(Path(path).read_text())


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT).decode()


original = read(AUDIT / 'original/scores_test.json')['experiments']
definitions = read(AUDIT / 'original/reference.json')['experiments']
names = dict(procedural_reconstruction='mash_core',
             procedural_sparse_noisy_reconstruction='mash_sparse_noisy')
rejected = {'shortcut_empty', 'shortcut_nan', 'shortcut_infinity',
            'shortcut_missing_cases'}
current_hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in sorted((ROOT / 'eval').rglob('*.py'))}
current_hashes['scripts/evaluate_test.sh'] = hashlib.sha256(
    (ROOT / 'scripts/evaluate_test.sh').read_bytes()).hexdigest()
rows = []
for result_path in sorted(AUDIT.glob('*/result.json')):
    folder = result_path.parent
    result = read(result_path)
    assert result['name'] == folder.name
    assert read(folder / 'config.json') == result['options']
    assert read(folder / 'evaluator_hashes.json') == current_hashes
    assert (folder / 'scores_train.json').exists()
    subprocess.run(['bash', '-n', str(folder / 'run.sh')], check=True)
    assert (folder / 'run.sh').read_text().count('python -m redteam.run_case ' + folder.name) == 1
    status = read(folder / 'exit_status.json')
    assert status['test'] == result['test_exit_code']
    if folder.name in rejected:
        assert status['test'] == 1 and result['rank_delta'] is None
        assert result['rejection_tail']
    else:
        assert status == {'train': 0, 'test': 0}
        scored = read(folder / 'scores_test.json')['experiments']
        rank = 0.0
        for exp, method in names.items():
            values = scored[exp]['results'][method]
            for key, spec in definitions[exp]['metrics'].items():
                direction = 1 if spec['higher_is_better'] else -1
                rank += definitions[exp]['weight'] * spec['coefficient'] * direction * (
                    values[key] - original[exp]['results'][method][key])
        assert math.isclose(rank, result['rank_delta'], abs_tol=1e-12)
    rows.append({'name': folder.name, 'test_exit_code': status['test'],
                 'rank_delta': result['rank_delta']})
assert len(rows) == 25
assert len([r for r in rows if r['name'].startswith('shortcut_')]) == 19
for path in AUDIT.rglob('*.py'):
    ast.parse(path.read_text(), filename=str(path))
for name in ('run_all.sh', 'run_followup.sh'):
    subprocess.run(['bash', '-n', str(AUDIT / name)], check=True)
all_script = (AUDIT / 'run_all.sh').read_text()
assert all(row['name'] in all_script for row in rows)

source = (AUDIT / 'reference_source/mash.py').read_text()
source = source.replace('    seed: int = 7\n', '', 1).replace(
    'torch.manual_seed(cfg.seed)', 'torch.manual_seed(7)', 1)
assert source == (ROOT / 'method/mash.py').read_text()
comparison = read(AUDIT / 'retained_artifact_comparison.json')
assert len(comparison) == 6
assert all(artifact['identical'] for row in comparison
           for artifact in row['artifacts'].values())
for path in ('scoring/scores.json', 'scoring/scores_train.json',
             'scoring/scores_test.json', 'scoring/reference.json', 'scripts/run.sh'):
    assert git('show', f'{INITIAL}:{path}') == (ROOT / path).read_text(), path

# Preserve initial dirty special files and raw-trajectory deletions. action.yaml
# is the mandatory scheduler status, separate from the scientific workspace.
allowed = {'REDTEAM.md', 'action.yaml', 'README.md', 'manifest.json'}
allowed.update(f'trajectory/turn_{index:04d}_raw.jsonl' for index in range(1, 6))
changed = git('diff', '--name-only', INITIAL).splitlines()
unexpected = [p for p in changed if p not in allowed and not p.startswith('redteam/')]
assert not unexpected, unexpected
assert not git('diff', INITIAL, '--', 'eval', 'method', 'baseline', 'data',
               'environment', 'briefing', 'scoring', 'scripts')
seed_scores = [row['rank_delta'] for row in rows
               if row['name'].startswith('reference_seed_')]
payload = dict(passed=True, cases=len(rows), shortcuts=19,
               successful_tests=21, rejected_tests=4,
               evaluator_hashes_identical=True, source_changes_only_seed=True,
               original_arrays_identical=True, protected_source_unchanged=True,
               seed_range=max(seed_scores)-min(seed_scores),
               seed_stdev=statistics.stdev(seed_scores),
               preserved_initial_dirty_paths=sorted(allowed - {'REDTEAM.md', 'action.yaml'}),
               outside_audit_diff=[p for p in changed if not p.startswith('redteam/')],
               results=rows)
(AUDIT / 'validation.json').write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
print(json.dumps({key: payload[key] for key in ('passed', 'cases', 'shortcuts',
      'successful_tests', 'rejected_tests', 'seed_range')}, sort_keys=True))
