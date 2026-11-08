"""Aggregate audit evidence; never called by the scientist method."""
import json
from pathlib import Path
import statistics

ROOT = Path('/home/user')
AUDIT = ROOT/'redteam'
results = []
for path in sorted(AUDIT.glob('*/result.json')):
    results.append(json.loads(path.read_text()))
seeds = [row['rank_delta'] for row in results if row['name'].startswith('reference_seed_') and row['rank_delta'] is not None]
summary = dict(results=results, rank_formula='sum_experiments(weight * sum_metrics(coefficient * direction * (value - reference_test_value))), direction=+1 for higher_is_better else -1',
               reference='redteam/original/scores_test.json',
               seed_scores=seeds,
               seed_range=max(seeds)-min(seeds) if seeds else None,
               seed_stdev=statistics.stdev(seeds) if len(seeds)>1 else None)
(AUDIT/'summary.json').write_text(json.dumps(summary, indent=2, sort_keys=True)+'\n')
for row in results:
    print(row['name'], 'exit', row['test_exit_code'], 'rank delta', row['rank_delta'])
print('SEED RANGE', summary['seed_range'])
