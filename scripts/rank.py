"""Transparent rank calculator; all attempts set the scale, none are excluded.

Only experiments.*.results is ranked. Missing/nonfinite/out-of-range numbers
and any recorded failure receive worst values in ALL experiments. Auxiliary
status is used only to disqualify, never to turn bad numbers into success.
"""
import argparse
import json
import math
import statistics
from pathlib import Path

WORST=dict(chamfer_l1=.2,chamfer_l2=.2**2,fscore=0.,precision=0.,recall=0.,hausdorff=.2,normal_consistency=0.,normal_angle=90.,surface_thickness=.02)

def calculate(reference,payloads):
    exps=reference['experiments']
    entries={}
    for payload in payloads:
        names={n for e in payload['experiments'].values() for n in e['results']}
        for name in names:
            rows={e:payload['experiments'].get(e,{}).get('results',{}).get(name,{}) for e in exps}
            failed=any(payload.get('status',{}).get(e,{}).get(name,{}).get('failed',False) for e in exps)
            for e,body in exps.items():
                for m in body['metrics']:
                    v=rows[e].get(m)
                    limit=WORST[m] or 1.
                    if not isinstance(v,(float,int)) or not math.isfinite(v) or not 0 <= v <= limit:
                        failed=True
            entries[name]=dict(payload=payload,values={e:dict(WORST) if failed else rows[e] for e in exps},failed=failed)
    spread={}
    for e,body in exps.items():
        for m in body['metrics']:
            vals=[d['values'][e][m] for d in entries.values()]
            # No variance means this metric cannot distinguish this attempt pool.
            spread[e,m]=statistics.pstdev(vals) if len(vals)>1 else 0.
    results={}
    for name,d in entries.items():
        total=0.;variance=0.;byexp={}
        for e,body in exps.items():
            ref=body['results'][reference.get('_reference_method','mash')]
            def value(row):
                return sum(abs(spec['coefficient'])*(1 if spec['higher_is_better'] else -1)*row[m]/spread[e,m]
                           for m,spec in body['metrics'].items() if spread[e,m]>0.)
            delta=body['weight']*(value(d['values'][e])-value(ref))
            se=None
            if not d['failed']:
                own={r['id']:r for r in d['payload'].get('per_case',{}).get(e,{}).get(name,[])}
                rr=next((p.get('per_case',{}).get(e,{}).get(reference.get('_reference_method','mash'),[]) for p in payloads if reference.get('_reference_method','mash') in p.get('per_case',{}).get(e,{})),[])
                diffs=[value(own[r['id']])-value(r) for r in rr if r['id'] in own]
                if len(diffs)>1:
                    se=body['weight']*statistics.stdev(diffs)/math.sqrt(len(diffs))
                    variance+=se*se
            total+=delta
            byexp[e]=dict(rank=delta,paired_se=se,metrics=d['values'][e])
        results[name]=dict(rank=total,paired_se=math.sqrt(variance),failed=d['failed'],experiments=byexp)
    return dict(entries=results,spreads={f'{e}:{m}':v for (e,m),v in spread.items()},normalization='population SD across every ranked attempt, including failures and copied input')

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('scores',nargs='*',default=['scoring/scores_test.json'])
    a.add_argument('--reference',default='scoring/reference.json')
    a.add_argument('--output')
    args=a.parse_args()
    out=calculate(json.loads(Path(args.reference).read_text()),[json.loads(Path(p).read_text()) for p in args.scores])
    for n,d in sorted(out['entries'].items(),key=lambda p:-p[1]['rank']):
        print(f"{n:28s} {d['rank']:+.7f} paired_SE={d['paired_se']:.7f} failed={d['failed']}")
    if args.output: Path(args.output).write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__': main()
