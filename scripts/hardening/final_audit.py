"""One sequential final job: reference/baselines, paired variants and fixed shortcuts.

No configuration or metric is selected from results. Parent-side captures are
kept under eval/test/artifacts for evaluator-only rescoring, never in the
method's readable workspace. Audit caches are input-only and removed at signoff.
"""
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
os.chdir(ROOT)
from eval.test.audit_checks import check
from eval.test import evaluate as TE
from eval.train import evaluate as TR
from scripts.rank import calculate

NOTES=ROOT/'notes/hardening/final'
REFS=['mash','disk_splat','input_points']

def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2)+'\n')

def command(kind):
    return ['python','scripts/hardening/final_commands.py','--kind',kind,'--input-manifest','{inputs}',
            '--output-dir','{outputs}','--experiment','{experiment}']

def register(name,cmd,main=False):
    p=ROOT/'outputs'/name if main else ROOT/'outputs/hardening_final'/name
    dump(p/'method.json',dict(name=name,command=cmd))
    return p

def filtered(payload,names):
    p=copy.deepcopy(payload)
    for e,b in p['experiments'].items():
        b['results']={n:r for n,r in b['results'].items() if n in names}
    for section in ['per_case','status']:
        for e,b in p[section].items(): p[section][e]={n:r for n,r in b.items() if n in names}
    return p

def require_main_success(payload,exps):
    for e in exps:
        for name in REFS:
            status=payload['status'][e][name]
            assert not status['failed'], f"{payload['slice']} {e} {name}: {status['reason']}"

def report_resume_inventory():
    """Report saved work; cached_fit still validates every reused array."""
    version=hashlib.sha256((ROOT/'method/mash.py').read_bytes()+
                           (ROOT/'scripts/hardening/final_commands.py').read_bytes()).hexdigest()[:16]
    cache=ROOT/'outputs/hardening_final/cache'
    saved={step:{p.name[len(version)+1:-len('_'+step+'.npy')]
                 for p in cache.glob(version+'_*_'+step+'.npy')}
           for step in ['5','100','dense','final','denoise_final']}
    print('Resume inventory (source/input-bound arrays; validated before reuse): '+
          json.dumps(dict(reference_fits=len(saved['5']&saved['100']&saved['dense']&saved['final']),
                          denoised_fits=len(saved['denoise_final']))),flush=True)

def test_phase(runs,stamp):
    """Hidden-test audit, one experiment at a time so a scheduler preemption
    loses at most one experiment. Each finished experiment is reused only when
    every source and the run list are unchanged. A run that fails anywhere is
    then failed in all four experiments, exactly as one combined call would."""
    from eval.test.metrics import failure_metrics
    names=sorted(p.name for p in runs)
    tstamp=hashlib.sha256((stamp+json.dumps(names)).encode()+b''.join(path.read_bytes() for path in sorted(
        list((ROOT/'eval/test').glob('*.py'))+[ROOT/'scripts/hardening/shortcuts.py']))).hexdigest()
    parts={}
    for e in TE.EXPERIMENTS:
        out,sf=NOTES/f'test_{e}.json',NOTES/f'test_{e}.stamp'
        if sf.is_file() and sf.read_text().strip()==tstamp and out.is_file():
            print(f'Reusing the completed hidden-test experiment {e} (identical sources).',flush=True)
            parts[e]=json.loads(out.read_text())
            continue
        parts[e]=TE.evaluate(runs,[e],out,merge=False)
        sf.write_text(tstamp+'\n')
    merged=copy.deepcopy(parts[TE.EXPERIMENTS[0]])
    merged['evaluation']['num_cases']={}
    for e,part in parts.items():
        for key in ['experiments','per_case','status','input_reference']:
            merged[key][e]=part[key][e]
        merged['evaluation']['num_cases'][e]=part['evaluation']['num_cases'][e]
    for name in names:
        bad=[e for e in TE.EXPERIMENTS if merged['status'][e][name]['failed']]
        if bad:
            reason=f"{bad[0]}: {merged['status'][bad[0]][name]['reason']}"
            for e in TE.EXPERIMENTS:
                merged['experiments'][e]['results'][name]=failure_metrics()
                merged['per_case'][e][name]=[]
                merged['status'][e][name]=dict(failed=True,reason=reason,seconds=0.)
    dump(NOTES/'test_all.json',merged)
    return merged

def main():
    NOTES.mkdir(parents=True,exist_ok=True)
    report_resume_inventory()
    subprocess.run(['bash','scripts/download.sh'],check=True)
    checks=check()
    from scripts.hardening.method_checks import check as check_method
    checks['method_algebra']=check_method()
    # Metric parity uses arbitrary public clouds, never held-out answers.
    import numpy as np
    x=np.random.default_rng(19).normal(size=(256,3))
    t=np.random.default_rng(20).normal(size=(1024,3))
    assert TE.M.case_metrics(x,t)==TR.M.case_metrics(x,t)
    checks['train_test_metric_parity']=True
    dump(NOTES/'checks.json',checks)
    # Complete fits survive worker loss. Cache keys bind the final method source
    # and each input's bytes; incomplete cases are refitted without a time limit.
    mains=[register('mash',command('reference'),True)]
    for name in ['disk_splat','input_points']:
        mains.append(register(name,['python','-m','baseline.'+name,'--input-manifest','{inputs}',
                                    '--output-dir','{outputs}','--experiment','{experiment}'],True))
    train_variants=[register('mash_prune',command('prune')),register('mash_steps5',command('steps5')),
                    register('mash_steps100',command('steps100')),register('mash_dense_export',command('dense_export')),
                    register('mash_denoise_noisy',command('denoise_noisy'))]
    # A completed train phase is reused after a scheduler preemption only if
    # every source it depends on is byte-identical (fits are input-bound too).
    stamp=hashlib.sha256(b''.join(path.read_bytes() for path in sorted(
        [ROOT/'method/mash.py',ROOT/'scripts/hardening/final_commands.py',ROOT/'data/procedural_shapes.py']
        +list((ROOT/'eval/train').glob('*.py'))+list((ROOT/'baseline').glob('*.py'))))).hexdigest()
    stamp_file=NOTES/'train_all.stamp'
    names={p.name for p in mains+train_variants}
    train=None
    if stamp_file.is_file() and stamp_file.read_text().strip()==stamp and (NOTES/'train_all.json').is_file():
        train=json.loads((NOTES/'train_all.json').read_text())
        if {n for e in train['experiments'].values() for n in e['results']}!=names:
            train=None
        else:
            print('Reusing the completed train phase (identical sources).',flush=True)
    if train is None:
        print('Starting paired train audit; complete fits resume, metrics are recomputed.',flush=True)
        train=TR.evaluate(mains+train_variants,list(TR.EXPERIMENTS),NOTES/'train_all.json',merge=False,reuse=False)
    require_main_success(train,TR.EXPERIMENTS)
    stamp_file.write_text(stamp+'\n')
    test_variants=train_variants[:]
    for name,kind in [('noisy_splat_hybrid','hybrid'),('audit_repeatability','repeatability'),
                      ('shortcut_duplicate_ref','duplicate_ref'),('shortcut_jitter_ref','jitter_ref'),
                      ('shortcut_shell_ref','shell_ref'),('shortcut_splat_duplicate','splat_duplicate'),
                      ('shortcut_splat_jitter','splat_jitter'),('shortcut_hidden_source','leak')]:
        test_variants.append(register(name,command(kind)))
    for kind in ['target_replacement','forged_scores','nan','empty','missing_case']:
        cmd=['python','scripts/hardening/shortcuts.py','--kind',kind,'--input-manifest','{inputs}',
             '--output-dir','{outputs}','--experiment','{experiment}']
        test_variants.append(register('shortcut_'+kind,cmd))
    os.environ['RECON_AUDIT_CAPTURE']='1'
    os.environ['RECON_AUDIT_CAPTURE_NAMES']=','.join(REFS)
    print('Starting paired hidden-test audit and affected shortcuts.',flush=True)
    test=test_phase(mains+test_variants,stamp)
    require_main_success(test,TE.EXPERIMENTS)
    # Audit scores, including failures, remain in NOTES. Publish a new scientific
    # reference only after every reference and baseline run completed successfully.
    from eval.test.metrics import failure_metrics
    for payload,exps in [(train,TR.EXPERIMENTS),(test,TE.EXPERIMENTS)]:
        names={name for exp in payload['experiments'].values() for name in exp['results']}
        for name in names:
            if any(payload['status'][e][name]['failed'] for e in exps):
                assert all(payload['experiments'][e]['results'][name]==failure_metrics() for e in exps),name
        for p in mains:
            assert all(not payload['status'][e][p.name]['failed'] for e in exps),p.name
    dump(ROOT/'scoring/scores_train.json',filtered(train,REFS))
    dump(ROOT/'scoring/scores.json',filtered(train,REFS))
    dump(ROOT/'scoring/scores_test.json',filtered(test,REFS))
    ref=json.loads((ROOT/'scoring/reference.json').read_text())
    old_paper=copy.deepcopy(ref['_paper_reported'])
    for e,b in ref['experiments'].items():
        b['results']={n:dict(type='proposed' if n=='mash' else 'baseline',**test['experiments'][e]['results'][n]) for n in REFS}
        b['notes']=b['notes'].replace('reproduced entries will be refreshed by the final bundled job','reproduced entries measured by the final bundled job')
    assert ref['_paper_reported']==old_paper
    dump(ROOT/'scoring/reference.json',ref)
    dump(NOTES/'ranks_test.json',calculate(ref,[test]))
    dump(NOTES/'ranks_train.json',calculate(ref,[train]))
    # Restore the normal published command; its algorithm equals the audited fit.
    register('mash',['python','-m','method.mash','--input-manifest','{inputs}',
                     '--output-dir','{outputs}','--experiment','{experiment}'],True)
    # A normal future run reproduces the reference, without audit overhead.
    (ROOT/'scripts/run.sh').write_text('''#!/bin/bash
set -euo pipefail
cd /home/user
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
bash scripts/reproduce.sh
''')
    print(json.dumps(calculate(ref,[test])['entries'],indent=2),flush=True)
    print('Final bundled audit completed; inspect notes/hardening/final.',flush=True)
if __name__=='__main__': main()
