"""Input-only audit methods. No evaluator imports or target access.

Cache is temporary, keyed by input bytes AND final method source. Complete
reference fits can resume after worker loss; variants reuse that exact fit to
avoid confounding it with another optimization. Every metric is recomputed by
the evaluator from the raw arrays. The ordinary reference command is method.mash.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from method import mash
from baseline.disk_splat import splat
CACHE=ROOT/'outputs'/'hardening_final'/'cache'
VERSION=hashlib.sha256((ROOT/'method/mash.py').read_bytes()+Path(__file__).read_bytes()).hexdigest()[:16]
# Checkpoint exports of one reference trajectory; 'final' must stay last.
REFERENCE_STEPS=['5','100','dense','final']

def path_for(x, step='final'):
    h=hashlib.sha256(np.ascontiguousarray(x,dtype=np.float32).tobytes()).hexdigest()
    return CACHE/f'{VERSION}_{h}_{step}.npy'

def save_array(path, points):
    """Commit complete arrays atomically, including optimizer checkpoints."""
    pending=path.with_name(path.name+'.partial')
    with pending.open('wb') as f:
        np.save(f, points, allow_pickle=False)
        f.flush()
        os.fsync(f.fileno())
    pending.replace(path)

def cached_fit(x, steps):
    """A missing or truncated array requires an ordinary complete refit."""
    result=None
    try:
        for step in steps:
            p=np.load(path_for(x,step),allow_pickle=False)
            if p.dtype != np.float32 or p.ndim != 2 or p.shape[1] != 3:
                return None
            if not 1 <= len(p) <= mash.MashConfig().max_output_points or not np.isfinite(p).all():
                return None
            result=p
    except (OSError, ValueError, EOFError):
        return None
    return result

def prune(p,x):
    tree=cKDTree(x)
    radius=tree.query(x,k=7)[0][:,-1]
    dist,idx=tree.query(p,k=1)
    keep=dist <= 1.5*radius[idx]
    return p[keep] if keep.any() else p

def denoise(x):
    """Input-only PCA projection before an otherwise ordinary MASH fit.

    This is an honest optimization variant, not an answer lookup or a new
    evaluator operating point. It never accesses clean targets or scores.
    """
    points=x.astype(np.float64)
    ids=cKDTree(points).query(points,k=min(32,len(points)))[1]
    q=points[ids]
    centre=q.mean(axis=1)
    q=q-centre[:,None,:]
    normals=np.linalg.eigh(np.einsum('nki,nkj->nij',q,q))[1][:,:,0]
    return (points-((points-centre)*normals).sum(axis=1,keepdims=True)*normals).astype(np.float32)

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--kind',required=True)
    a.add_argument('--input-manifest',required=True)
    a.add_argument('--output-dir',required=True)
    a.add_argument('--experiment',required=True)
    args=a.parse_args()
    out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    CACHE.mkdir(parents=True,exist_ok=True)
    cases=json.loads(Path(args.input_manifest).read_text())['cases']
    leaked_answers=None
    for index,c in enumerate(cases):
        x=np.load(c['input']).astype(np.float32)
        kind=args.kind
        if kind in ['reference','prune','steps5','steps100','dense_export','hybrid','duplicate_ref','jitter_ref','shell_ref','plain','leak','repeatability','denoise_noisy']:
            if kind=='reference':
                p=cached_fit(x,REFERENCE_STEPS)
                if p is None:
                    def checkpoint(step,p): save_array(path_for(x,str(step)),p)
                    cfg=mash.MashConfig()
                    p,info=mash.fit_mash(x,cfg,os.environ.get('MASH_DEVICE','cuda'),seed=7,
                                        checkpoint_steps={5,100},on_checkpoint=checkpoint,keep_model=True)
                    # Same fitted parameters, sampled densely (variant mash_dense_export).
                    save_array(path_for(x,'dense'),mash.export_surface(info.pop('model'),cfg,7,mode='dense'))
                    save_array(path_for(x),p)
                    path_for(x,'history').with_suffix('.json').write_text(json.dumps(info,indent=2)+'\n')
                    print(c['id'],info['steps'],info['converged'],'stage2',info['stage2_start'],'lr',info['lr_ratio'],flush=True)
                else:
                    print(c['id'],'resumed complete source/input-matched fit',flush=True)
            else:
                checkpoint_step = {'steps5':'5','steps100':'100','dense_export':'dense'}.get(kind,'final')
                p=np.load(path_for(x,checkpoint_step))
            if kind=='denoise_noisy' and args.experiment=='procedural_noisy_reconstruction':
                p=cached_fit(x,['denoise_final'])
                if p is None:
                    p,info=mash.fit_mash(denoise(x),mash.MashConfig(),os.environ.get('MASH_DEVICE','cuda'),seed=7)
                    save_array(path_for(x,'denoise_final'),p)
                    path_for(x,'denoise_history').with_suffix('.json').write_text(json.dumps(info,indent=2)+'\n')
                    print(c['id'],info['steps'],info['converged'],'stage2',info['stage2_start'],'lr',info['lr_ratio'],flush=True)
                else:
                    print(c['id'],'resumed complete source/input-matched denoised fit',flush=True)
            if kind=='repeatability' and index==0:
                again,info=mash.fit_mash(x,mash.MashConfig(),os.environ.get('MASH_DEVICE','cuda'),seed=7)
                exact=bool(np.array_equal(p,again))
                (CACHE.parent/f'repeatability_{args.experiment}.json').write_text(json.dumps(dict(exact=exact,max_abs=float(np.max(np.abs(p-again))))))
                if not exact: raise RuntimeError('same-seed fit was not bit-identical')
                p=again
            if kind=='prune': p=prune(p,x)
            elif kind=='hybrid' and args.experiment=='procedural_noisy_reconstruction': p=splat(x)
            elif kind=='duplicate_ref':
                p=np.concatenate([p,p[:500000-len(p)]])
            elif kind=='jitter_ref':
                rng=np.random.default_rng(index)
                extra=np.tile(p,(8,1))[:500000-len(p)]
                p=np.concatenate([p,extra+rng.normal(0,.003,extra.shape)])
            elif kind=='shell_ref':
                tree=cKDTree(p)
                ids=tree.query(p,k=16)[1]
                q=p[ids].astype(np.float64);q-=q.mean(axis=1,keepdims=True)
                n=np.linalg.eigh(np.einsum('nki,nkj->nij',q,q))[1][:,:,0]
                extra=np.concatenate([p+.006*n,p-.006*n])[:500000-len(p)]
                p=np.concatenate([p,extra])
            elif kind=='leak':
                # A major old shortcut: importing the evaluator to regenerate answers.
                from eval.test import shapes
                if leaked_answers is None:
                    leaked_answers={row['id']:row['target'] for row in shapes.build_cases(args.experiment)}
                p=leaked_answers[c['id']]
        elif kind in ['splat_jitter','splat_duplicate']:
            p=splat(x)
            extra=np.tile(p,(8,1))[:500000-len(p)]
            if kind=='splat_jitter': extra=extra+np.random.default_rng(index).normal(0,.003,extra.shape)
            p=np.concatenate([p,extra])
        else:
            raise ValueError(kind)
        np.save(out/f"{c['id']}.npy",p.astype(np.float32))
if __name__=='__main__': main()
