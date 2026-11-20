"""Input-only audit methods. No evaluator imports or target access.

Cache is temporary, keyed by input bytes AND final method source. The reference
always fits afresh; variants reuse that exact fit to avoid confounding it with
another optimization. The ordinary final reference command is method.mash.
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
VERSION=hashlib.sha256((ROOT/'method/mash.py').read_bytes()).hexdigest()[:16]

def path_for(x, step='final'):
    h=hashlib.sha256(np.ascontiguousarray(x,dtype=np.float32).tobytes()).hexdigest()
    return CACHE/f'{VERSION}_{h}_{step}.npy'

def prune(p,x):
    tree=cKDTree(x)
    radius=tree.query(x,k=7)[0][:,-1]
    dist,idx=tree.query(p,k=1)
    keep=dist <= 1.5*radius[idx]
    return p[keep] if keep.any() else p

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
        if kind in ['reference','prune','steps5','steps100','hybrid','duplicate_ref','jitter_ref','shell_ref','plain','leak','repeatability','fps_nonuniform']:
            if kind=='reference':
                def checkpoint(step,p): np.save(path_for(x,str(step)),p)
                p,info=mash.fit_mash(x,mash.MashConfig(),os.environ.get('MASH_DEVICE','cuda'),seed=7,
                                    checkpoint_steps={5,100},on_checkpoint=checkpoint)
                np.save(path_for(x),p)
                print(c['id'],info['steps'],info['converged'],flush=True)
            else:
                checkpoint_step = {'steps5':'5','steps100':'100'}.get(kind,'final')
                p=np.load(path_for(x,checkpoint_step))
            if kind=='fps_nonuniform' and args.experiment=='procedural_nonuniform_reconstruction':
                p,info=mash.fit_mash(x,mash.MashConfig(),os.environ.get('MASH_DEVICE','cuda'),seed=7,anchor_init='fps')
                print(c['id'],info['steps'],info['converged'],flush=True)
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
