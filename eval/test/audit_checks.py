"""Test-owned lightweight correctness checks, run in the bundled compute job.

No reconstruction imports. Generator seeds and any regenerated held-out
answers remain within eval/test, like the production evaluator.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
import fpsample
from eval.test import metrics as M
from eval.test import shapes
from eval.test.sandbox import restrict_method_fs


def check():
    # Check exact farthest-point property instead of trusting a sampler label.
    x=np.random.default_rng(17).normal(size=(512,3)).astype(np.float32)
    ids=fpsample.bucket_fps_kdline_sampling(x,64,h=3,start_idx=0)
    d=np.full(len(x),np.inf)
    for index,i in enumerate(ids):
        if index:
            assert d[i] >= d.max()-1e-5, 'sampler is not FPS'
        d=np.minimum(d, np.sum((x-x[i])**2,axis=1))
    # Train/test are deliberately independent implementations of one measurement.
    for e in shapes.EXPERIMENTS:
        case=shapes.build_cases(e,n_cases=1)[0]
        t=M.prepare_target(case['target'])
        a=M.case_metrics(case['input'],t)
        pts=M.canonicalize_prediction(case['target'])
        repeated=M.canonicalize_prediction(np.concatenate([pts,pts[::-1]]))
        assert np.array_equal(pts,repeated)
    # Exercise the real child boundary with imports, output writes and denied reads.
    probe='''from pathlib import Path
from importlib.util import find_spec
import numpy, scipy, torch, fpsample
for module in ['method.mash', 'baseline.disk_splat', 'baseline.input_points', 'data.procedural_shapes', 'scripts.hardening.final_commands']:
 assert find_spec(module) is not None, 'cannot discover package: '+module
for target in ['eval/test/shapes.py', 'scoring/reference.json', '.git/config']:
 try:
  Path(target).read_bytes()
 except PermissionError:
  continue
 raise RuntimeError('hidden file readable: '+target)
Path('outputs/.sandbox_probe').write_text('ok')
print('sandbox import/write/read probe passed')
'''
    Path('outputs').mkdir(exist_ok=True)
    subprocess.run([sys.executable,'-c',probe],preexec_fn=restrict_method_fs,check=True)
    Path('outputs/.sandbox_probe').unlink()
    # Invalid cases cannot be omitted: loader failure -> global prefilled metrics.
    with tempfile.TemporaryDirectory(dir='outputs') as d:
        p=Path(d)/'bad.npy'
        for x in [np.zeros((0,3)),np.full((3,3),np.nan),np.zeros((100,3))]:
            np.save(p,x)
            try: M.load_prediction(p)
            except M.InvalidPrediction: pass
            else: raise AssertionError('accepted invalid or duplicate prediction')
    return dict(fps_exact_property=True,duplicate_canonicalization=True,sandbox=True,invalid_predictions=True)
