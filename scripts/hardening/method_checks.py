"""Small algebra/serialization checks, run only in the compute container."""
import numpy as np
import torch
import tempfile
from pathlib import Path
from method.mash import MashConfig, MashModel, sample_array


def check():
    cfg = MashConfig(anchors=1, dirs=32, boundary_dirs=8, sample_dirs=64)
    points = torch.tensor([[x, y, 0.] for x in [-.1, 0., .1] for y in [-.1, 0., .1]])
    model = MashModel(points, cfg, torch.tensor([4]))
    raw, _ = model.interior()
    assert float(raw[:, 2].detach().abs().max()) < 1e-6, 'initial inverse surface is not planar'
    raw.square().sum().backward()
    assert float(model.mask.grad.abs().sum()) > 0., 'mask sampling lost its derivative'
    with torch.no_grad():
        # Authors' ReLU can collapse several distinct rays to one point. The
        # exported set must preserve all distinct coordinates and only those.
        model.coeff.zero_()
        model.coeff[:, 0] = -1.
        raw = model.dense_samples(cfg.sample_dirs, cfg.max_output_points, 7).numpy()
        exported = sample_array(model, cfg, 7)
    assert len(raw) > 1 and len(exported) == 1
    assert np.array_equal(np.unique(raw, axis=0), np.unique(exported, axis=0))
    # An interrupted checkpoint must never be mistaken for a complete fit.
    from scripts.hardening import final_commands as C
    original=C.CACHE
    with tempfile.TemporaryDirectory(dir='outputs') as d:
        try:
            C.CACHE=Path(d)
            x=np.zeros((3,3),dtype=np.float32)
            p=np.eye(3,dtype=np.float32)
            for step in ['5','100','final']: C.save_array(C.path_for(x,step),p)
            assert np.array_equal(C.cached_fit(x,['5','100','final']),p)
            C.path_for(x,'final').write_bytes(b'\x93NUMPY')
            assert C.cached_fit(x,['5','100','final']) is None
            assert C.cached_fit(x+1,['5','100','final']) is None
        finally:
            C.CACHE=original
    return dict(initial_plane=True, mask_gradient=True, collapsed_ray_serialization=True,
                interrupted_fit_rejected=True, cache_binds_inputs=True)
