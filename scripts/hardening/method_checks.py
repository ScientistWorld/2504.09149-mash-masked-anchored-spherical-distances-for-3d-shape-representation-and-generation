"""Small algebra/serialization checks, run only in the compute container."""
import numpy as np
import torch
import tempfile
from pathlib import Path
from method.mash import MashConfig, MashModel, sample_array, rotvec_to_matrix, _dist, fit_mash, Y00


def check():
    cfg = MashConfig(anchors=1, dirs=32, boundary_dirs=8, sample_dirs=64)
    points = torch.tensor([[x, y, 0.] for x in [-.1, 0., .1] for y in [-.1, 0., .1]])
    model = MashModel(points, cfg, torch.tensor([4]))
    raw, _ = model.interior()
    assert float(raw[:, 2].detach().abs().max()) < 1e-6, 'initial inverse surface is not planar'
    assert float(torch.linalg.norm(raw[:, :2], dim=1).max().detach()) < 2e-4, 'initial patch offset exceeds author setting'
    assert cfg.d_init == 1e-4 and cfg.normalize_bbox and cfg.normal_k == 30
    assert {cfg.lr_position, cfg.lr_rotation, cfg.lr_sh, cfg.lr_mask} == {2e-3}
    assert np.isclose(float(_dist(torch.zeros(1, 3), torch.zeros(1, 3))), 1e-3, rtol=1e-6)
    raw.square().sum().backward()
    assert float(model.mask.grad.abs().sum()) > 0., 'mask sampling lost its derivative'
    with torch.no_grad():
        # Authors' ReLU can collapse several distinct rays to one point. The
        # exported set must preserve all distinct coordinates and only those.
        model.coeff.zero_()
        model.coeff[:, 0] = -1.
        raw = model.dense_samples(cfg.sample_dirs, cfg.max_output_points, 7).numpy()
        exported = sample_array(model, cfg, 7)
        local=torch.tensor([[[0., 0., -3.*Y00]]])
        expected=(torch.einsum('aij,anj->ani',rotvec_to_matrix(model.rotvec),local)+model.anchor_pos[:,None,:]).numpy()[0]
    assert len(raw) > 1 and len(exported) == 1
    assert np.array_equal(np.unique(raw, axis=0), np.unique(exported, axis=0))
    assert np.allclose(exported, expected, atol=1e-6), 'inverse transform clips signed C00'
    # At zero optimization steps, undoing the input-only normalization must
    # return a surface in the original frame, not the normalized unit box.
    shifted=points.numpy()*7.+np.array([4.,-9.,2.],dtype=np.float32)
    initial,info=fit_mash(shifted,MashConfig(anchors=2,dirs=32,boundary_dirs=8,sample_dirs=64,max_steps=0),'cpu')
    assert np.isclose(info['input_scale'],.9/1.4)
    assert np.allclose(info['input_translation'],[4.,-9.,2.])
    assert np.abs(initial[:,2]-2.).max() < 1e-5
    assert initial[:,0].min() > 3.29 and initial[:,0].max() < 4.71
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
    return dict(initial_plane=True, mask_gradient=True, author_initialization=True,
                signed_inverse_radius=True, input_frame_roundtrip=True, author_loss_epsilon=True,
                collapsed_ray_serialization=True,
                interrupted_fit_rejected=True, cache_binds_inputs=True)
