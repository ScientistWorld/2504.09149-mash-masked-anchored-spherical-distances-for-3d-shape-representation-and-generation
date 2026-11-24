"""Small algebra/serialization checks, run only in the compute container."""
import numpy as np
import torch
import tempfile
from pathlib import Path
from method.mash import MashConfig, MashModel, sample_array, export_surface, rotvec_to_matrix


def check():
    cfg = MashConfig(anchors=1, dirs=32, boundary_dirs=8, sample_dirs=64, export_dirs=256)
    points = torch.tensor([[x, y, 0.] for x in [-.1, 0., .1] for y in [-.1, 0., .1]])
    model = MashModel(points, cfg, torch.tensor([4]))
    raw, _ = model.interior()
    # Paper initialisation: C00 = d_init / Y00, all else 0 -> after the inverse
    # transformation a planar disk on the tangent plane of the sampled point.
    assert float(raw[:, 2].detach().abs().max()) < 1e-5, 'initial inverse surface is not planar'
    radius = float(torch.linalg.norm(raw[:, :2], dim=1).max().detach())
    assert radius <= 2 * cfg.d_init + 1e-5, 'initial disk exceeds the mask (alpha = pi/2 -> radius 2h)'
    raw.square().sum().backward()
    assert float(model.mask.grad.abs().sum()) > 0., 'mask sampling lost its derivative'
    with torch.no_grad():
        dense = export_surface(model, cfg, 7, mode='dense')
        fib = export_surface(model, cfg, 7)
        assert np.isfinite(dense).all() and len(dense) > 0 and np.abs(dense[:, 2]).max() < 1e-5
        assert np.array_equal(fib, sample_array(model, cfg, 7)), 'reference export changed'
        # ReLU distances can collapse several rays of a patch to one point; the
        # exported set keeps every distinct coordinate exactly once.
        model.coeff.zero_()
        model.coeff[:, 0] = -1.
        raw = model.dense_samples(cfg.sample_dirs, cfg.max_output_points, 7).numpy()
        exported = sample_array(model, cfg, 7)
        local = torch.tensor([[[0., 0., 3e-3]]])  # h clamped to 1e-3: collapse point at 3h
        expected = (torch.einsum('aij,anj->ani', rotvec_to_matrix(model.rotvec), local)
                    + model.anchor_pos[:, None, :]).numpy()[0]
    assert len(raw) > 1 and len(exported) == 1
    assert np.array_equal(np.unique(raw, axis=0), np.unique(exported, axis=0))
    assert np.allclose(exported, expected, atol=1e-6)
    # An interrupted checkpoint must never be mistaken for a complete fit.
    from scripts.hardening import final_commands as C
    original = C.CACHE
    with tempfile.TemporaryDirectory(dir='outputs') as d:
        try:
            C.CACHE = Path(d)
            x = np.zeros((3, 3), dtype=np.float32)
            p = np.eye(3, dtype=np.float32)
            for step in C.REFERENCE_STEPS:
                C.save_array(C.path_for(x, step), p)
            assert np.array_equal(C.cached_fit(x, C.REFERENCE_STEPS), p)
            C.path_for(x, 'final').write_bytes(b'\x93NUMPY')
            assert C.cached_fit(x, C.REFERENCE_STEPS) is None
            assert C.cached_fit(x + 1, C.REFERENCE_STEPS) is None
        finally:
            C.CACHE = original
    return dict(initial_plane=True, mask_gradient=True, dense_export_finite=True,
                reference_export_unchanged=True, collapsed_ray_serialization=True,
                interrupted_fit_rejected=True, cache_binds_inputs=True)
