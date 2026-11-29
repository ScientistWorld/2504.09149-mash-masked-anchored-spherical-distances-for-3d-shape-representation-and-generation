"""Small algebra/serialization checks, run only in the compute container."""
import numpy as np
import torch
import tempfile
from pathlib import Path
from method.mash import MashConfig, MashModel, sample_array, export_surface, rotvec_to_matrix
from method.mash import orient_mm, blend_normals, iso_surface_points


def _fib(n):
    j = np.arange(n) + 0.5
    z = 1 - 2 * j / n
    r = np.sqrt(1 - z * z)
    a = np.pi * (1 + 5 ** 0.5) * j
    return np.stack([r * np.cos(a), r * np.sin(a), z], 1)


def check_mm_extraction():
    """Orientation and iso-surfacing on analytic surfaces with half the patches flipped."""
    rng = np.random.default_rng(0)
    out = {}
    for name in ['sphere', 'torus']:
        if name == 'sphere':
            P = _fib(20000) * 0.8
            N = P / np.linalg.norm(P, axis=1, keepdims=True)
            dist = lambda q: np.abs(np.linalg.norm(q, axis=1) - 0.8)
        else:
            u, v = rng.uniform(0, 2 * np.pi, (2, 40000))
            R, r = 0.6, 0.2
            P = np.stack([(R + r * np.cos(v)) * np.cos(u), (R + r * np.cos(v)) * np.sin(u), r * np.sin(v)], 1)
            N = np.stack([np.cos(v) * np.cos(u), np.cos(v) * np.sin(u), np.sin(v)], 1)
            dist = lambda q: np.abs(np.hypot(np.hypot(q[:, 0], q[:, 1]) - R, q[:, 2]) - r)
        centres = P[rng.choice(len(P), 120, replace=False)]
        ids = np.argmin(((P[:, None, :] - centres[None]) ** 2).sum(-1), axis=1)
        flip = rng.random(120) < 0.5
        Nf = N * np.where(flip[ids], -1.0, 1.0)[:, None]
        from scipy.spatial import cKDTree
        spacing = cKDTree(P).query(P, k=7)[0][:, 1:].mean(1)
        # Start from everything flipped the wrong way for the second shape: the
        # indicator condition must still recover the outward orientation.
        if name == 'torus':
            Nf = -Nf
        sign = orient_mm(P, Nf, ids, 120, spacing, 'cuda' if torch.cuda.is_available() else 'cpu')
        No = Nf * sign[ids][:, None]
        outward = float(((No * N).sum(1) > 0).mean())
        assert outward > 0.999, f'{name}: orientation recovered only {outward:.3f}'
        No = blend_normals(P, No, rng.random(len(P)), 16)
        T = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device='cuda' if torch.cuda.is_available() else 'cpu')
        pts, iso = iso_surface_points(T(P), T(No * (0.75 * spacing ** 2)[:, None]), T(spacing), 0.008, 4, 4)
        err = dist(pts.cpu().numpy().astype(np.float64))
        assert len(pts) > 1000 and float(np.percentile(err, 99)) < 0.008, (name, len(pts), float(np.percentile(err, 99)))
        out[name] = dict(points=int(len(pts)), iso=iso, p99_error=float(np.percentile(err, 99)), outward=outward)
    return out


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
        fib = export_surface(model, cfg, 7, mode='fibonacci')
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
    # An interrupted parameter snapshot must never be mistaken for a complete fit.
    from scripts.hardening import audit_commands as C
    with tempfile.TemporaryDirectory(dir='outputs') as d:
        x = np.zeros((3, 3), dtype=np.float32)
        state = {k: np.ones((2, 3), np.float32) for k in MashModel.STATE_KEYS}
        path = Path(d) / 'state.npz'
        C._atomic(path, lambda f: np.savez(f, **state))
        assert all(np.array_equal(C.load_state(path)[k], state[k]) for k in state)
        path.write_bytes(path.read_bytes()[:40])
        assert C.load_state(path) is None
        assert C.key(x) != C.key(x + 1)
        rebuilt = MashModel.from_state(model.state_arrays(), cfg, 'cpu')
        assert all(np.array_equal(rebuilt.state_arrays()[k], model.state_arrays()[k]) for k in MashModel.STATE_KEYS)
    return dict(initial_plane=True, mask_gradient=True, dense_export_finite=True,
                reference_export_unchanged=True, collapsed_ray_serialization=True,
                interrupted_fit_rejected=True, cache_binds_inputs=True)
