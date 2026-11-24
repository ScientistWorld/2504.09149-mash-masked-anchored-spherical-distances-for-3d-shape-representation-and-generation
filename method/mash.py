"""Differentiable MASH fitting (Masked Anchored SpHerical distances), paper settings.

Implements Sec. 3 of the paper for converting an unoriented point cloud Q into
a MASH representation and returns dense samples of the fitted patches.

Representation (Sec. 3.1).  Each of M anchors owns
    A_i = {p_i, v_i, C_i, V_i}
* p_i   anchor position;
* v_i   axis-angle vector of the rotation R_v that turns the local z axis into
        the view direction (Eq. 9-10);
* C_i   spherical-harmonic coefficients of the distance function
        d_C(theta, phi) = sum_{l<=L} sum_m C_l^m Y_l^m(theta, phi) (Eq. 1-2), L = 2;
* V_i   mask {a_0, a_k, b_k}_{k<=K}, K = 3, defining the anisotropic view-cone
        angle alpha(phi) = pi * sigmoid(a_0 + sum_k a_k cos k phi + b_k sin k phi)
        (Eq. 3-5).

Differentiable sampling (Sec. 3.2).  N_dir directions are pre-sampled on the
unit sphere with Fibonacci sampling (Eq. 11-12).  Every iteration each
direction is expressed in mask coordinates omega = theta / alpha(phi) and
only rays with omega in [0, 1] are kept (a non-differentiable filter).  A kept
ray is r(omega, phi) = slerp(z, r_phi, omega), i.e. polar angle
omega * alpha(phi) with omega held fixed, so the samples move with the mask
parameters.  The patch point is p + R_v * IT(d(omega alpha, phi) r) (Eq. 8),
where IT is the anchored inverse transformation about O = -h z with radius
R = 2h, h being the C_0^0 term of the distance (Eq. 13-15).  Mask-boundary
points are the rays with omega = 1.

Losses (Eq. 16-19): fitting L_f (patch samples -> Q), coverage L_c (Q -> patch
samples), boundary continuity L_b (mask-boundary samples of anchor i -> the
mask-boundary samples of all other anchors), L = w_f L_f + w_c L_c + w_b L_b.

Optimisation (Sec. 3.2).  M input points are sampled uniformly and
moved by d_init along their locally estimated (PCA) normal to give the anchor
positions; each anchor looks at its sampled point.  All other parameters are
0 except C_0^0 = d_init / Y_0^0, so after the inverse transformation every
patch starts as a planar disk on the tangent plane of its sampled point.
Stage 1: w_f = 1, w_b = 0, w_c increases linearly from 0.5 to 1.  Once 80% of
the input points are covered, stage 2 increases w_b linearly from 0 to 1, and
the optimisation then continues until the loss converges.

Paper settings: M = 400 anchors, K = 3, L = 2 in all experiments.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from dataclasses import asdict, dataclass, replace  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Callable  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

torch.use_deterministic_algorithms(True)

Y00 = 0.28209479177387814
NN_MAX_ELEMS = 1 << 26  # elements per chunk of a pairwise-distance matrix
LOSS_EPSILON = 1e-6  # authors' Config/constant.py and BaseTrainer.trainStep


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def fibonacci_sphere(n: int, device: torch.device | str) -> tuple[torch.Tensor, torch.Tensor]:
    """Eq. (11)-(12): theta_j = arccos(1 - (2j - 1)/N), phi_j = (1 + sqrt 5) pi (j - 0.5)."""

    j = torch.arange(1, n + 1, dtype=torch.float64)
    theta = torch.arccos(1.0 - (2.0 * j - 1.0) / n)
    phi = torch.remainder((1.0 + math.sqrt(5.0)) * math.pi * (j - 0.5), 2.0 * math.pi)
    return theta.float().to(device), phi.float().to(device)


def real_sh_basis_l2(theta: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
    """Real spherical harmonics Y_l^m for l <= 2 (9 functions, l-major order)."""

    x = torch.sin(theta) * torch.cos(phi)
    y = torch.sin(theta) * torch.sin(phi)
    z = torch.cos(theta)
    return torch.stack(
        [
            torch.full_like(theta, Y00),
            0.4886025119029199 * y,
            0.4886025119029199 * z,
            0.4886025119029199 * x,
            1.0925484305920792 * x * y,
            1.0925484305920792 * y * z,
            0.31539156525252005 * (3.0 * z * z - 1.0),
            1.0925484305920792 * x * z,
            0.5462742152960396 * (x * x - y * y),
        ],
        dim=-1,
    )


def mask_alpha(mask: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
    """Eq. (3): alpha(phi) = pi * sigmoid(a0 + sum_k a_k cos(k phi) + b_k sin(k phi)).

    ``mask`` is (M, 2K + 1) storing a0, a1, b1, ..., aK, bK; ``phi`` is (M, n).
    """

    logits = mask[:, 0:1].expand(-1, phi.shape[-1])
    k_count = (mask.shape[-1] - 1) // 2
    for k in range(1, k_count + 1):
        logits = logits + mask[:, 2 * k - 1 : 2 * k] * torch.cos(k * phi)
        logits = logits + mask[:, 2 * k : 2 * k + 1] * torch.sin(k * phi)
    return math.pi * torch.sigmoid(logits)


def rotvec_to_matrix(rotvec: torch.Tensor) -> torch.Tensor:
    """Eq. (9)-(10): Rodrigues rotation from the axis-angle vector v."""

    theta = torch.sqrt(rotvec.square().sum(dim=-1, keepdim=True) + 1e-16)
    k = rotvec / theta
    kx, ky, kz = k.unbind(-1)
    zeros = torch.zeros_like(kx)
    K = torch.stack([zeros, -kz, ky, kz, zeros, -kx, -ky, kx, zeros], dim=-1).reshape(*rotvec.shape[:-1], 3, 3)
    eye = torch.eye(3, dtype=rotvec.dtype, device=rotvec.device).expand_as(K)
    kk = k[..., :, None] * k[..., None, :]
    ct = torch.cos(theta)[..., None]
    st = torch.sin(theta)[..., None]
    return ct * eye + (1.0 - ct) * kk + st * K


def rotation_vector_from_z(direction: torch.Tensor) -> torch.Tensor:
    """Axis-angle vector rotating +z onto ``direction``."""

    direction = F.normalize(direction, dim=-1)
    z = torch.tensor([0.0, 0.0, 1.0], dtype=direction.dtype, device=direction.device).expand_as(direction)
    axis = torch.cross(z, direction, dim=-1)
    sin_angle = torch.linalg.norm(axis, dim=-1, keepdim=True)
    cos_angle = (z * direction).sum(-1, keepdim=True).clamp(-1.0, 1.0)
    angle = torch.atan2(sin_angle, cos_angle)
    axis = axis / sin_angle.clamp_min(1e-8)
    fallback = torch.tensor([1.0, 0.0, 0.0], dtype=direction.dtype, device=direction.device)
    axis = torch.where(sin_angle > 1e-6, axis, fallback.expand_as(axis))
    return axis * angle


def estimate_normals(points: torch.Tensor, seeds: torch.Tensor, k: int) -> torch.Tensor:
    """Unoriented PCA normals at ``seeds`` from their k nearest input points.

    The sign is chosen to point away from the centroid of the input (anchors
    are placed on the outer side of the surface where that is defined).
    """

    k = min(k, points.shape[0])
    nn = torch.cdist(seeds, points).topk(k, dim=1, largest=False).indices
    neigh = points[nn].double().cpu()
    centred = neigh - neigh.mean(dim=1, keepdim=True)
    cov = centred.transpose(1, 2) @ centred
    _, vecs = torch.linalg.eigh(cov)
    normal = vecs[:, :, 0].float().to(points.device)
    outward = ((seeds - points.mean(dim=0, keepdim=True)) * normal).sum(-1, keepdim=True)
    sign = torch.where(outward < 0, -1.0, 1.0)
    return normal * sign


def farthest_point_indices(points: torch.Tensor, k: int, start: int = 0) -> torch.Tensor:
    """Greedy farthest-point anchor sampling, as in the authors' downSample."""

    idx = torch.zeros(k, dtype=torch.long, device=points.device)
    dist = torch.full((points.shape[0],), float("inf"), device=points.device)
    current = int(start)
    for i in range(k):
        idx[i] = current
        dist = torch.minimum(dist, ((points - points[current]) ** 2).sum(dim=-1))
        current = int(torch.argmax(dist))
    return idx


# ---------------------------------------------------------------------------
# Exact nearest neighbours (chunked; indices without gradient, distances with)
# ---------------------------------------------------------------------------


@torch.no_grad()
def nearest_both(P: torch.Tensor, Q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Nearest Q index for every P row, nearest P index (and distance) for every Q row."""

    n, m = P.shape[0], Q.shape[0]
    chunk = max(1, NN_MAX_ELEMS // max(m, 1))
    idx_pq = torch.empty(n, dtype=torch.long, device=P.device)
    best_d = torch.full((m,), float("inf"), device=P.device)
    best_i = torch.zeros(m, dtype=torch.long, device=P.device)
    for s in range(0, n, chunk):
        d = torch.cdist(P[s : s + chunk], Q)
        idx_pq[s : s + chunk] = d.argmin(dim=1)
        cmin, carg = d.min(dim=0)
        better = cmin < best_d
        best_d = torch.where(better, cmin, best_d)
        best_i = torch.where(better, carg + s, best_i)
    return idx_pq, best_i, best_d


@torch.no_grad()
def nearest_other_anchor(B: torch.Tensor, b_ids: torch.Tensor, T: torch.Tensor, t_ids: torch.Tensor) -> torch.Tensor:
    """For every B row, index of the nearest T row that belongs to a different anchor."""

    n, m = B.shape[0], T.shape[0]
    chunk = max(1, NN_MAX_ELEMS // max(m, 1))
    out = torch.empty(n, dtype=torch.long, device=B.device)
    for s in range(0, n, chunk):
        d = torch.cdist(B[s : s + chunk], T)
        d.masked_fill_(b_ids[s : s + chunk, None] == t_ids[None, :], float("inf"))
        out[s : s + chunk] = d.argmin(dim=1)
    return out


def _dist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.sqrt((a - b).square().sum(dim=-1) + LOSS_EPSILON)


@torch.no_grad()
def mean_nn_spacing(points: torch.Tensor) -> float:
    n = points.shape[0]
    chunk = max(1, NN_MAX_ELEMS // max(n, 1))
    total = 0.0
    for s in range(0, n, chunk):
        d = torch.cdist(points[s : s + chunk], points)
        rows = torch.arange(d.shape[0], device=points.device)
        d[rows, rows + s] = float("inf")
        total += float(d.min(dim=1).values.sum())
    return total / n


# ---------------------------------------------------------------------------
# MASH model
# ---------------------------------------------------------------------------


@dataclass
class MashConfig:
    anchors: int = 400  # M (paper: 400)
    mask_degree: int = 3  # K (paper: 3); SH degree L = 2 (paper) is fixed by the basis
    dirs: int = 512  # pre-sampled Fibonacci directions per anchor used by the losses
    boundary_dirs: int = 64  # mask-boundary samples per anchor (L_b)
    sample_dirs: int = 1024  # pre-sampled directions per anchor for the returned dense samples
    max_output_points: int = 400_000
    # Authors' BaseTrainer.loadGTPoints: normalize the longest bbox side to .9,
    # estimate local normals, and initialize an inverse-plane offset of 1e-4.
    normalize_bbox: bool = True
    d_init: float = 1e-4
    normal_k: int = 30  # Open3D's default KNN normal-estimation neighborhood
    lr_position: float = 0.002
    lr_rotation: float = 0.002
    lr_sh: float = 0.002
    lr_mask: float = 0.002
    lr_warmup_steps: int = 80
    min_lr_ratio: float = 0.5  # authors' lr=2e-3, min_lr=1e-3
    lr_factor: float = 0.8
    coverage_target: float = 0.8  # stage switch: fraction of input points covered
    wc_ramp_steps: int = 200  # w_c: 0.5 -> 1
    wb_ramp_steps: int = 200  # w_b: 0 -> 1 in stage 2
    converge_window: int = 50
    converge_tol: float = 2e-3  # relative loss decrease per window below which the fit has converged
    max_steps: int = 2500
    boundary_to: str = "boundary"  # L_b target set: other anchors' mask-boundary samples (paper Eq. 18)
    stop_on_converge: bool = True  # False: record the convergence step but keep going (diagnostics only)
    # Final value of the stage-2 boundary weight ramp. Paper text: 0 -> 1;
    # authors' released PcdTrainer: boundary_connect_loss_weight_max = 0.1.
    boundary_weight_max: float = 1.0
    # How the fitted patches are sampled for the returned reconstruction.
    #   "fibonacci": sample_dirs Fibonacci rays per anchor (random cap at max_output_points)
    #   "paper_fps": 1000 rays per anchor, keep 80% of all samples by farthest point
    #                sampling (supplement, "Optimization details")
    #   "dense": export_dirs rays per anchor, one sample per export_voxel cell
    export: str = "fibonacci"
    export_dirs: int = 4096
    export_voxel: float = 0.0025  # in the caller's (input) frame


class MashModel(torch.nn.Module):
    def __init__(self, points: torch.Tensor, cfg: MashConfig, anchor_idx: torch.Tensor):
        super().__init__()
        self.cfg = cfg
        device = points.device
        self.M = int(anchor_idx.shape[0])
        theta, phi = fibonacci_sphere(cfg.dirs, device)
        self.register_buffer("theta_pre", theta)
        self.register_buffer("phi_pre", phi)
        boundary_phi = torch.linspace(0.0, 2.0 * math.pi, cfg.boundary_dirs + 1, device=device)[:-1]
        self.register_buffer("boundary_phi", boundary_phi)

        q = points[anchor_idx]
        normals = estimate_normals(points, q, cfg.normal_k)
        anchor_pos = q + cfg.d_init * normals
        rotvec = rotation_vector_from_z(-normals)  # local z looks at the sampled point

        self.anchor_pos = torch.nn.Parameter(anchor_pos)
        self.rotvec = torch.nn.Parameter(rotvec)
        coeff = torch.zeros(self.M, 9, device=device)
        coeff[:, 0] = cfg.d_init / Y00
        self.coeff = torch.nn.Parameter(coeff)
        self.mask = torch.nn.Parameter(torch.zeros(self.M, 2 * cfg.mask_degree + 1, device=device))

    def _patch_points(self, theta: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
        """World-space points of rays (theta, phi), each (M, n), Eq. (1), (8), (13)-(15)."""

        return self._patch_points_subset(slice(0, self.M), theta, phi)

    def _patch_points_subset(self, sub: slice, theta: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
        """``_patch_points`` for the anchors ``sub`` (theta, phi have one row per anchor)."""

        coeff = self.coeff[sub]
        basis = real_sh_basis_l2(theta, phi)
        # Authors' compiled toSHValues uses the positive part of the SH sum.
        # A softplus here changes both the represented surface and gradients.
        dist = F.relu((basis * coeff[:, None, :]).sum(dim=-1))
        sin_t = torch.sin(theta)
        ray = torch.stack([sin_t * torch.cos(phi), sin_t * torch.sin(phi), torch.cos(theta)], dim=-1)
        local = dist[..., None] * ray
        h = coeff[:, 0] * Y00
        zeros = torch.zeros_like(h)
        O = torch.stack([zeros, zeros, -h], dim=-1)[:, None, :]
        R2 = (2.0 * h).square()[:, None, None]
        diff = local - O
        # Preserve the authors' signed inverse radius. A positive lower bound
        # prevents their small-plane initialization and changes the surface.
        denominator = diff.square().sum(dim=-1, keepdim=True).clamp_min(torch.finfo(diff.dtype).tiny)
        fit_local = O + R2 / denominator * diff
        rot = rotvec_to_matrix(self.rotvec[sub])
        return torch.einsum("aij,anj->ani", rot, fit_local) + self.anchor_pos[sub][:, None, :]

    def interior(self, theta_pre: torch.Tensor | None = None, phi_pre: torch.Tensor | None = None):
        theta_pre = self.theta_pre if theta_pre is None else theta_pre
        phi_pre = self.phi_pre if phi_pre is None else phi_pre
        phi = phi_pre.expand(self.M, -1)
        alpha = mask_alpha(self.mask, phi)
        with torch.no_grad():
            omega = theta_pre[None, :] / alpha
            valid = omega <= 1.0
        theta = omega * alpha  # = theta_pre, but differentiable in the mask (omega fixed)
        pts = self._patch_points(theta, phi)
        ids = torch.arange(self.M, device=pts.device)[:, None].expand_as(valid)
        return pts[valid], ids[valid]

    def boundary(self):
        phi = self.boundary_phi.expand(self.M, -1)
        pts = self._patch_points(mask_alpha(self.mask, phi), phi)
        ids = torch.arange(self.M, device=pts.device)[:, None].expand(self.M, phi.shape[1])
        return pts.reshape(-1, 3), ids.reshape(-1)

    @torch.no_grad()
    def dense_samples(self, n_dirs: int, max_points: int, seed: int) -> torch.Tensor:
        theta, phi = fibonacci_sphere(n_dirs, self.anchor_pos.device)
        pts, _ = self.interior(theta, phi)
        if not bool(torch.isfinite(pts).all()):
            raise RuntimeError('nonfinite MASH surface sample')
        if pts.shape[0] > max_points:
            g = torch.Generator(device="cpu").manual_seed(seed)
            keep = torch.randperm(pts.shape[0], generator=g)[:max_points].sort().values.to(pts.device)
            pts = pts[keep]
        return pts


def sample_array(model: MashModel, cfg: MashConfig, seed: int) -> np.ndarray:
    """Serialize the sampled surface as a set, preserving first-occurrence order.

    Zero radial distances can make several rays of one patch meet at precisely
    the same coordinate. Export that coordinate once; repetition carries no
    surface information. This does not alter the fit or remove distinct points.
    """
    pred = model.dense_samples(cfg.sample_dirs, cfg.max_output_points, seed).cpu().numpy().astype(np.float32)
    _, first = np.unique(pred, axis=0, return_index=True)
    return pred[np.sort(first)]


def export_surface(model: MashModel, cfg: MashConfig, seed: int, translation: np.ndarray, scale: float,
                   mode: str | None = None) -> np.ndarray:
    """Points on the fitted MASH patches, returned in the input frame.

    Only the sampling of the already-fitted representation differs between the
    modes; the fitted parameters are the same.
    """
    mode = mode or cfg.export
    to_input = lambda p: (p.astype(np.float64) / scale + translation)  # noqa: E731
    if mode == "fibonacci":
        pred = to_input(sample_array(model, cfg, seed))
    elif mode == "paper_fps":
        import fpsample

        with torch.no_grad():
            theta, phi = fibonacci_sphere(1000, model.anchor_pos.device)
            pts, _ = model.interior(theta, phi)
        pts = pts.double().cpu().numpy()
        if not np.isfinite(pts).all():
            raise RuntimeError("nonfinite MASH surface sample")
        pts = np.unique(pts, axis=0)
        keep = max(1, int(0.8 * len(pts)))
        if keep < len(pts):
            ids = fpsample.bucket_fps_kdline_sampling(pts.astype(np.float32), keep, h=7, start_idx=0)
            pts = pts[np.sort(ids)]
        pred = to_input(pts)
    elif mode == "dense":
        chunks = []
        with torch.no_grad():
            theta, phi = fibonacci_sphere(cfg.export_dirs, model.anchor_pos.device)
            per = max(1, (1 << 22) // max(cfg.export_dirs, 1))
            for s in range(0, model.M, per):
                sub = slice(s, min(model.M, s + per))
                phi_s = phi.expand(sub.stop - sub.start, -1)
                alpha = mask_alpha(model.mask[sub], phi_s)
                valid = theta[None, :] <= alpha
                full = MashModel._patch_points_subset(model, sub, theta.expand_as(phi_s), phi_s)
                chunks.append(full[valid].double().cpu().numpy())
        pts = np.concatenate(chunks) if chunks else np.zeros((0, 3))
        if not np.isfinite(pts).all():
            raise RuntimeError("nonfinite MASH surface sample")
        pts = to_input(pts)
        # One representative per voxel (closest to the voxel centre) gives an
        # approximately uniform sampling of the represented surface.
        v = cfg.export_voxel
        keys = np.floor(pts / v).astype(np.int64)
        centre_dist = np.sum((pts - (keys + 0.5) * v) ** 2, axis=1)
        order = np.argsort(centre_dist, kind="stable")
        _, first = np.unique(keys[order], axis=0, return_index=True)
        pts = pts[np.sort(order[first])]
        if len(pts) > cfg.max_output_points:
            g = np.random.default_rng(seed)
            pts = pts[np.sort(g.choice(len(pts), cfg.max_output_points, replace=False))]
        pred = pts
    else:
        raise ValueError(f"unknown export mode {mode!r}")
    pred = pred.astype(np.float32)
    _, first = np.unique(pred, axis=0, return_index=True)
    return pred[np.sort(first)]


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------


def fit_mash(
    points_np: np.ndarray,
    cfg: MashConfig,
    device: str,
    seed: int = 7,
    anchor_init: str = "fps",
    checkpoint_steps: set[int] | None = None,
    on_checkpoint: Callable[[int, np.ndarray], None] | None = None,
    keep_model: bool = False,
) -> tuple[np.ndarray, dict]:
    torch.manual_seed(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    raw_points = np.asarray(points_np, dtype=np.float32)
    translation = np.zeros(3, dtype=np.float32)
    scale = 1.0
    if cfg.normalize_bbox:
        lo, hi = raw_points.min(axis=0), raw_points.max(axis=0)
        length = float((hi - lo).max())
        if not np.isfinite(length) or length <= 0:
            raise ValueError('degenerate input bounding box')
        translation = (lo + hi) / 2.
        scale = 0.9 / length
    points = torch.as_tensor((raw_points - translation) * scale, device=device)
    n = points.shape[0]
    m = min(cfg.anchors, n)
    if anchor_init == "fps":
        start = int(torch.randint(n, (1,), generator=gen))
        anchor_idx = farthest_point_indices(points, m, start=start)
    else:  # optional random sampling; the authors' downSample uses FPS
        anchor_idx = torch.randperm(n, generator=gen)[:m].to(device)
    model = MashModel(points, cfg, anchor_idx).to(device)
    opt = torch.optim.AdamW(
        [
            {"params": [model.anchor_pos], "lr": cfg.lr_position},
            {"params": [model.rotvec], "lr": cfg.lr_rotation},
            {"params": [model.coeff], "lr": cfg.lr_sh},
            {"params": [model.mask], "lr": cfg.lr_mask},
        ]
    )
    base_lrs = [group['lr'] for group in opt.param_groups]
    lr_ratio = 1.0

    def export_samples():
        # All comparisons are in the original input frame. The transform is
        # estimated from inputs only, as in BaseTrainer.loadGTPoints.
        return export_surface(model, cfg, seed, translation, scale)
    delta = mean_nn_spacing(points)  # an input point is covered if a patch sample is this close

    stage, stage2_start = 1, None
    window: list[float] = []
    prev_window: float | None = None
    history: list[dict] = []
    converged = False
    converged_at = None
    step = 0
    for step in range(cfg.max_steps):
        warmup = min((step + 1) / max(cfg.lr_warmup_steps, 1), 1.0)
        for group, base_lr in zip(opt.param_groups, base_lrs):
            group['lr'] = base_lr * lr_ratio * warmup
        wc = 0.5 + 0.5 * min(step / max(cfg.wc_ramp_steps, 1), 1.0)
        wb = 0.0 if stage == 1 else cfg.boundary_weight_max * min((step - stage2_start) / max(cfg.wb_ramp_steps, 1), 1.0)

        P, p_ids = model.interior()
        # Authors' trainStep fits BOTH boundary and interior samples to Q.
        # Without this, L_b can pull an unconstrained rim off the surface.
        B, b_ids = model.boundary()
        P, p_ids = torch.cat([P, B]), torch.cat([p_ids, b_ids])
        idx_pq, idx_qp, d_qp = nearest_both(P, points)
        fit = _dist(P, points[idx_pq]).mean()
        coverage = _dist(points, P[idx_qp]).mean()
        covered = float((d_qp <= delta).float().mean())
        loss = fit + wc * coverage
        boundary = None
        if stage == 2:
            if cfg.boundary_to == "boundary":
                j = nearest_other_anchor(B, b_ids, B, b_ids)
                boundary = _dist(B, B[j]).mean()
            else:  # other anchors' patch samples
                j = nearest_other_anchor(B, b_ids, P, p_ids)
                boundary = _dist(B, P[j]).mean()
            loss = loss + wb * boundary

        opt.zero_grad(set_to_none=True)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f'nonfinite MASH loss at step {step}')
        loss.backward()
        opt.step()

        if step % 50 == 0:
            history.append(
                {
                    "step": step,
                    "stage": stage,
                    "w_c": round(wc, 4),
                    "w_b": round(wb, 4),
                    "loss": float(loss.detach()),
                    "fit": float(fit),
                    "coverage": float(coverage),
                    "boundary": None if boundary is None else float(boundary),
                    "covered_fraction": covered,
                    "samples": int(P.shape[0]),
                    "lr_ratio": lr_ratio,
                }
            )
        if checkpoint_steps and on_checkpoint and (step + 1) in checkpoint_steps:
            on_checkpoint(step + 1, export_samples())

        if stage == 1 and covered >= cfg.coverage_target:
            stage, stage2_start = 2, step + 1
        elif stage == 2 and wb >= cfg.boundary_weight_max and wc >= 1.0:
            window.append(float(loss))
            if len(window) == cfg.converge_window:
                cur = sum(window) / len(window)
                if prev_window is not None and (prev_window - cur) <= cfg.converge_tol * abs(prev_window):
                    if lr_ratio > cfg.min_lr_ratio:
                        # Use the authors' learning-rate range and decay factor
                        # while retaining the paper's coverage-triggered stages.
                        lr_ratio = max(cfg.min_lr_ratio, lr_ratio * cfg.lr_factor)
                        prev_window, window = None, []
                        continue
                    else:
                        converged = True
                        converged_at = converged_at or step + 1
                        if cfg.stop_on_converge:
                            break
                prev_window, window = cur, []

    pred = export_samples()
    info = {
        "steps": step + 1,
        "stage2_start": stage2_start,
        "converged": converged,
        "converged_at": converged_at,
        "coverage_delta": delta,
        "anchors": m,
        "anchor_init": anchor_init,
        "input_translation": translation.tolist(),
        "input_scale": scale,
        "lr_ratio": lr_ratio,
        "history": history,
    }
    if keep_model:  # callers that re-sample the fitted patches (not JSON-serialisable)
        info["model"] = model
        info["frame"] = (translation, scale)
    return pred, info


def config_from_args(args: argparse.Namespace) -> MashConfig:
    cfg = MashConfig()
    updates = {}
    if args.anchors is not None:
        updates["anchors"] = int(args.anchors)
    if args.max_steps is not None:
        updates["max_steps"] = int(args.max_steps)
    if args.dirs is not None:
        updates["dirs"] = int(args.dirs)
    if args.lr_scale != 1.0:
        for key in ("lr_position", "lr_rotation", "lr_sh", "lr_mask"):
            updates[key] = getattr(cfg, key) * args.lr_scale
    if args.boundary_to is not None:
        updates["boundary_to"] = args.boundary_to
    return replace(cfg, **updates)


def run_cases(
    input_manifest: Path, output_dir: Path, cfg: MashConfig, device: str, seed: int, anchor_init: str
) -> None:
    """Fit one MASH per input point cloud and write ``<output_dir>/<id>.npy``.

    Only the input point clouds listed in the manifest are read.
    """

    manifest = json.loads(Path(input_manifest).read_text())
    output_dir.mkdir(parents=True, exist_ok=True)
    history_dir = output_dir / "_history"
    history_dir.mkdir(exist_ok=True)
    for case in manifest["cases"]:
        case_id = str(case["id"])
        input_pts = np.load(case["input"]).astype(np.float32)
        start = time.time()
        pred, info = fit_mash(input_pts, cfg, device, seed=seed, anchor_init=anchor_init)
        if not len(pred) or not np.isfinite(pred).all():
            raise RuntimeError(f"{case_id}: invalid MASH samples")
        info["seconds"] = round(time.time() - start, 2)
        np.save(output_dir / f"{case_id}.npy", pred.astype(np.float32))
        (history_dir / f"{case_id}.json").write_text(json.dumps(info, indent=1) + "\n")
        print(
            f"{case_id}: {pred.shape[0]} MASH samples, steps={info.get('steps')} "
            f"stage2@{info.get('stage2_start')} converged={info.get('converged')} {info['seconds']}s",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit MASH to each input point cloud of a manifest.")
    parser.add_argument("--input-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--experiment", default=None, help="logged only; the paper settings are used everywhere")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--anchors", type=int, default=None, help="override M (paper: 400)")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--dirs", type=int, default=None)
    parser.add_argument("--lr-scale", type=float, default=1.0)
    parser.add_argument("--boundary-to", choices=["boundary", "patch"], default=None)
    parser.add_argument("--anchor-init", choices=["random", "fps"], default="fps")
    parser.add_argument("--device", default=None, help="default: $MASH_DEVICE, else cuda if available, else cpu")
    args = parser.parse_args()
    device = args.device or os.environ.get("MASH_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    cfg = config_from_args(args)
    print(f"MASH ({args.experiment}): {asdict(cfg)} seed={args.seed} init={args.anchor_init} device={device}", flush=True)
    run_cases(Path(args.input_manifest), Path(args.output_dir), cfg, device, args.seed, args.anchor_init)


if __name__ == "__main__":
    main()
