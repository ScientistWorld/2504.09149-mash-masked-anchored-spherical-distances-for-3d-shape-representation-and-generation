"""Differentiable MASH fitting (Masked Anchored SpHerical distances), paper settings.

Implements Sec. 3 of the paper for converting an unoriented point cloud Q into
a MASH representation, and the paper's surface extraction from it (M+M,
Sec. 4.2), whose surface is returned as dense points.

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

Optimisation (Sec. 3.2).  M input points are sampled uniformly at random and
moved by d_init along their locally estimated (PCA) normal to give the anchor
positions; each anchor looks at its sampled point.  All other parameters are
0 except C_0^0 = d_init / Y_0^0, so after the inverse transformation every
patch starts as a planar disk on the tangent plane of its sampled point.
Stage 1: w_f = 1, w_b = 0, w_c increases linearly from 0.5 to 1.  Once 80% of
the input points are covered, stage 2 increases w_b linearly from 0 to 1, and
the optimisation then continues until the loss converges.

Paper settings: M = 400 anchors, K = 3, L = 2 in all experiments.

Surface extraction, M+M (Sec. 4.2; the paper's reconstruction results, e.g.
supplement Tables 5-8 "Ours", are M+M surfaces).  Points P are sampled on all
patches; each gets the normal n_src of its own patch, which is consistently
oriented inside the patch.  A farthest-point subset P' fixes one global
orientation: whole patches are flipped so that nearby samples of different
patches agree and every connected surface faces outward.  Normals near mask
boundaries are blended towards the oriented neighbourhood normal,
n = slerp(n_src, n_ref, sqrt(omega)) (Eq. 20), and the iso-surface of the Gauss
formula indicator of the oriented samples (as in PGR's iso-surfacing) is
extracted with marching cubes on a narrow band around the patches; the
marching-cubes vertices (the iso-surface crossings of the grid edges) are the
returned surface points.  Departures, recorded in scoring/reference.json: the
global orientation is solved on the patch graph instead of with PGR on P', and
the grid is a uniform 0.008 grid on a narrow band, not a depth-10 octree.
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
from scipy.spatial import cKDTree  # noqa: E402

torch.use_deterministic_algorithms(True)
# Full fp32 products (PyTorch's default): the M+M indicator forms |x|^2 + |p|^2 - 2 x.p.
torch.backends.cuda.matmul.allow_tf32 = False

Y00 = 0.28209479177387814
NN_MAX_ELEMS = 1 << 26  # elements per chunk of a pairwise-distance matrix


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
    return real_sh_basis_xyz(x, y, z)


def real_sh_basis_xyz(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """``real_sh_basis_l2`` of the unit direction (x, y, z)."""

    return torch.stack(
        [
            torch.full_like(x, Y00),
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

    k = min(k, points.shape[0] - 1)
    nn = torch.cdist(seeds, points).topk(k + 1, dim=1, largest=False).indices
    neigh = points[nn].double().cpu()
    centred = neigh - neigh.mean(dim=1, keepdim=True)
    cov = centred.transpose(1, 2) @ centred
    _, vecs = torch.linalg.eigh(cov)
    normal = vecs[:, :, 0].float().to(points.device)
    outward = ((seeds - points.mean(dim=0, keepdim=True)) * normal).sum(-1, keepdim=True)
    sign = torch.where(outward < 0, -1.0, 1.0)
    return normal * sign


def farthest_point_indices(points: torch.Tensor, k: int, start: int = 0) -> torch.Tensor:
    """Greedy farthest-point sampling (only used by the optional ``fps`` anchor init)."""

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
    return torch.sqrt((a - b).square().sum(dim=-1) + 1e-12)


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
    d_init: float = 0.05  # initial anchor offset along the normal (unit-sphere frame)
    normal_k: int = 16  # neighbours for the local normal estimate
    lr_position: float = 0.002
    lr_rotation: float = 0.01
    lr_sh: float = 0.005
    lr_mask: float = 0.02
    coverage_target: float = 0.8  # stage switch: fraction of input points covered
    wc_ramp_steps: int = 200  # w_c: 0.5 -> 1
    wb_ramp_steps: int = 200  # w_b: 0 -> 1 in stage 2
    converge_window: int = 50
    converge_tol: float = 2e-3  # relative loss decrease per window below which the fit has converged
    max_steps: int = 2500
    boundary_to: str = "boundary"  # L_b target set: other anchors' mask-boundary samples (paper Eq. 18)
    stop_on_converge: bool = True  # False: record the convergence step but keep going (diagnostics only)
    # Final value of the stage-2 boundary weight ramp (paper text: w_b rises 0 -> 1;
    # the authors' released trainer caps it at 0.1, which fitted worse here).
    boundary_weight_max: float = 1.0
    # What is returned for the fitted MASH.
    #   "mm":        the M+M surface (paper Sec. 4.2) sampled at its marching-cubes vertices (reference)
    #   "fibonacci": raw patch samples, sample_dirs Fibonacci rays per anchor (paper Table 1 "MASH")
    #   "paper_fps": raw patch samples, 1000 rays per anchor, keep 80% by farthest point sampling
    #   "dense":     raw patch samples, export_dirs rays per anchor, one sample per export_voxel cell
    export: str = "mm"
    export_dirs: int = 4096
    export_voxel: float = 0.0025
    # M+M surface extraction.
    mm_points: int = 30000  # |P'|: farthest-point subset of the patch samples
    mm_voxel: float = 0.008  # marching-cubes grid spacing (unit-sphere frame)
    mm_band: int = 4  # narrow band (grid cells) around P' where the indicator is evaluated exactly
    mm_coarse: int = 4  # far field: evaluated every mm_coarse cells and interpolated
    mm_width: float = 1.0  # Gauss-formula kernel width, in units of the local sample spacing
    mm_blend_k: int = 16  # neighbours of the reference normal in Eq. (20)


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

    STATE_KEYS = ("anchor_pos", "rotvec", "coeff", "mask")

    def state_arrays(self) -> dict[str, np.ndarray]:
        """The MASH parameters {p, v, C, V} of every anchor (M x 22 numbers for K=3, L=2)."""

        return {key: getattr(self, key).detach().cpu().numpy().copy() for key in self.STATE_KEYS}

    @classmethod
    def from_state(cls, state: dict, cfg: MashConfig, device: torch.device | str) -> "MashModel":
        """Rebuild a fitted model from ``state_arrays`` (for re-sampling or surface extraction)."""

        model = cls.__new__(cls)
        torch.nn.Module.__init__(model)
        model.cfg = cfg
        model.M = int(np.asarray(state["anchor_pos"]).shape[0])
        theta, phi = fibonacci_sphere(cfg.dirs, device)
        model.register_buffer("theta_pre", theta)
        model.register_buffer("phi_pre", phi)
        boundary_phi = torch.linspace(0.0, 2.0 * math.pi, cfg.boundary_dirs + 1, device=device)[:-1]
        model.register_buffer("boundary_phi", boundary_phi)
        for key in cls.STATE_KEYS:
            value = torch.as_tensor(np.asarray(state[key]), dtype=torch.float32, device=device)
            setattr(model, key, torch.nn.Parameter(value))
        return model

    def _patch_points_dirs(self, sub: slice, d: torch.Tensor) -> torch.Tensor:
        """``_patch_points_subset`` for unit local ray directions ``d`` (one row per anchor of ``sub``)."""

        coeff, rotvec, anchor_pos = self.coeff[sub], self.rotvec[sub], self.anchor_pos[sub]
        basis = real_sh_basis_xyz(d[..., 0], d[..., 1], d[..., 2])
        dist = F.relu((basis * coeff[:, None, :]).sum(dim=-1))
        local = dist[..., None] * d
        h = (coeff[:, 0] * Y00).clamp_min(1e-3)
        zeros = torch.zeros_like(h)
        O = torch.stack([zeros, zeros, -h], dim=-1)[:, None, :]
        R2 = (2.0 * h).square()[:, None, None]
        diff = local - O
        fit_local = O + R2 / diff.square().sum(dim=-1, keepdim=True).clamp_min(1e-8) * diff
        rot = rotvec_to_matrix(rotvec)
        return torch.einsum("aij,anj->ani", rot, fit_local) + anchor_pos[:, None, :]

    def _patch_points(self, theta: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
        """World-space points of rays (theta, phi), each (M, n), Eq. (1), (8), (13)-(15)."""

        return self._patch_points_subset(slice(0, self.M), theta, phi)

    def _patch_points_subset(self, sub: slice, theta: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
        """``_patch_points`` for the anchors ``sub`` (theta, phi have one row per anchor)."""

        coeff, rotvec, anchor_pos = self.coeff[sub], self.rotvec[sub], self.anchor_pos[sub]
        basis = real_sh_basis_l2(theta, phi)
        # Authors' compiled toSHValues uses the positive part of the SH sum.
        # A softplus here changes both the represented surface and gradients.
        dist = F.relu((basis * coeff[:, None, :]).sum(dim=-1))
        sin_t = torch.sin(theta)
        ray = torch.stack([sin_t * torch.cos(phi), sin_t * torch.sin(phi), torch.cos(theta)], dim=-1)
        local = dist[..., None] * ray
        h = (coeff[:, 0] * Y00).clamp_min(1e-3)
        zeros = torch.zeros_like(h)
        O = torch.stack([zeros, zeros, -h], dim=-1)[:, None, :]
        R2 = (2.0 * h).square()[:, None, None]
        diff = local - O
        fit_local = O + R2 / diff.square().sum(dim=-1, keepdim=True).clamp_min(1e-8) * diff
        rot = rotvec_to_matrix(rotvec)
        return torch.einsum("aij,anj->ani", rot, fit_local) + anchor_pos[:, None, :]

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
        pts = pts[torch.isfinite(pts).all(dim=1)]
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


# ---------------------------------------------------------------------------
# M+M surface extraction (Sec. 4.2)
# ---------------------------------------------------------------------------


@torch.no_grad()
def oriented_patch_samples(model: MashModel, n_dirs: int, eps: float = 2e-3):
    """Samples of every patch with the patch's own unit normal and mask coordinate omega.

    The rays are the pre-sampled Fibonacci directions inside each mask.  The
    normal is the cross product of the patch's derivatives along two tangent
    directions (t1, t2) of the ray with (t1, t2, r) right-handed, so its sign is
    consistent inside each patch; the global sign is fixed per patch later.
    Returns (points, normals, anchor ids, omega) on the model's device.
    """

    device = model.anchor_pos.device
    theta, phi = fibonacci_sphere(n_dirs, device)
    sin_t = torch.sin(theta)
    dirs = torch.stack([sin_t * torch.cos(phi), sin_t * torch.sin(phi), torch.cos(theta)], dim=-1)
    polar = (dirs[:, 2].abs() > 0.9)[:, None]
    ez = torch.tensor([0.0, 0.0, 1.0], device=device).expand_as(dirs)
    ex = torch.tensor([1.0, 0.0, 0.0], device=device).expand_as(dirs)
    t1 = F.normalize(torch.cross(torch.where(polar, ex, ez), dirs, dim=-1), dim=-1)
    t2 = torch.cross(dirs, t1, dim=-1)
    pts, nrm, ids, omg = [], [], [], []
    per = max(1, (1 << 20) // n_dirs)
    for s in range(0, model.M, per):
        sub = slice(s, min(model.M, s + per))
        m = sub.stop - sub.start
        omega = theta[None, :] / mask_alpha(model.mask[sub], phi.expand(m, -1))
        d = dirs.expand(m, -1, -1)

        def at(v: torch.Tensor) -> torch.Tensor:
            return model._patch_points_dirs(sub, F.normalize(v, dim=-1))

        p = at(d)
        n = torch.cross(at(d + eps * t1) - at(d - eps * t1), at(d + eps * t2) - at(d - eps * t2), dim=-1)
        length = torch.linalg.norm(n, dim=-1)
        ok = (omega <= 1.0) & torch.isfinite(p).all(dim=-1) & torch.isfinite(n).all(dim=-1) & (length > 1e-20)
        n = n / length.clamp_min(1e-20)[..., None]
        anchor = torch.arange(sub.start, sub.stop, device=device)[:, None].expand(m, n_dirs)
        pts.append(p[ok])
        nrm.append(n[ok])
        ids.append(anchor[ok])
        omg.append(omega[ok])
    return torch.cat(pts), torch.cat(nrm), torch.cat(ids), torch.cat(omg)


def orient_patches(P: np.ndarray, N: np.ndarray, ids: np.ndarray, M: int):
    """Candidate per-patch signs making the patch normals globally consistent and outward.

    Patches are flipped as wholes (each is already consistent inside).  Nearby
    samples of two different patches that lie on each other's tangent plane vote
    with the dot product of their normals (pairs across a thin sheet lie along
    the normal and do not vote), giving a signed patch graph C.  Signs are
    propagated along its maximum spanning tree from the most connected patch of
    each connected component (as in Hoppe et al.'s normal propagation); a second
    candidate takes the signs of the leading eigenvector of C per component.
    Each component is then turned outward: positive flux of (p - centroid)
    through it (for a closed surface, three times its enclosed volume).
    Returns ([tree signs, spectral signs], component label of every patch).
    """

    from scipy.sparse import coo_matrix, csr_matrix
    from scipy.sparse.csgraph import breadth_first_order, connected_components, minimum_spanning_tree

    k = min(9, len(P))
    dist, nb = cKDTree(P).query(P, k=k)
    spacing = float(np.median(dist[:, 1])) if k > 1 else 0.0
    i = np.repeat(np.arange(len(P)), k - 1)
    j = nb[:, 1:].ravel()
    dd = dist[:, 1:].ravel()
    along = np.abs(((P[j] - P[i]) * N[i]).sum(axis=1))
    vote = (ids[i] != ids[j]) & (dd <= 3.0 * spacing) & (along <= 0.5 * dd)
    C = np.zeros((M, M))
    np.add.at(C, (ids[i][vote], ids[j][vote]), (N[i][vote] * N[j][vote]).sum(axis=1))
    C = C + C.T
    ncomp, label = connected_components(coo_matrix(np.abs(C) > 0), directed=False)
    strong = np.abs(C)
    tree = minimum_spanning_tree(csr_matrix(np.where(strong > 0, strong.max() + 1.0 - strong, 0.0)))  # max |C| tree
    tree = tree + tree.T
    strength = np.abs(C).sum(axis=1)
    centre = P.mean(axis=0)
    candidates = []
    for method in ("tree", "spectral"):
        sign = np.ones(M)
        for c in range(ncomp):
            members = np.flatnonzero(label == c)
            if len(members) > 1 and method == "tree":
                root = int(members[np.argmax(strength[members])])
                order, pred = breadth_first_order(tree, root, directed=False, return_predecessors=True)
                for node in order[1:]:
                    sign[node] = sign[pred[node]] * (1.0 if C[pred[node], node] >= 0.0 else -1.0)
            elif len(members) > 1:
                vec = np.linalg.eigh(C[np.ix_(members, members)])[1][:, -1]
                sign[members] = np.where(vec >= 0.0, 1.0, -1.0)
            own = np.isin(ids, members)
            if own.any() and float(((P[own] - centre) * N[own] * sign[ids[own], None]).sum()) < 0.0:
                sign[members] *= -1.0
        candidates.append(sign)
    return candidates, label


def orient_mm(P: np.ndarray, N: np.ndarray, ids: np.ndarray, M: int, spacing: np.ndarray, device,
              info: dict | None = None) -> np.ndarray:
    """Global patch orientation of M+M.

    ``orient_patches`` gives two consistent candidate orientations (spanning
    tree, spectral) and the connected pieces of the patch graph.  The Gauss
    indicator at the samples should be 1/2 (PGR's on-surface condition): whole
    pieces (and the whole set) are flipped where that lowers
    sum_i (chi(p_i) - 1/2)^2, which fixes inward pieces (chi = -1/2 on them);
    a second candidate also flips single patches.  On-surface values cannot
    tell a wrongly oriented patch from one cancelling an overlapping layer, so
    the final choice probes the indicator just off the surface instead: about 0
    on the outer and the typical jump c on the inner side of every sample
    (``probe_energy``).  Returns one sign per patch.
    """

    candidates, label = orient_patches(P, N, ids, M)

    def tensor(a):
        return torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=device)

    area = 0.75 * spacing**2
    Pt, NAt, Wt, idt = tensor(P), tensor(N * area[:, None]), tensor(2.0 * spacing), torch.as_tensor(ids, device=device)
    G = patch_indicator_matrix(Pt, Pt, NAt, Wt, idt, M)
    present = np.zeros(M, bool)
    present[ids] = True
    cols = [np.where(present & (label == c), 1.0, 0.0) for c in np.unique(label[present])]
    cols.append(present.astype(float))
    groups = tensor(np.stack(cols, axis=1))
    inits = [tensor(s) for s in candidates]
    energies0 = [float(((G @ s - 0.5) ** 2).sum()) for s in inits]
    s_piece, e_piece, moves_piece, chosen = refine_orientation(G, inits, groups, groups.shape[1] + 1, singles=False)
    s_patch, e_patch, moves_patch, _ = refine_orientation(G, [s_piece], groups, 2 * M, singles=True)
    offset = tensor(1.5 * spacing[:, None] * N)
    Gout = patch_indicator_matrix(Pt + offset, Pt, NAt, Wt, idt, M)
    Gin = patch_indicator_matrix(Pt - offset, Pt, NAt, Wt, idt, M)
    probes = [probe_energy(Gout, Gin, idt, s) for s in (s_piece, s_patch)]
    use_patch = probes[1] < probes[0]
    if info is not None:
        info.update(mm_orient_energy_init=[round(e, 3) for e in energies0], mm_orient_init=["tree", "spectral"][chosen],
                    mm_orient_energy=[round(e_piece, 3), round(e_patch, 3)], mm_orient_moves=[moves_piece, moves_patch],
                    mm_orient_probe=[round(e, 5) for e in probes], mm_orient_choice="patch" if use_patch else "piece",
                    mm_patch_groups=int(groups.shape[1]))
    return (s_patch if use_patch else s_piece).cpu().numpy().astype(np.float64)


@torch.no_grad()
def probe_energy(Gout: torch.Tensor, Gin: torch.Tensor, ids: torch.Tensor, s: torch.Tensor) -> float:
    """Mean of (u/c)^2 + (v/c - 1)^2 over the samples: u, v the indicator just outside / inside
    of each sample along its oriented normal (``Gout``/``Gin`` probe along the patch's own normal),
    c the median jump v - u.  A wrongly oriented patch swaps u and v; a patch cancelling an
    overlapping layer leaves u away from 0."""

    side = s[ids] > 0
    a, b = Gout @ s, Gin @ s
    u, v = torch.where(side, a, b), torch.where(side, b, a)
    c = float(np.median((v - u).cpu().numpy()))
    if not c > 1e-6:
        return float("inf")
    return float(((u / c) ** 2 + (v / c - 1.0) ** 2).mean())


@torch.no_grad()
def patch_indicator_matrix(X: torch.Tensor, P: torch.Tensor, NA: torch.Tensor, W: torch.Tensor, ids: torch.Tensor,
                           M: int, chunk: int = 2048) -> torch.Tensor:
    """G[i, a]: Gauss-formula indicator at query X_i of the samples of patch a (normals as given)."""

    onehot = torch.zeros(P.shape[0], M, dtype=P.dtype, device=P.device)
    onehot[torch.arange(P.shape[0], device=P.device), ids] = 1.0
    pn = (P * NA).sum(dim=-1)
    p2 = (P * P).sum(dim=-1)
    w3 = W**3
    G = torch.empty(X.shape[0], M, dtype=P.dtype, device=P.device)
    for s in range(0, X.shape[0], chunk):
        x = X[s : s + chunk]
        num = pn[None, :] - x @ NA.T
        r2 = ((x * x).sum(dim=-1)[:, None] + p2[None, :] - 2.0 * (x @ P.T)).clamp_min(0.0)
        G[s : s + chunk] = (num / torch.maximum(r2 * r2.sqrt(), w3[None, :])) @ onehot / (4.0 * math.pi)
    return G


@torch.no_grad()
def refine_orientation(G: torch.Tensor, init: list[torch.Tensor], groups: torch.Tensor, max_moves: int,
                       singles: bool = False):
    """Greedy flips lowering sum_i (chi_s(p_i) - 1/2)^2, chi_s = G s.

    Moves flip one column of ``groups`` (connected pieces of the patch graph and
    the whole set) or, with ``singles``, one patch.  Descent from every initial
    sign vector; the lowest final energy wins.  Returns (signs, energy, moves,
    index of the init).
    """

    g2 = (G * G).sum(dim=0)
    best = None
    for index, s in enumerate(init):
        s = s.clone()
        chi = G @ s
        moves = 0
        for moves in range(max_moves):
            r = chi - 0.5
            H = (G * s) @ groups
            gain = 4.0 * (H * H).sum(dim=0) - 4.0 * (H.T @ r)
            c = int(torch.argmin(gain))
            best_gain = float(gain[c])
            a = -1
            if singles:
                single = 4.0 * g2 - 4.0 * s * (G.T @ r)
                a = int(torch.argmin(single))
                if float(single[a]) < best_gain:
                    best_gain = float(single[a])
                else:
                    a = -1
            if best_gain >= -1e-6 * max(float((r * r).sum()), 1e-12):
                break
            if a >= 0:
                s[a] = -s[a]
            else:
                s = s * (1.0 - 2.0 * groups[:, c])
            chi = G @ s
        energy = float(((chi - 0.5) ** 2).sum())
        if best is None or energy < best[1]:
            best = (s, energy, moves, index)
    return best


def blend_normals(P: np.ndarray, N: np.ndarray, omega: np.ndarray, k: int) -> np.ndarray:
    """Eq. (20): n = slerp(n_src, n_ref, sqrt(omega)); n_ref is the oriented neighbourhood normal."""

    nb = cKDTree(P).query(P, k=min(k, len(P)))[1]
    nbn = N[nb]
    weight = np.clip((nbn * N[:, None, :]).sum(axis=-1), 0.0, None)
    ref = (weight[..., None] * nbn).sum(axis=1)
    ref /= np.maximum(np.linalg.norm(ref, axis=1, keepdims=True), 1e-12)
    t = np.sqrt(np.clip(omega, 0.0, 1.0))[:, None]
    angle = np.arccos(np.clip((N * ref).sum(axis=1, keepdims=True), -1.0, 1.0))
    s = np.sin(angle)
    small = s < 1e-6
    out = np.where(
        small,
        (1.0 - t) * N + t * ref,
        (np.sin((1.0 - t) * angle) * N + np.sin(t * angle) * ref) / np.where(small, 1.0, s),
    )
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


@torch.no_grad()
def gauss_indicator(X: torch.Tensor, P: torch.Tensor, NA: torch.Tensor, W: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
    """Gauss formula indicator chi(x) = sum_i (p_i - x) . a_i n_i / (4 pi max(|p_i - x|, w_i)^3)."""

    pn = (P * NA).sum(dim=-1)
    p2 = (P * P).sum(dim=-1)
    w3 = W**3
    out = torch.empty(X.shape[0], dtype=X.dtype, device=X.device)
    for s in range(0, X.shape[0], chunk):
        x = X[s : s + chunk]
        num = pn[None, :] - x @ NA.T
        r2 = ((x * x).sum(dim=-1)[:, None] + p2[None, :] - 2.0 * (x @ P.T)).clamp_min(0.0)
        out[s : s + chunk] = (num / torch.maximum(r2 * r2.sqrt(), w3[None, :])).sum(dim=1) / (4.0 * math.pi)
    return out


@torch.no_grad()
def iso_surface_points(P: torch.Tensor, NA: torch.Tensor, W: torch.Tensor, h: float, band: int, coarse: int):
    """Marching-cubes vertices of the iso-surface {chi = iso} on a narrow band around P.

    The indicator is evaluated exactly at every grid vertex within ``band`` cells
    of a sample and interpolated from a ``coarse``-times coarser grid elsewhere;
    iso is the median indicator value at the samples (as in PGR).  Every grid edge
    of the band whose end values straddle iso contributes its linearly
    interpolated crossing, i.e. one marching-cubes vertex.
    """

    lo = P.min(dim=0).values - (band + 2) * h
    hi = P.max(dim=0).values + (band + 2) * h
    nc = [int(v) for v in (torch.ceil((hi - lo) / (coarse * h)).long() + 1)]
    nf = [(v - 1) * coarse + 1 for v in nc]
    axes = [lo[a] + coarse * h * torch.arange(nc[a], device=P.device, dtype=P.dtype) for a in range(3)]
    grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)
    chi = gauss_indicator(grid, P, NA, W).reshape(nc)
    chi = F.interpolate(chi[None, None], size=tuple(nf), mode="trilinear", align_corners=True)[0, 0]
    occupied = torch.zeros(tuple(nf), dtype=P.dtype, device=P.device)
    cell = torch.round((P - lo) / h).long()
    occupied[cell[:, 0], cell[:, 1], cell[:, 2]] = 1.0
    inband = F.max_pool3d(occupied[None, None], kernel_size=2 * band + 1, stride=1, padding=band)[0, 0] > 0
    del occupied
    chi[inband] = gauss_indicator(lo + inband.nonzero().to(P.dtype) * h, P, NA, W)
    iso = float(np.median(gauss_indicator(P, P, NA, W).cpu().numpy()))
    out = []
    for axis in range(3):
        n = chi.shape[axis]
        a, b = chi.narrow(axis, 0, n - 1), chi.narrow(axis, 1, n - 1)
        cross = inband.narrow(axis, 0, n - 1) & inband.narrow(axis, 1, n - 1) & ((a - iso) * (b - iso) < 0)
        coords = cross.nonzero().to(P.dtype)
        coords[:, axis] += (iso - a[cross]) / (b[cross] - a[cross])
        out.append(lo + coords * h)
    return torch.cat(out), iso


def mm_surface(model: MashModel, cfg: MashConfig, seed: int, info: dict | None = None) -> np.ndarray:
    """M+M: the iso-surface of the globally oriented MASH patches, as dense surface points."""

    import fpsample

    device = model.anchor_pos.device
    P, N, ids, omega = oriented_patch_samples(model, cfg.sample_dirs)
    P, N = P.double().cpu().numpy(), N.double().cpu().numpy()
    ids, omega = ids.cpu().numpy(), omega.double().cpu().numpy()
    _, first = np.unique(P.astype(np.float32), axis=0, return_index=True)
    first = np.sort(first)
    P, N, ids, omega = P[first], N[first], ids[first], omega[first]
    if len(P) < 64:
        raise RuntimeError(f"only {len(P)} patch samples")
    if len(P) > cfg.mm_points:  # P': farthest point subset
        keep = np.sort(fpsample.bucket_fps_kdline_sampling(P.astype(np.float32), cfg.mm_points, h=7, start_idx=0))
        P, N, ids, omega = P[keep], N[keep], ids[keep], omega[keep]
    spacing = cKDTree(P).query(P, k=min(7, len(P)))[0][:, 1:].mean(axis=1)
    spacing = np.maximum(spacing, 0.25 * cfg.mm_voxel)
    sign = orient_mm(P, N, ids, model.M, spacing, device, info)
    N = blend_normals(P, N * sign[ids][:, None], omega, cfg.mm_blend_k)
    area = 0.75 * spacing**2  # surface area represented by one (near-uniform) farthest-point sample
    width = cfg.mm_width * spacing

    def tensor(a: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=device)

    pts, iso = iso_surface_points(
        tensor(P), tensor(N * area[:, None]), tensor(width), cfg.mm_voxel, cfg.mm_band, cfg.mm_coarse
    )
    pts = pts.cpu().numpy().astype(np.float32)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) > cfg.max_output_points:
        pts = pts[np.sort(np.random.default_rng(seed).choice(len(pts), cfg.max_output_points, replace=False))]
    _, first = np.unique(pts, axis=0, return_index=True)
    pts = pts[np.sort(first)]
    if info is not None:
        info.update(mm_samples=int(len(P)), mm_iso=iso, mm_points=int(len(pts)),
                    mm_flipped_patches=int((sign < 0).sum()))
    return pts


def export_surface(model: MashModel, cfg: MashConfig, seed: int, mode: str | None = None,
                   info: dict | None = None) -> np.ndarray:
    """The returned reconstruction of a fitted MASH (input frame).

    ``mm`` (reference) is the paper's M+M surface; the other modes return raw
    samples of the fitted patches.  The fitted parameters are the same in every
    mode.  If the extraction fails or yields fewer than 1000 points, the raw
    Fibonacci samples are returned instead (recorded in ``info``).
    """
    mode = mode or cfg.export
    if mode == "mm":
        try:
            pts = mm_surface(model, cfg, seed, info)
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
            pts = np.zeros((0, 3), np.float32)
            if info is not None:
                info["mm_error"] = repr(exc)
        if len(pts) >= 1000:
            return pts
        if info is not None:
            info["mm_fallback"] = True
        mode = "fibonacci"
    if mode == "fibonacci":
        return sample_array(model, cfg, seed)
    if mode == "paper_fps":
        import fpsample

        with torch.no_grad():
            theta, phi = fibonacci_sphere(1000, model.anchor_pos.device)
            pts, _ = model.interior(theta, phi)
        pts = pts[torch.isfinite(pts).all(dim=1)].double().cpu().numpy()
        pts = np.unique(pts, axis=0)
        keep = max(1, int(0.8 * len(pts)))
        if keep < len(pts):
            ids = fpsample.bucket_fps_kdline_sampling(pts.astype(np.float32), keep, h=7, start_idx=0)
            pts = pts[np.sort(ids)]
    elif mode == "dense":
        chunks = []
        with torch.no_grad():
            theta, phi = fibonacci_sphere(cfg.export_dirs, model.anchor_pos.device)
            per = max(1, (1 << 22) // max(cfg.export_dirs, 1))
            for s in range(0, model.M, per):
                sub = slice(s, min(model.M, s + per))
                phi_s = phi.expand(sub.stop - sub.start, -1)
                valid = theta[None, :] <= mask_alpha(model.mask[sub], phi_s)
                full = model._patch_points_subset(sub, theta.expand_as(phi_s), phi_s)
                chunks.append(full[valid].double().cpu().numpy())
        pts = np.concatenate(chunks) if chunks else np.zeros((0, 3))
        pts = pts[np.isfinite(pts).all(axis=1)]
        # One representative per voxel (closest to the voxel centre): an
        # approximately uniform sampling of the represented surface.
        v = cfg.export_voxel
        keys = np.floor(pts / v).astype(np.int64)
        order = np.argsort(np.sum((pts - (keys + 0.5) * v) ** 2, axis=1), kind="stable")
        _, first = np.unique(keys[order], axis=0, return_index=True)
        pts = pts[np.sort(order[first])]
        if len(pts) > cfg.max_output_points:
            g = np.random.default_rng(seed)
            pts = pts[np.sort(g.choice(len(pts), cfg.max_output_points, replace=False))]
    else:
        raise ValueError(f"unknown export mode {mode!r}")
    pred = pts.astype(np.float32)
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
    anchor_init: str = "random",
    checkpoint_steps: set[int] | None = None,
    on_checkpoint: Callable[[int, MashModel], None] | None = None,
    keep_model: bool = False,
) -> tuple[np.ndarray, dict]:
    torch.manual_seed(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    points = torch.as_tensor(np.asarray(points_np, dtype=np.float32), device=device)
    n = points.shape[0]
    m = min(cfg.anchors, n)
    if anchor_init == "fps":
        start = int(torch.randint(n, (1,), generator=gen))
        anchor_idx = farthest_point_indices(points, m, start=start)
    else:  # the paper: M points sampled uniformly from the input
        anchor_idx = torch.randperm(n, generator=gen)[:m].to(device)
    model = MashModel(points, cfg, anchor_idx).to(device)
    opt = torch.optim.Adam(
        [
            {"params": [model.anchor_pos], "lr": cfg.lr_position},
            {"params": [model.rotvec], "lr": cfg.lr_rotation},
            {"params": [model.coeff], "lr": cfg.lr_sh},
            {"params": [model.mask], "lr": cfg.lr_mask},
        ]
    )
    delta = mean_nn_spacing(points)  # an input point is covered if a patch sample is this close

    stage, stage2_start = 1, None
    window: list[float] = []
    prev_window: float | None = None
    history: list[dict] = []
    converged = False
    converged_at = None
    step = 0
    for step in range(cfg.max_steps):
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
        loss.backward()
        opt.step()
        with torch.no_grad():
            model.coeff[:, 0].clamp_(0.002 / Y00, 1.0 / Y00)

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
                }
            )
        if checkpoint_steps and on_checkpoint and (step + 1) in checkpoint_steps:
            on_checkpoint(step + 1, model)  # the caller exports or stores the parameters

        if stage == 1 and covered >= cfg.coverage_target:
            stage, stage2_start = 2, step + 1
        elif stage == 2 and wb >= cfg.boundary_weight_max and wc >= 1.0:
            window.append(float(loss))
            if len(window) == cfg.converge_window:
                cur = sum(window) / len(window)
                if prev_window is not None and (prev_window - cur) <= cfg.converge_tol * abs(prev_window):
                    converged = True
                    converged_at = converged_at or step + 1
                    if cfg.stop_on_converge:
                        break
                prev_window, window = cur, []

    export_info: dict = {"export": cfg.export}
    pred = export_surface(model, cfg, seed, info=export_info)
    info = {
        "steps": step + 1,
        "stage2_start": stage2_start,
        "converged": converged,
        "converged_at": converged_at,
        "coverage_delta": delta,
        "anchors": m,
        **export_info,
        "history": history,
    }
    if keep_model:  # callers that re-sample the fitted patches (not JSON-serialisable)
        info["model"] = model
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
    if args.export is not None:
        updates["export"] = args.export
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
            f"{case_id}: {pred.shape[0]} surface points ({info.get('export')}), steps={info.get('steps')} "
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
    parser.add_argument("--anchor-init", choices=["random", "fps"], default="random")
    parser.add_argument("--export", choices=["mm", "fibonacci", "paper_fps", "dense"], default=None,
                        help="returned surface (default mm: the paper's M+M extraction)")
    parser.add_argument("--device", default=None, help="default: $MASH_DEVICE, else cuda if available, else cpu")
    args = parser.parse_args()
    device = args.device or os.environ.get("MASH_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    cfg = config_from_args(args)
    print(f"MASH ({args.experiment}): {asdict(cfg)} seed={args.seed} init={args.anchor_init} device={device}", flush=True)
    run_cases(Path(args.input_manifest), Path(args.output_dir), cfg, device, args.seed, args.anchor_init)


if __name__ == "__main__":
    main()
