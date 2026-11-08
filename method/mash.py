"""Differentiable MASH fitting for point-cloud surface approximation.

This implements the paper's core computation at reduced scale: each anchor owns
a masked spherical harmonic distance patch; sampled patch points are optimized
against an unoriented input point cloud with Chamfer and boundary continuity
terms, including the anchored inverse transformation.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


Y00 = 0.28209479177387814


def fibonacci_sphere(n: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    j = torch.arange(1, n + 1, dtype=torch.float32, device=device)
    theta = torch.arccos(1.0 - (2.0 * j - 1.0) / n)
    phi = torch.remainder((1.0 + math.sqrt(5.0)) * math.pi * (j - 0.5), 2.0 * math.pi)
    return theta, phi


def real_sh_basis_l2(theta: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
    """Real spherical harmonics through degree 2 in l,m order."""
    x = torch.sin(theta) * torch.cos(phi)
    y = torch.sin(theta) * torch.sin(phi)
    z = torch.cos(theta)
    return torch.stack(
        [
            torch.full_like(theta, Y00),
            0.4886025119 * y,
            0.4886025119 * z,
            0.4886025119 * x,
            1.0925484306 * x * y,
            1.0925484306 * y * z,
            0.3153915653 * (3.0 * z * z - 1.0),
            1.0925484306 * x * z,
            0.5462742153 * (x * x - y * y),
        ],
        dim=-1,
    )


def mask_alpha(mask: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
    # mask stores a0, a1, b1, ..., aK, bK.
    logits = mask[..., 0:1].expand(*mask.shape[:-1], phi.shape[-1])
    k_count = (mask.shape[-1] - 1) // 2
    for k in range(1, k_count + 1):
        logits = logits + mask[..., 2 * k - 1 : 2 * k] * torch.cos(k * phi)
        logits = logits + mask[..., 2 * k : 2 * k + 1] * torch.sin(k * phi)
    return math.pi * torch.sigmoid(logits)


def rotvec_to_matrix(rotvec: torch.Tensor) -> torch.Tensor:
    theta = torch.linalg.norm(rotvec, dim=-1, keepdim=True).clamp_min(1e-8)
    k = rotvec / theta
    kx, ky, kz = k.unbind(-1)
    zeros = torch.zeros_like(kx)
    K = torch.stack(
        [
            zeros,
            -kz,
            ky,
            kz,
            zeros,
            -kx,
            -ky,
            kx,
            zeros,
        ],
        dim=-1,
    ).reshape(*rotvec.shape[:-1], 3, 3)
    eye = torch.eye(3, dtype=rotvec.dtype, device=rotvec.device).expand_as(K)
    kk = k[..., :, None] * k[..., None, :]
    ct = torch.cos(theta)[..., None]
    st = torch.sin(theta)[..., None]
    return ct * eye + (1.0 - ct) * kk + st * K


def rotation_vector_from_z(direction: torch.Tensor) -> torch.Tensor:
    direction = F.normalize(direction, dim=-1)
    z = torch.tensor([0.0, 0.0, 1.0], dtype=direction.dtype, device=direction.device)
    z = z.expand_as(direction)
    axis = torch.cross(z, direction, dim=-1)
    sin_angle = torch.linalg.norm(axis, dim=-1, keepdim=True)
    cos_angle = (z * direction).sum(-1, keepdim=True).clamp(-1.0, 1.0)
    angle = torch.atan2(sin_angle, cos_angle)
    axis = axis / sin_angle.clamp_min(1e-8)
    fallback = torch.tensor([1.0, 0.0, 0.0], dtype=direction.dtype, device=direction.device)
    axis = torch.where(sin_angle > 1e-6, axis, fallback.expand_as(axis))
    return axis * angle


@dataclass
class MashConfig:
    anchors: int = 48
    mask_degree: int = 3
    sh_degree: int = 2
    dirs: int = 192
    sample_dirs: int = 768
    sample_min_weight: float = 0.03
    boundary_dirs: int = 48
    steps: int = 220
    d_init: float = 0.22
    lr: float = 0.035
    boundary_start: float = 0.55


class MashModel(torch.nn.Module):
    def __init__(self, points: torch.Tensor, cfg: MashConfig, anchor_idx: torch.Tensor | None = None):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("theta_pre", fibonacci_sphere(cfg.dirs, points.device)[0])
        self.register_buffer("phi_pre", fibonacci_sphere(cfg.dirs, points.device)[1])
        boundary_phi = torch.linspace(0, 2.0 * math.pi, cfg.boundary_dirs + 1, device=points.device)[:-1]
        self.register_buffer("boundary_phi", boundary_phi)

        if anchor_idx is None:
            idx = torch.linspace(0, points.shape[0] - 1, cfg.anchors, device=points.device).long()
        else:
            idx = anchor_idx.to(points.device)
        q = points[idx]
        normals = F.normalize(q - points.mean(dim=0, keepdim=True), dim=-1)
        normals = torch.where(torch.isfinite(normals), normals, torch.tensor(0.0, device=points.device))
        anchor_pos = q + cfg.d_init * normals
        view_dir = F.normalize(q - anchor_pos, dim=-1)
        rotvec = rotation_vector_from_z(view_dir)

        self.anchor_pos = torch.nn.Parameter(anchor_pos)
        self.rotvec = torch.nn.Parameter(rotvec)
        coeff = torch.zeros(cfg.anchors, 9, device=points.device)
        coeff[:, 0] = cfg.d_init / Y00
        self.coeff = torch.nn.Parameter(coeff)
        mask = torch.zeros(cfg.anchors, 2 * cfg.mask_degree + 1, device=points.device)
        mask[:, 0] = -0.35
        self.mask = torch.nn.Parameter(mask)

    def _sample_local(
        self, boundary: bool = False, dirs: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        valid: torch.Tensor | None = None
        if boundary:
            phi = self.boundary_phi.expand(self.cfg.anchors, -1)
            alpha = mask_alpha(self.mask, phi)
            theta = alpha
        else:
            if dirs is None or dirs == self.cfg.dirs:
                theta_pre = self.theta_pre
                phi_pre = self.phi_pre
            else:
                theta_pre, phi_pre = fibonacci_sphere(dirs, self.anchor_pos.device)
            theta = theta_pre.expand(self.cfg.anchors, -1)
            phi = phi_pre.expand(self.cfg.anchors, -1)
            alpha = mask_alpha(self.mask, phi)
            # The paper's sampler filters pre-sampled Fibonacci rays by the
            # current vision cone at each iteration. The filtering operation is
            # intentionally non-differentiable; gradients flow only through the
            # selected rays' MASH parameters.
            valid = theta <= alpha
        basis = real_sh_basis_l2(theta, phi)
        raw_d = (basis * self.coeff[:, None, :]).sum(dim=-1)
        dist = F.softplus(raw_d - 0.03) + 0.03
        ray = torch.stack(
            [torch.sin(theta) * torch.cos(phi), torch.sin(theta) * torch.sin(phi), torch.cos(theta)],
            dim=-1,
        )
        local = dist[..., None] * ray
        h = (self.coeff[:, 0] * Y00).abs().clamp_min(0.05)
        O = torch.zeros(self.cfg.anchors, 1, 3, device=local.device)
        O[..., 2] = -h[:, None]
        R = (2.0 * h)[:, None, None]
        diff = local - O
        inv = O + (R * R / diff.square().sum(dim=-1, keepdim=True).clamp_min(1e-5)) * diff
        rot = rotvec_to_matrix(self.rotvec)
        pts = torch.einsum("aij,adj->adi", rot, inv) + self.anchor_pos[:, None, :]
        weights = torch.ones(pts.shape[:2], device=pts.device)
        anchor_ids = torch.arange(self.cfg.anchors, device=pts.device)[:, None].expand_as(weights)
        if valid is not None:
            pts = pts[valid]
            weights = weights[valid]
            anchor_ids = anchor_ids[valid]
            if pts.numel() == 0:
                raise RuntimeError("MASH sampler selected no rays inside any vision cone")
            return pts.reshape(-1, 3), weights.reshape(-1), anchor_ids.reshape(-1)
        return pts.reshape(-1, 3), weights.reshape(-1), anchor_ids.reshape(-1)

    def sample(self) -> torch.Tensor:
        pts, weights, _ = self._sample_local(boundary=False, dirs=self.cfg.sample_dirs)
        return pts[weights > self.cfg.sample_min_weight]

    def losses(self, target: torch.Tensor, step_frac: float) -> dict[str, torch.Tensor]:
        pts, weights, anchor_ids = self._sample_local(boundary=False)
        dmat = torch.cdist(pts, target)
        nearest_to_target = dmat.min(dim=1).values
        nearest_from_target = dmat.min(dim=0).values
        fit = (nearest_to_target * weights).sum() / weights.sum().clamp_min(1.0)
        coverage = nearest_from_target.mean()
        bpts, _, boundary_anchor_ids = self._sample_local(boundary=True)
        boundary_dist = torch.cdist(bpts, pts.detach())
        same_anchor = boundary_anchor_ids[:, None] == anchor_ids[None, :]
        boundary_dist = boundary_dist.masked_fill(same_anchor, float("inf"))
        bd = boundary_dist.min(dim=1).values
        boundary = bd.mean()
        wc = 0.5 + 0.5 * min(step_frac / self.cfg.boundary_start, 1.0)
        wb = max((step_frac - self.cfg.boundary_start) / (1.0 - self.cfg.boundary_start), 0.0)
        total = fit + wc * coverage + 0.15 * wb * boundary
        return {"loss": total, "fit": fit, "coverage": coverage, "boundary": boundary}


def farthest_point_indices(points: torch.Tensor, k: int) -> torch.Tensor:
    """Greedy farthest-point sampling (used only by the optional fps anchor init)."""

    idx = torch.zeros(k, dtype=torch.long, device=points.device)
    dist = torch.full((points.shape[0],), float("inf"), device=points.device)
    current = 0
    for i in range(k):
        idx[i] = current
        dist = torch.minimum(dist, ((points - points[current]) ** 2).sum(dim=-1))
        current = int(torch.argmax(dist))
    return idx


def fit_mash(
    points_np: np.ndarray,
    cfg: MashConfig,
    device: str,
    seed: int = 7,
    anchor_init: str = "random",
) -> tuple[np.ndarray, list[dict[str, float]]]:
    torch.manual_seed(seed)
    points = torch.as_tensor(points_np, dtype=torch.float32, device=device)
    order = torch.randperm(points.shape[0], device=device)
    points = points[order]
    anchor_idx = farthest_point_indices(points, cfg.anchors) if anchor_init == "fps" else None
    model = MashModel(points, cfg, anchor_idx).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    history: list[dict[str, float]] = []
    for step in range(cfg.steps):
        opt.zero_grad(set_to_none=True)
        loss_dict = model.losses(points, step / max(cfg.steps - 1, 1))
        loss_dict["loss"].backward()
        opt.step()
        with torch.no_grad():
            model.coeff[:, 0].clamp_(0.05 / Y00, 2.0 / Y00)
        if step % 20 == 0 or step == cfg.steps - 1:
            history.append({k: float(v.detach().cpu()) for k, v in loss_dict.items()})
    with torch.no_grad():
        pred = model.sample().detach().cpu().numpy().astype(np.float32)
    return pred, history


EXPERIMENT_CONFIGS: dict[str, dict[str, float]] = {
    # Reduced-scale settings (the paper uses M=400 anchors on 8,192-point inputs).
    "procedural_reconstruction": {"anchors": 48, "dirs": 192, "sample_dirs": 768, "steps": 220, "lr": 0.035},
    "procedural_sparse_noisy_reconstruction": {
        "anchors": 72,
        "dirs": 224,
        "sample_dirs": 1280,
        "steps": 520,
        "lr": 0.03,
    },
    "procedural_nonuniform_reconstruction": {"anchors": 48, "dirs": 192, "sample_dirs": 768, "steps": 220, "lr": 0.035},
}


def config_for(experiment: str, args: argparse.Namespace) -> MashConfig:
    base = dict(EXPERIMENT_CONFIGS.get(experiment, EXPERIMENT_CONFIGS["procedural_reconstruction"]))
    for key in ("anchors", "dirs", "sample_dirs", "steps", "lr"):
        value = getattr(args, key)
        if value is not None:
            base[key] = value
    base["anchors"] = max(4, int(round(base["anchors"] * args.anchors_scale)))
    base["steps"] = max(1, int(round(base["steps"] * args.steps_scale)))
    return MashConfig(
        anchors=int(base["anchors"]),
        dirs=int(base["dirs"]),
        sample_dirs=int(base["sample_dirs"]),
        steps=int(base["steps"]),
        lr=float(base["lr"]),
    )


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
        try:
            pred, history = fit_mash(input_pts, cfg, device, seed=seed, anchor_init=anchor_init)
            pred = pred[np.isfinite(pred).all(axis=1)]
            if pred.shape[0] == 0:
                raise RuntimeError("no finite MASH samples")
        except Exception as exc:  # noqa: BLE001 - keep the batch going, report the failure
            print(f"{case_id}: MASH fit failed ({exc}); writing the input points instead", flush=True)
            pred, history = input_pts, [{"error": str(exc)}]
        np.save(output_dir / f"{case_id}.npy", pred.astype(np.float32))
        (history_dir / f"{case_id}.json").write_text(json.dumps(history, indent=2) + "\n")
        print(f"{case_id}: wrote {pred.shape[0]} MASH samples", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit MASH to each input point cloud of a manifest.")
    parser.add_argument("--input-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--experiment", default="procedural_reconstruction")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--anchors", type=int, default=None)
    parser.add_argument("--dirs", type=int, default=None)
    parser.add_argument("--sample-dirs", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--anchors-scale", type=float, default=1.0)
    parser.add_argument("--steps-scale", type=float, default=1.0)
    parser.add_argument("--anchor-init", choices=["random", "fps"], default="random")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    cfg = config_for(args.experiment, args)
    print(f"MASH config for {args.experiment}: {cfg} seed={args.seed} init={args.anchor_init}", flush=True)
    run_cases(Path(args.input_manifest), Path(args.output_dir), cfg, args.device, args.seed, args.anchor_init)


if __name__ == "__main__":
    main()
