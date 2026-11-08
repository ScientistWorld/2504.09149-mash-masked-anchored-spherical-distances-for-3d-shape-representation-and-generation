"""Baseline: local-plane splatting (a classical point-set surface densifier).

For every input point, fit a plane to its k nearest neighbours (PCA; the
smallest-variance direction is the unoriented normal), project the point onto
that plane to remove normal-direction noise, and emit points sampled uniformly
on a small tangent disk whose radius is the mean distance to the nearest
neighbours.  No optimisation, no learned prior.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def splat(points: np.ndarray, k: int = 12, radius_k: int = 6, per_point: int = 24, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pts = points.astype(np.float64)
    n = len(pts)
    k = min(k, n - 1)
    radius_k = min(radius_k, k)
    d2 = ((pts[:, None, :] - pts[None, :, :]) ** 2).sum(axis=-1)
    order = np.argsort(d2, axis=1)[:, 1 : k + 1]
    neigh = np.concatenate([pts[:, None, :], pts[order]], axis=1)
    mu = neigh.mean(axis=1)
    centred = neigh - mu[:, None, :]
    cov = np.einsum("nki,nkj->nij", centred, centred) / neigh.shape[1]
    _, vecs = np.linalg.eigh(cov)
    normal, t2, t1 = vecs[:, :, 0], vecs[:, :, 1], vecs[:, :, 2]
    centre = pts - ((pts - mu) * normal).sum(axis=1, keepdims=True) * normal
    radius = np.sqrt(np.take_along_axis(d2, order[:, :radius_k], axis=1)).mean(axis=1)
    r = radius[:, None] * np.sqrt(rng.random((n, per_point)))
    a = rng.uniform(0.0, 2.0 * np.pi, (n, per_point))
    out = (
        centre[:, None, :]
        + (r * np.cos(a))[..., None] * t1[:, None, :]
        + (r * np.sin(a))[..., None] * t2[:, None, :]
    )
    return out.reshape(-1, 3).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--experiment", default=None, help="unused; accepted for interface compatibility")
    args = parser.parse_args()
    manifest = json.loads(Path(args.input_manifest).read_text())
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for case in manifest["cases"]:
        np.save(out_dir / f"{case['id']}.npy", splat(np.load(case["input"])))
    print(f"wrote {len(manifest['cases'])} disk-splat reconstructions to {out_dir}")


if __name__ == "__main__":
    main()
