"""Procedural point-cloud data for the MASH reconstruction benchmark.

The paper evaluates on ShapeNet-V2, which is too large to make the first
reproduction self-contained. These deterministic shapes preserve the relevant
problem: reconstruct a clean 3D surface from an unoriented sparse/noisy point
cloud, including curved, high-genus, and disconnected surfaces.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def sample_sphere(n: int, seed: int = 0) -> np.ndarray:
    rng = _rng(seed)
    u = rng.random(n)
    v = rng.random(n)
    theta = np.arccos(1.0 - 2.0 * u)
    phi = 2.0 * np.pi * v
    pts = np.column_stack(
        [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)]
    )
    return pts.astype(np.float32)


def sample_torus(n: int, seed: int = 0, major: float = 0.72, minor: float = 0.25) -> np.ndarray:
    rng = _rng(seed)
    u = rng.random(n) * 2.0 * np.pi
    v = rng.random(n) * 2.0 * np.pi
    x = (major + minor * np.cos(v)) * np.cos(u)
    y = (major + minor * np.cos(v)) * np.sin(u)
    z = minor * np.sin(v)
    pts = np.column_stack([x, y, z])
    pts /= np.max(np.linalg.norm(pts, axis=1))
    return pts.astype(np.float32)


def sample_double_sphere(n: int, seed: int = 0) -> np.ndarray:
    rng = _rng(seed)
    n1 = n // 2
    n2 = n - n1
    left = sample_sphere(n1, seed + 11) * 0.46 + np.array([-0.43, 0.0, 0.0])
    right = sample_sphere(n2, seed + 23) * 0.34 + np.array([0.48, 0.02, 0.0])
    pts = np.concatenate([left, right], axis=0)
    rng.shuffle(pts)
    return pts.astype(np.float32)


SHAPES = {
    "sphere": sample_sphere,
    "torus": sample_torus,
    "double_sphere": sample_double_sphere,
}


def make_case(name: str, n_input: int, n_target: int, noise: float, seed: int) -> dict[str, np.ndarray]:
    clean = SHAPES[name](n_target, seed)
    idx = _rng(seed + 101).choice(n_target, size=n_input, replace=n_input > n_target)
    sparse = clean[idx].copy()
    if noise > 0:
        sparse += _rng(seed + 202).normal(scale=noise, size=sparse.shape).astype(np.float32)
    return {"input": sparse.astype(np.float32), "target": clean.astype(np.float32)}


def write_dataset(
    out_dir: Path,
    shapes: list[str],
    n_input: int = 384,
    n_target: int = 4096,
    noise: float = 0.015,
    seed: int = 123,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"cases": []}
    for i, name in enumerate(shapes):
        case = make_case(name, n_input=n_input, n_target=n_target, noise=noise, seed=seed + i * 17)
        input_path = out_dir / f"{name}_input.npy"
        target_path = out_dir / f"{name}_target.npy"
        np.save(input_path, case["input"])
        np.save(target_path, case["target"])
        manifest["cases"].append(
            {"name": name, "input": str(input_path), "target": str(target_path)}
        )
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="data/generated/core")
    parser.add_argument("--shapes", nargs="+", default=["sphere", "torus", "double_sphere"])
    parser.add_argument("--n-input", type=int, default=384)
    parser.add_argument("--n-target", type=int, default=4096)
    parser.add_argument("--noise", type=float, default=0.015)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    manifest = write_dataset(
        Path(args.out_dir), args.shapes, args.n_input, args.n_target, args.noise, args.seed
    )
    print(manifest)


if __name__ == "__main__":
    main()
