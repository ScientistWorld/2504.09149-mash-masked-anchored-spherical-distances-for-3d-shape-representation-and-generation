"""Procedural composite-shape generator for the visible (train) split.

Each case is a random solid built as the union of 1-4 primitives drawn from a
mixed vocabulary: ellipsoids, boxes (including thin plates), tori (genus one),
closed cylinders (including thin rods) and free-form "blobs" (star-shaped
surfaces with random smooth bumps).  Primitives are placed with random poses,
so shapes have sharp edges, thin parts, holes and sometimes several
disconnected components.

The clean target is a dense uniform sample of the boundary of the union.  The
observed input is a separate, much sparser sample of the same surface with
Gaussian noise; in the non-uniform condition the input density additionally
varies strongly across the shape.  Both arrays are expressed in a normalized
frame (bounding-box centre at the origin, farthest target point at radius 1).

This module is method-agnostic.  It produces only the visible train split; the
held-out evaluation cases are generated elsewhere from seeds that are not part
of this file.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


# Generator version 6: paper-scale inputs (8,192 points as in the paper's
# reconstruction benchmark; 1,024 in the sparse condition), bbox-relative noise,
# a dense clean target (2^17 points) so that distances at the 0.01 F-score
# threshold are resolved, and (new in version 6) a random smooth space warp of
# every composite, so that surfaces are free-form rather than exact primitives.
GENERATOR_VERSION = 6
TARGET_POINTS = 131072

EXPERIMENTS = {
    "procedural_reconstruction": {"n_input": 8192, "noise": 0.002, "nonuniform": False},
    "procedural_noisy_reconstruction": {"n_input": 8192, "noise": 0.005, "nonuniform": False},
    "procedural_sparse_reconstruction": {"n_input": 1024, "noise": 0.002, "nonuniform": False},
    "procedural_nonuniform_reconstruction": {"n_input": 8192, "noise": 0.002, "nonuniform": True},
}
EXPERIMENT_INDEX = {name: index for index, name in enumerate(EXPERIMENTS)}

# Non-uniform condition: acceptance probability floor + (1 - floor) * sigmoid(sharpness * <x, d>)
DENSITY_FLOOR = 0.03
DENSITY_SHARPNESS = 6.0

# Smooth random warp of every composite: x -> x + sum_k a_k sin(<w_k, x> + phi_k).
# sum_k |a_k| |w_k| = WARP_LIPSCHITZ < 1 makes the map a diffeomorphism, so the
# warped boundary is still the closed surface of a solid (no folds or
# self-intersections), but its faces bend and no part is a closed-form primitive.
WARP_TERMS = 12
WARP_FREQUENCY = (2.0, 5.0)
WARP_LIPSCHITZ = 0.6

KINDS = ("ellipsoid", "box", "torus", "cylinder", "blob")
KIND_PROBS = np.array([0.22, 0.22, 0.18, 0.18, 0.20])

# Visible train split.
SPLIT_SEED = 20250415
SPLIT_CASES = 24
CASE_PREFIX = "train"


# ---------------------------------------------------------------------------
# Random helpers
# ---------------------------------------------------------------------------


def _random_direction(rng: np.random.Generator, n: int | None = None) -> np.ndarray:
    size = (1 if n is None else n, 3)
    v = rng.normal(size=size)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v[0] if n is None else v


def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ]
    )


# ---------------------------------------------------------------------------
# Primitives (local frame)
# ---------------------------------------------------------------------------


def _blob_radius(params: dict, dirs: np.ndarray) -> np.ndarray:
    cos = dirs @ params["bump_dirs"].T
    bump = (params["amps"][None, :] * np.exp(params["kappas"][None, :] * (cos - 1.0))).sum(axis=1)
    return params["scale"] * np.maximum(1.0 + bump, 0.35)


def _blob_mesh(params: dict, n_theta: int = 48, n_phi: int = 96):
    theta = np.linspace(0.0, np.pi, n_theta + 1)
    phi = np.linspace(0.0, 2.0 * np.pi, n_phi + 1)[:-1]
    tt, pp = np.meshgrid(theta, phi, indexing="ij")
    dirs = np.stack([np.sin(tt) * np.cos(pp), np.sin(tt) * np.sin(pp), np.cos(tt)], axis=-1).reshape(-1, 3)
    verts = dirs * _blob_radius(params, dirs)[:, None]
    ii, jj = np.meshgrid(np.arange(n_theta), np.arange(n_phi), indexing="ij")
    jn = (jj + 1) % n_phi
    v00 = ii * n_phi + jj
    v10 = (ii + 1) * n_phi + jj
    v11 = (ii + 1) * n_phi + jn
    v01 = ii * n_phi + jn
    tris = np.concatenate(
        [np.stack([v00, v10, v11], axis=-1).reshape(-1, 3), np.stack([v00, v11, v01], axis=-1).reshape(-1, 3)]
    )
    a, b, c = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    return verts, tris, areas


def _area(prim: dict) -> float:
    kind, p = prim["kind"], prim["params"]
    if kind == "ellipsoid":
        a, b, c = p["radii"]
        e = 1.6075
        return float(4.0 * np.pi * (((a * b) ** e + (a * c) ** e + (b * c) ** e) / 3.0) ** (1.0 / e))
    if kind == "box":
        hx, hy, hz = p["half"]
        return float(8.0 * (hx * hy + hy * hz + hx * hz))
    if kind == "torus":
        return float(4.0 * np.pi * np.pi * p["major"] * p["minor"])
    if kind == "cylinder":
        r, h = p["radius"], p["half_height"]
        return float(2.0 * np.pi * r * 2.0 * h + 2.0 * np.pi * r * r)
    if kind == "blob":
        return float(_blob_mesh(p)[2].sum())
    raise ValueError(kind)


def _sample_local(prim: dict, n: int, rng: np.random.Generator) -> np.ndarray:
    """Uniform-by-area samples on one primitive surface (local frame)."""

    kind, p = prim["kind"], prim["params"]
    if n <= 0:
        return np.zeros((0, 3))
    if kind == "ellipsoid":
        radii = p["radii"]
        a, b, c = radii
        wmax = max(b * c, a * c, a * b)
        chunks, count = [], 0
        while count < n:
            u = _random_direction(rng, 2 * n + 16)
            w = np.sqrt((b * c * u[:, 0]) ** 2 + (a * c * u[:, 1]) ** 2 + (a * b * u[:, 2]) ** 2)
            keep = rng.random(len(u)) * wmax < w
            chunks.append(u[keep] * radii)
            count += int(keep.sum())
        return np.concatenate(chunks)[:n]
    if kind == "box":
        half = p["half"]
        hx, hy, hz = half
        face_area = np.array([hy * hz, hy * hz, hx * hz, hx * hz, hx * hy, hx * hy])
        face = rng.choice(6, size=n, p=face_area / face_area.sum())
        pts = rng.uniform(-1.0, 1.0, size=(n, 3)) * half
        axis = face // 2
        sign = np.where(face % 2 == 0, 1.0, -1.0)
        pts[np.arange(n), axis] = sign * half[axis]
        return pts
    if kind == "torus":
        major, minor = p["major"], p["minor"]
        chunks, count = [], 0
        while count < n:
            m = 2 * n + 16
            u = rng.uniform(0.0, 2.0 * np.pi, m)
            v = rng.uniform(0.0, 2.0 * np.pi, m)
            keep = rng.random(m) * (major + minor) < (major + minor * np.cos(v))
            u, v = u[keep], v[keep]
            ring = major + minor * np.cos(v)
            chunks.append(np.stack([ring * np.cos(u), ring * np.sin(u), minor * np.sin(v)], axis=1))
            count += int(keep.sum())
        return np.concatenate(chunks)[:n]
    if kind == "cylinder":
        r, h = p["radius"], p["half_height"]
        part_area = np.array([2.0 * np.pi * r * 2.0 * h, np.pi * r * r, np.pi * r * r])
        part = rng.choice(3, size=n, p=part_area / part_area.sum())
        angle = rng.uniform(0.0, 2.0 * np.pi, n)
        rad = np.where(part == 0, r, r * np.sqrt(rng.random(n)))
        z = np.where(part == 0, rng.uniform(-h, h, n), np.where(part == 1, h, -h))
        return np.stack([rad * np.cos(angle), rad * np.sin(angle), z], axis=1)
    if kind == "blob":
        verts, tris, areas = _blob_mesh(p)
        tri = rng.choice(len(tris), size=n, p=areas / areas.sum())
        r1 = np.sqrt(rng.random(n))[:, None]
        r2 = rng.random(n)[:, None]
        a, b, c = verts[tris[tri, 0]], verts[tris[tri, 1]], verts[tris[tri, 2]]
        pts = (1.0 - r1) * a + r1 * (1.0 - r2) * b + r1 * r2 * c
        dirs = pts / np.maximum(np.linalg.norm(pts, axis=1, keepdims=True), 1e-12)
        return dirs * _blob_radius(p, dirs)[:, None]
    raise ValueError(kind)


def _inside(prim: dict, local: np.ndarray) -> np.ndarray:
    """Strict interior test in the primitive's local frame."""

    kind, p = prim["kind"], prim["params"]
    if kind == "ellipsoid":
        return ((local / p["radii"]) ** 2).sum(axis=1) < 1.0
    if kind == "box":
        return np.all(np.abs(local) < p["half"], axis=1)
    if kind == "torus":
        ring = np.sqrt(local[:, 0] ** 2 + local[:, 1] ** 2) - p["major"]
        return ring**2 + local[:, 2] ** 2 < p["minor"] ** 2
    if kind == "cylinder":
        return (local[:, 0] ** 2 + local[:, 1] ** 2 < p["radius"] ** 2) & (np.abs(local[:, 2]) < p["half_height"])
    if kind == "blob":
        r = np.linalg.norm(local, axis=1)
        dirs = local / np.maximum(r, 1e-12)[:, None]
        return r < _blob_radius(p, dirs)
    raise ValueError(kind)


def _random_primitive(rng: np.random.Generator, center: np.ndarray) -> dict:
    kind = KINDS[int(rng.choice(len(KINDS), p=KIND_PROBS / KIND_PROBS.sum()))]
    if kind == "ellipsoid":
        params = {"radii": rng.uniform(0.15, 0.5, size=3)}
    elif kind == "box":
        half = rng.uniform(0.1, 0.45, size=3)
        if rng.random() < 0.35:  # thin plate
            half[int(rng.integers(3))] = rng.uniform(0.03, 0.06)
        params = {"half": half}
    elif kind == "torus":
        major = rng.uniform(0.25, 0.5)
        params = {"major": major, "minor": major * rng.uniform(0.2, 0.45)}
    elif kind == "cylinder":
        if rng.random() < 0.35:  # thin rod
            params = {"radius": rng.uniform(0.04, 0.07), "half_height": rng.uniform(0.3, 0.55)}
        else:
            params = {"radius": rng.uniform(0.1, 0.3), "half_height": rng.uniform(0.15, 0.5)}
    else:
        k = int(rng.integers(3, 7))
        params = {
            "scale": rng.uniform(0.25, 0.5),
            "bump_dirs": _random_direction(rng, k),
            "amps": rng.uniform(-0.25, 0.45, size=k),
            "kappas": rng.uniform(2.0, 8.0, size=k),
        }
    return {"kind": kind, "params": params, "rot": _random_rotation(rng), "center": np.asarray(center, float)}


def random_shape(rng: np.random.Generator) -> list[dict]:
    count = int(rng.integers(1, 5))
    prims = []
    for i in range(count):
        center = np.zeros(3) if i == 0 else _random_direction(rng) * rng.uniform(0.2, 0.6)
        prims.append(_random_primitive(rng, center))
    return prims


def random_warp(rng: np.random.Generator) -> dict:
    freq = _random_direction(rng, WARP_TERMS) * rng.uniform(*WARP_FREQUENCY, size=(WARP_TERMS, 1))
    amp = _random_direction(rng, WARP_TERMS) * rng.uniform(0.5, 1.0, size=(WARP_TERMS, 1))
    phase = rng.uniform(0.0, 2.0 * np.pi, size=WARP_TERMS)
    lipschitz = float((np.linalg.norm(amp, axis=1) * np.linalg.norm(freq, axis=1)).sum())
    return {"freq": freq, "amp": amp * (WARP_LIPSCHITZ / lipschitz), "phase": phase}


def apply_warp(points: np.ndarray, warp: dict) -> np.ndarray:
    return points + np.sin(points @ warp["freq"].T + warp["phase"]) @ warp["amp"]


def sample_union_surface(prims: list[dict], n: int, rng: np.random.Generator) -> np.ndarray:
    """Uniform samples on the boundary of the union of primitives (world frame)."""

    areas = np.array([_area(prim) for prim in prims])
    probs = areas / areas.sum()
    chunks: list[np.ndarray] = []
    total = 0
    attempts = 0
    while total < n:
        attempts += 1
        if attempts > 200:
            raise RuntimeError("could not sample the composite surface")
        m = max(2 * (n - total), 1024)
        counts = rng.multinomial(m, probs)
        for idx, (prim, c) in enumerate(zip(prims, counts)):
            if c == 0:
                continue
            world = _sample_local(prim, int(c), rng) @ prim["rot"].T + prim["center"]
            keep = np.ones(len(world), dtype=bool)
            for jdx, other in enumerate(prims):
                if jdx != idx:
                    keep &= ~_inside(other, (world - other["center"]) @ other["rot"])
            chunks.append(world[keep])
            total += int(keep.sum())
    pts = np.concatenate(chunks)
    return pts[rng.permutation(len(pts))[:n]]


def make_case(entropy: list[int], experiment: str) -> dict[str, np.ndarray]:
    """Return {"input": (n_input, 3), "target": (TARGET_POINTS, 3)} float32 arrays."""

    cfg = EXPERIMENTS[experiment]
    # The fifth stream (the warp) leaves the first four, and so the base composite, unchanged.
    shape_ss, target_ss, input_ss, noise_ss, warp_ss = np.random.SeedSequence(entropy).spawn(5)
    prims = random_shape(np.random.default_rng(shape_ss))
    warp = random_warp(np.random.default_rng(warp_ss))

    def surface(n: int, rng: np.random.Generator) -> np.ndarray:
        return apply_warp(sample_union_surface(prims, n, rng), warp)

    target = surface(TARGET_POINTS, np.random.default_rng(target_ss))
    center = 0.5 * (target.min(axis=0) + target.max(axis=0))
    scale = float(np.linalg.norm(target - center, axis=1).max())
    target = (target - center) / scale

    n_input = int(cfg["n_input"])
    rng_in = np.random.default_rng(input_ss)
    if cfg["nonuniform"]:
        direction = _random_direction(rng_in)
        chosen: list[np.ndarray] = []
        count = 0
        while count < n_input:
            pool = (surface(8 * n_input, rng_in) - center) / scale
            prob = DENSITY_FLOOR + (1.0 - DENSITY_FLOOR) / (1.0 + np.exp(-DENSITY_SHARPNESS * (pool @ direction)))
            accepted = pool[rng_in.random(len(pool)) < prob]
            chosen.append(accepted)
            count += len(accepted)
        inputs = np.concatenate(chosen)[:n_input]
    else:
        inputs = (surface(n_input, rng_in) - center) / scale
    inputs = inputs + np.random.default_rng(noise_ss).normal(scale=float(cfg["noise"]) * float(np.linalg.norm(np.ptp(target, axis=0))), size=inputs.shape)
    return {"input": inputs.astype(np.float32), "target": target.astype(np.float32)}


def case_entropy(experiment: str, index: int, seed: int = SPLIT_SEED) -> list[int]:
    return [int(seed), EXPERIMENT_INDEX[experiment], int(index)]


def write_split(out_root: Path, experiments: list[str] | None = None, n_cases: int = SPLIT_CASES) -> list[Path]:
    """Materialize the visible split as .npy files plus one manifest per experiment."""

    manifests = []
    for experiment in experiments or list(EXPERIMENTS):
        out_dir = out_root / experiment
        out_dir.mkdir(parents=True, exist_ok=True)
        cases = []
        for index in range(n_cases):
            case_id = f"{CASE_PREFIX}_{index:03d}"
            case = make_case(case_entropy(experiment, index), experiment)
            input_path = out_dir / f"{case_id}_input.npy"
            target_path = out_dir / f"{case_id}_target.npy"
            np.save(input_path, case["input"])
            np.save(target_path, case["target"])
            cases.append({"id": case_id, "input": str(input_path), "target": str(target_path)})
        manifest = out_dir / "manifest.json"
        manifest.write_text(
            json.dumps(
                {"experiment": experiment, "generator_version": GENERATOR_VERSION, "cases": cases}, indent=2
            )
            + "\n"
        )
        manifests.append(manifest)
    return manifests


def split_is_current(out_root: Path, experiment: str) -> bool:
    """True if the materialized split exists and was written by this generator version."""

    manifest = Path(out_root) / experiment / "manifest.json"
    if not manifest.is_file():
        return False
    try:
        payload = json.loads(manifest.read_text())
    except json.JSONDecodeError:
        return False
    return payload.get("generator_version") == GENERATOR_VERSION and len(payload.get("cases", [])) == SPLIT_CASES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-root", default="data/generated/train")
    parser.add_argument("--experiments", nargs="+", default=list(EXPERIMENTS))
    parser.add_argument("--n-cases", type=int, default=SPLIT_CASES)
    parser.add_argument("--force", action="store_true", help="regenerate even if manifests exist")
    args = parser.parse_args()
    out_root = Path(args.out_root)
    todo = [exp for exp in args.experiments if args.force or not split_is_current(out_root, exp)]
    if todo:
        for manifest in write_split(out_root, todo, args.n_cases):
            print(manifest)
    if not todo:
        print(f"train split already present under {out_root}")


if __name__ == "__main__":
    main()
