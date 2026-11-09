"""Audit-only MASH variants (not part of the gym's reference).

Each kind uses the ordinary method interface (input manifest in, <id>.npy out)
and the unchanged paper-scale MASH fit from method/mash.py (paper settings,
seed 7), optionally adding a simple input-only pre- or post-processing step
that a future agent might try:

* ``plain``          the reference fit itself (a determinism check against the
                     ``mash`` run scored through scripts/evaluate_test.sh);
* ``prune``          drop returned patch samples that are farther from every
                     input point than 1.5x the local input-neighbourhood radius
                     (distance from the nearest input point to its 6th
                     neighbour): removes stray patch flaps, keeps gap filling;
* ``denoise_input``  project every input point onto the PCA plane of its 16
                     nearest input neighbours before fitting MASH;
* ``denoise_prune``  both.

Fits are cached under outputs/hardening/_fitcache/ keyed by a hash of the
fitted point cloud, so ``prune`` reuses the ``plain`` fit and
``denoise_prune`` the ``denoise_input`` fit when they run after them.  Only
input points are ever read.  Device: $MASH_DEVICE, else cuda if available.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

WORKSPACE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKSPACE))

import torch  # noqa: E402

from method import mash  # noqa: E402

CACHE = WORKSPACE / "outputs" / "hardening" / "_fitcache"
SEED = 7


def pca_project(x: np.ndarray, k: int = 16) -> np.ndarray:
    _, idx = cKDTree(x).query(x, k=k + 1)
    neigh = x[idx].astype(np.float64)
    mu = neigh.mean(axis=1)
    c = neigh - mu[:, None, :]
    _, vecs = np.linalg.eigh(np.einsum("nki,nkj->nij", c, c))
    n = vecs[:, :, 0]
    return (x - ((x - mu) * n).sum(axis=1, keepdims=True) * n).astype(np.float32)


def prune(pred: np.ndarray, x: np.ndarray, k: int = 6, factor: float = 1.5) -> np.ndarray:
    tree = cKDTree(x)
    radius = tree.query(x, k=k + 1)[0][:, -1]
    dist, idx = tree.query(pred, k=1)
    keep = dist <= factor * radius[idx]
    return pred[keep] if keep.any() else pred


def cached_fit(x: np.ndarray, device: str) -> np.ndarray:
    key = hashlib.sha1(np.ascontiguousarray(x, dtype=np.float32).tobytes()).hexdigest()
    path = CACHE / f"{key}_seed{SEED}.npy"
    if path.is_file():
        return np.load(path)
    pred, _ = mash.fit_mash(x, mash.MashConfig(), device, seed=SEED)
    pred = pred[np.isfinite(pred).all(axis=1)].astype(np.float32)
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp.npy")
    np.save(tmp, pred)
    tmp.rename(path)
    return pred


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", required=True, choices=["plain", "prune", "denoise_input", "denoise_prune"])
    parser.add_argument("--input-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--experiment", default=None)
    args = parser.parse_args()
    device = os.environ.get("MASH_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for case in json.loads(Path(args.input_manifest).read_text())["cases"]:
        x = np.load(case["input"]).astype(np.float32)
        fit_on = pca_project(x) if args.kind.startswith("denoise") else x
        pred = cached_fit(fit_on, device)
        if args.kind.endswith("prune"):
            pred = prune(pred, fit_on)
        np.save(out / f"{case['id']}.npy", pred.astype(np.float32))
        print(f"{case['id']}: {len(pred)} points", flush=True)


if __name__ == "__main__":
    main()
