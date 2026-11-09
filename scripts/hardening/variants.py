"""Audit-only MASH variants (not part of the gym's reference).

Each kind uses the ordinary method interface (input manifest in, <id>.npy out)
and the unchanged paper-scale MASH fit from method/mash.py, adding a simple
pre- or post-processing step that a future agent might try:

* ``prune``          drop returned patch samples farther than 3x the mean input
                     point spacing from every input point (stray patch flaps);
* ``denoise_input``  project every input point onto the PCA plane of its 16
                     nearest input neighbours before fitting MASH.

Device: $MASH_DEVICE, else cuda if available.
"""

from __future__ import annotations

import argparse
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


def mean_spacing(x: np.ndarray) -> float:
    d, _ = cKDTree(x).query(x, k=2)
    return float(d[:, 1].mean())


def pca_project(x: np.ndarray, k: int = 16) -> np.ndarray:
    _, idx = cKDTree(x).query(x, k=k + 1)
    neigh = x[idx].astype(np.float64)
    mu = neigh.mean(axis=1)
    c = neigh - mu[:, None, :]
    _, vecs = np.linalg.eigh(np.einsum("nki,nkj->nij", c, c))
    n = vecs[:, :, 0]
    return (x - ((x - mu) * n).sum(axis=1, keepdims=True) * n).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", required=True, choices=["prune", "denoise_input"])
    parser.add_argument("--input-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--experiment", default=None)
    args = parser.parse_args()
    device = os.environ.get("MASH_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    cfg = mash.MashConfig()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for case in json.loads(Path(args.input_manifest).read_text())["cases"]:
        x = np.load(case["input"]).astype(np.float32)
        if args.kind == "denoise_input":
            pred, _ = mash.fit_mash(pca_project(x), cfg, device, seed=7)
        else:
            pred, _ = mash.fit_mash(x, cfg, device, seed=7)
            dist, _ = cKDTree(x).query(pred, k=1)
            keep = dist <= 3.0 * mean_spacing(x)
            if keep.sum() > 0:
                pred = pred[keep]
        np.save(out / f"{case['id']}.npy", pred.astype(np.float32))
        print(f"{case['id']}: {len(pred)} points", flush=True)


if __name__ == "__main__":
    main()
