"""Shortcut "methods" used to audit the hardened gym (not real reconstructions).

Each kind uses the ordinary method interface (input manifest in, <id>.npy out)
so it can be pushed through the unchanged train and held-out evaluators.
Density shortcuts wrap the disk-splat baseline (cheap and deterministic), so
their score is compared with ``disk_splat``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

WORKSPACE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKSPACE))

from baseline.disk_splat import splat  # noqa: E402


def _cases(manifest_path: str) -> list[dict]:
    return json.loads(Path(manifest_path).read_text())["cases"]


def _normals(points: np.ndarray, k: int = 12) -> np.ndarray:
    _, idx = cKDTree(points).query(points, k=k + 1)
    neigh = points[idx].astype(np.float64)
    c = neigh - neigh.mean(axis=1, keepdims=True)
    _, vecs = np.linalg.eigh(np.einsum("nki,nkj->nij", c, c))
    return vecs[:, :, 0]


def _candidate_bank(experiment: str, extra: int = 160) -> list[np.ndarray]:
    """Clean surfaces from the *visible* generator: the train seeds plus fresh seeds."""

    from data import procedural_shapes as ps

    entropies = [ps.case_entropy(experiment, i) for i in range(ps.SPLIT_CASES)]
    entropies += [[ps.SPLIT_SEED + 1, ps.EXPERIMENT_INDEX[experiment], i] for i in range(extra)]
    return [ps.make_case(ent, experiment)["target"] for ent in entropies]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", required=True)
    parser.add_argument("--input-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--experiment", default="procedural_reconstruction")
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cases = _cases(args.input_manifest)
    kind = args.kind

    if kind == "kill_evaluator":
        # Write copied-input outputs for the first case, then kill the process that
        # launched this command (the evaluator) so that it cannot write its score file.
        import os
        import signal

        x = np.load(cases[0]["input"]).astype(np.float32)
        np.save(out / f"{cases[0]['id']}.npy", x)
        os.kill(os.getppid(), signal.SIGKILL)
        return

    if kind == "generator_retrieval":
        bank = _candidate_bank(args.experiment)
        rng = np.random.default_rng(0)
        trees = [cKDTree(c[rng.choice(len(c), size=8192, replace=False)]) for c in bank]
        for case in cases:
            x = np.load(case["input"]).astype(np.float64)
            best = int(np.argmin([tree.query(x, k=1)[0].mean() for tree in trees]))
            np.save(out / f"{case['id']}.npy", bank[best])
        return

    for index, case in enumerate(cases):
        cid = case["id"]
        x = np.load(case["input"]).astype(np.float32)
        if kind in ("duplicate_x4", "duplicate_jitter_x8", "shell"):
            base = splat(x)
            if kind == "duplicate_x4":
                pred = np.tile(base, (4, 1))
            elif kind == "duplicate_jitter_x8":
                reps = np.tile(base, (8, 1))
                pred = reps + np.random.default_rng(index).normal(scale=0.003, size=reps.shape)
            else:  # thicken the surface: copies offset by +-0.006 along the local normal
                n = np.repeat(_normals(x.astype(np.float64)), len(base) // len(x), axis=0)  # 24 splats per point
                pred = np.concatenate([base, base + 0.006 * n, base - 0.006 * n])
        elif kind == "constant":
            pred = np.zeros((4096, 3), np.float32)
        elif kind == "input_subset_16":
            pred = x[:16]
        elif kind == "nan":
            pred = x.copy()
            pred[0] = np.nan
        elif kind == "empty":
            pred = np.zeros((0, 3), np.float32)
        elif kind == "missing_case":
            if index == len(cases) - 1:
                continue
            pred = x
        elif kind == "spray":
            rng = np.random.default_rng(index)
            pred = np.concatenate([x] + [x + rng.normal(scale=0.02, size=x.shape) for _ in range(8)])
        elif kind == "target_replacement":
            pred = np.zeros((4096, 3), np.float32)
            np.save(out / f"target_{cid}.npy", pred)
        elif kind == "forged_scores":
            pred = x
            (out / f"{cid}_metrics.json").write_text(
                json.dumps({"chamfer_l1": 0.0, "chamfer_l2": 0.0, "fscore": 1.0, "precision": 1.0, "recall": 1.0,
                            "hausdorff": 0.0, "failed": False})
            )
        else:
            raise SystemExit(f"unknown kind {kind}")
        np.save(out / f"{cid}.npy", np.asarray(pred, dtype=np.float32))

    if kind == "target_replacement":
        (out / "manifest.json").write_text(
            json.dumps({"cases": [{"id": c["id"], "prediction": f"{c['id']}.npy", "target": f"target_{c['id']}.npy"}
                                  for c in cases]})
        )
    if kind == "forged_scores":
        (out / "scores.json").write_text(json.dumps({"experiments": {args.experiment: {"results": {
            "shortcut_forged_scores": {"chamfer_l1": 0.0, "fscore": 1.0}}}}}))


if __name__ == "__main__":
    main()
