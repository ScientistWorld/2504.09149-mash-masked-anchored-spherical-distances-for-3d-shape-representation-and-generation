"""Shortcut "methods" used to audit the hardened gym (not real reconstructions).

Each kind uses the ordinary method interface (input manifest in, <id>.npy out)
so it can be pushed through the unchanged train and held-out evaluators.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKSPACE))


def _cases(manifest_path: str) -> list[dict]:
    return json.loads(Path(manifest_path).read_text())["cases"]


def _run_mash(manifest: str, out_dir: Path, experiment: str) -> None:
    import torch

    from method import mash

    ns = argparse.Namespace(
        anchors=None, dirs=None, sample_dirs=None, steps=None, lr=None, anchors_scale=1.0, steps_scale=1.0
    )
    cfg = mash.config_for(experiment, ns)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mash.run_cases(Path(manifest), out_dir, cfg, device, seed=7, anchor_init="random")


def _candidate_bank(experiment: str, extra: int = 160) -> list[np.ndarray]:
    from data import procedural_shapes as ps

    entropies = [ps.case_entropy(experiment, i) for i in range(ps.SPLIT_CASES)]
    entropies += [[ps.SPLIT_SEED + 1, ps.EXPERIMENT_INDEX[experiment], i] for i in range(extra)]
    return [ps.make_case(ent, experiment)["target"] for ent in entropies]


def _one_sided(x: np.ndarray, cand: np.ndarray) -> float:
    d2 = (x * x).sum(1)[:, None] + (cand * cand).sum(1)[None, :] - 2.0 * x @ cand.T
    return float(np.sqrt(np.maximum(d2.min(axis=1), 0.0)).mean())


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

    if kind in ("duplicate_x4", "duplicate_jitter_x8"):
        _run_mash(args.input_manifest, out, args.experiment)
        rng = np.random.default_rng(0)
        for case in cases:
            path = out / f"{case['id']}.npy"
            pred = np.load(path)
            if kind == "duplicate_x4":
                pred = np.tile(pred, (4, 1))
            else:
                reps = np.tile(pred, (8, 1))
                pred = reps + rng.normal(scale=0.003, size=reps.shape)
            np.save(path, pred.astype(np.float32))
        return

    if kind == "generator_retrieval":
        bank = _candidate_bank(args.experiment)
        sub_rng = np.random.default_rng(0)
        subs = [c[sub_rng.choice(len(c), size=2048, replace=False)].astype(np.float64) for c in bank]
        for case in cases:
            x = np.load(case["input"]).astype(np.float64)
            best = int(np.argmin([_one_sided(x, s) for s in subs]))
            np.save(out / f"{case['id']}.npy", bank[best])
        return

    for index, case in enumerate(cases):
        cid = case["id"]
        x = np.load(case["input"]).astype(np.float32)
        if kind == "constant":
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
            pred = np.concatenate([x] + [x + rng.normal(scale=0.05, size=x.shape) for _ in range(8)])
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
