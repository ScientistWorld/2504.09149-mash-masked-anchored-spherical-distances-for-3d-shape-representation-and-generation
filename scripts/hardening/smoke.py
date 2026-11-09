"""Fast fail-early checks of the generators, metrics and methods (runs first in the job)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKSPACE))

from data import procedural_shapes as ps  # noqa: E402
from eval.test import metrics as test_metrics  # noqa: E402
from eval.test import shapes as test_shapes  # noqa: E402
from eval.train import metrics as train_metrics  # noqa: E402


def check_case(case: dict, experiment: str) -> None:
    cfg = ps.EXPERIMENTS[experiment]
    x, t = case["input"], case["target"]
    assert x.shape == (cfg["n_input"], 3) and x.dtype == np.float32, x.shape
    assert t.shape == (ps.TARGET_POINTS, 3) and t.dtype == np.float32, t.shape
    assert np.isfinite(x).all() and np.isfinite(t).all()
    r = np.linalg.norm(t, axis=1)
    assert abs(r.max() - 1.0) < 1e-4, r.max()
    assert np.linalg.norm(x, axis=1).max() < 1.3


def main() -> None:
    t0 = time.time()
    kinds = {}
    for experiment in ps.EXPERIMENTS:
        for index in range(3):
            start = time.time()
            case = ps.make_case(ps.case_entropy(experiment, index), experiment)
            check_case(case, experiment)
            print(f"train-gen {experiment} #{index}: {time.time() - start:.2f}s", flush=True)
        test_cases = test_shapes.build_cases(experiment, n_cases=2)
        for case in test_cases:
            check_case(case, experiment)
        a = ps.make_case(test_shapes.case_entropy(experiment, 0), experiment)
        assert np.array_equal(a["target"], test_cases[0]["target"]), "test generator diverged from train generator code"
        b = ps.make_case(ps.case_entropy(experiment, 0), experiment)
        assert not np.array_equal(a["target"], b["target"])
    rng = np.random.default_rng(0)
    for i in range(200):
        for prim in ps.random_shape(rng):
            kinds[prim["kind"]] = kinds.get(prim["kind"], 0) + 1
    print("primitive counts over 200 random shapes:", kinds, flush=True)

    case = ps.make_case(ps.case_entropy("procedural_reconstruction", 0), "procedural_reconstruction")
    t = case["target"]
    for metrics in (train_metrics, test_metrics):
        start = time.time()
        perfect = metrics.case_metrics(t, t)
        # a perfect reconstruction is only limited by the evaluation sampling floor
        assert perfect["chamfer_l1"] < 0.006 and perfect["fscore"] > 0.9, perfect
        dup = metrics.case_metrics(np.tile(t[:50000], (4, 1)), t)
        single = metrics.case_metrics(t[:50000], t)
        assert abs(dup["chamfer_l1"] - single["chamfer_l1"]) < 1e-12, (dup, single)
        copied = metrics.case_metrics(case["input"], t)
        print(f"metrics perfect={perfect}\n        copied-input={copied}\n        ({time.time() - start:.2f}s)", flush=True)
        far = metrics.case_metrics(np.concatenate([t[:4000], np.full((5, 3), 1e9)]), t)
        assert far["hausdorff"] <= metrics.DIST_CLIP + 1e-9, far

    from baseline.disk_splat import splat

    s = splat(case["input"])
    print("disk splat:", s.shape, train_metrics.case_metrics(s, t), flush=True)

    import torch

    from method import mash

    from dataclasses import replace

    cfg = replace(mash.MashConfig(), max_steps=60, stage1_min_steps=10, stage1_max_steps=20, wc_ramp_steps=10, wb_ramp_steps=10)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    start = time.time()
    pred, info = mash.fit_mash(case["input"], cfg, device)
    assert info["stage2_start"] is not None, info
    pred_fps, _ = mash.fit_mash(case["input"], replace(cfg, boundary_to="patch"), device, seed=11, anchor_init="fps")
    print(f"mash 60-step fits on {device}: {pred.shape}, {pred_fps.shape} ({time.time() - start:.1f}s)", flush=True)
    print(f"smoke OK in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
