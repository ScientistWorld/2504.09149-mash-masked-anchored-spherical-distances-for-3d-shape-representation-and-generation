"""Calibration (one short job): cost and convergence of the paper-scale MASH fit,
baselines and metric sanity on a few *visible train* cases.

Writes notes/hardening/calibration.json.  Metrics at intermediate optimisation
steps are computed here for diagnosis only; the method never sees targets.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKSPACE))

import torch  # noqa: E402

from baseline.disk_splat import splat  # noqa: E402
from data import procedural_shapes as ps  # noqa: E402
from eval.train import metrics as M  # noqa: E402
from method import mash  # noqa: E402

OUT = WORKSPACE / "notes" / "hardening" / "calibration.json"
CHECKPOINTS = {100, 200, 300, 400, 500, 600, 800, 1000, 1250, 1500, 2000, 2500}
KEYS = ("chamfer_l1", "chamfer_l2", "fscore", "precision", "recall", "hausdorff")


def short(m: dict) -> dict:
    return {k: round(float(m[k]), 5) for k in KEYS}


def save(result: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1) + "\n")


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    result: dict = {
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "generation": {},
        "baselines": {},
        "mash": {},
    }
    print("device:", result["device"], flush=True)
    n_cases = 6
    cases: dict[str, list[dict]] = {}
    for exp in ps.EXPERIMENTS:
        cases[exp] = []
        for i in range(n_cases):
            t0 = time.time()
            case = ps.make_case(ps.case_entropy(exp, i), exp)
            gen_s = time.time() - t0
            cases[exp].append(case)
            result["generation"].setdefault(exp, []).append(round(gen_s, 2))
    print("generation seconds:", result["generation"], flush=True)

    for exp, rows in cases.items():
        for i, case in enumerate(rows):
            t0 = time.time()
            perfect = M.case_metrics(case["target"], case["target"])
            t_eval = time.time() - t0
            inp = M.case_metrics(case["input"], case["target"])
            t0 = time.time()
            s = splat(case["input"])
            t_splat = time.time() - t0
            ds = M.case_metrics(s, case["target"])
            result["baselines"].setdefault(exp, []).append(
                {
                    "case": i,
                    "perfect": short(perfect),
                    "input_points": short(inp),
                    "disk_splat": short(ds),
                    "eval_seconds": round(t_eval, 2),
                    "splat_seconds": round(t_splat, 2),
                    "splat_points": int(len(s)),
                }
            )
        print(exp, "input/disk F:", [(r["input_points"]["fscore"], r["disk_splat"]["fscore"]) for r in result["baselines"][exp]], flush=True)
    save(result)

    base = mash.MashConfig()
    plans = [
        ("paper", base, "random", list(cases), n_cases),
        ("paper_long", replace(base, stop_on_converge=False, max_steps=2500), "random", ["procedural_reconstruction"], 2),
        ("lr_x0.5", replace(base, **{k: getattr(base, k) * 0.5 for k in ("lr_position", "lr_rotation", "lr_sh", "lr_mask")}), "random", ["procedural_reconstruction", "procedural_sparse_noisy_reconstruction"], 2),
        ("lr_x2", replace(base, **{k: getattr(base, k) * 2.0 for k in ("lr_position", "lr_rotation", "lr_sh", "lr_mask")}), "random", ["procedural_reconstruction", "procedural_sparse_noisy_reconstruction"], 2),
        ("boundary_to_patch", replace(base, boundary_to="patch"), "random", ["procedural_reconstruction"], 2),
        ("anchors_800", replace(base, anchors=800), "random", ["procedural_reconstruction", "procedural_nonuniform_reconstruction"], 2),
        ("anchors_100", replace(base, anchors=100), "random", ["procedural_reconstruction"], 2),
        ("fps_init", base, "fps", ["procedural_nonuniform_reconstruction", "procedural_reconstruction"], 2),
        ("dirs_512", replace(base, dirs=512), "random", ["procedural_reconstruction"], 2),
    ]
    for name, cfg, init, exps, count in plans:
        for exp in exps:
            for i in range(count):
                case = cases[exp][i]
                curve = {}

                def on_ckpt(step: int, pred: np.ndarray, _t=case["target"], _c=curve) -> None:
                    _c[step] = short(M.case_metrics(pred, _t))

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                t0 = time.time()
                try:
                    pred, info = mash.fit_mash(
                        case["input"], cfg, device, seed=7, anchor_init=init,
                        checkpoint_steps=CHECKPOINTS, on_checkpoint=on_ckpt,
                    )
                    final = short(M.case_metrics(pred, case["target"]))
                    err = None
                except Exception as exc:  # noqa: BLE001
                    info, final, err, pred = {}, None, repr(exc), np.zeros((0, 3))
                seconds = time.time() - t0
                peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
                entry = {
                    "case": i,
                    "seconds_incl_checkpoints": round(seconds, 1),
                    "peak_gib": round(peak, 2),
                    "points": int(len(pred)),
                    "final": final,
                    "curve": curve,
                    "error": err,
                    **{k: info.get(k) for k in ("steps", "stage2_start", "converged", "converged_at", "coverage_delta")},
                    "history": info.get("history"),
                }
                result["mash"].setdefault(name, {"config": asdict(cfg), "init": init, "runs": {}})["runs"].setdefault(exp, []).append(entry)
                print(
                    f"[{name}] {exp} #{i}: {seconds:.1f}s steps={entry['steps']} s2@{entry['stage2_start']} "
                    f"conv@{entry['converged_at']} peak={peak:.1f}GiB final={final} err={err}",
                    flush=True,
                )
                save(result)
    print("calibration done", flush=True)


if __name__ == "__main__":
    main()
