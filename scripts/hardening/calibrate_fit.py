"""Calibration on visible TRAIN cases only: which paper/author-faithful MASH
settings and which sampling of the fitted patches reproduce the method best.

Configurations (all keep M=400, K=3, L=2, the paper's losses and stages):
  W   boundary weight ramp capped at 0.1 (authors' released PcdTrainer)
  R   current reproduction (paper text: boundary weight ramp to 1)
  WD  W plus the supplement's 1000 interior / 90 boundary loss directions

Each fit is exported three ways from the same fitted parameters:
  fibonacci  current export (1024 rays per anchor)
  paper_fps  supplement: 1000 rays per anchor, keep 80% by FPS
  dense      4096 rays per anchor, one sample per 0.0025 voxel

The local-plane baseline and copied input are scored on the same cases.
No held-out data, evaluator-hidden code or score file is read.
"""
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from method import mash  # noqa: E402
from baseline.disk_splat import splat  # noqa: E402
from eval.train import metrics as M  # noqa: E402

OUT = ROOT / "notes/hardening/calib"
EXPS = ["procedural_reconstruction", "procedural_noisy_reconstruction",
        "procedural_sparse_reconstruction", "procedural_nonuniform_reconstruction"]
BASE = mash.MashConfig()
CONFIGS = {
    "W": replace(BASE, boundary_weight_max=0.1),
    "R": BASE,
    "WD": replace(BASE, boundary_weight_max=0.1, dirs=1000, boundary_dirs=90),
}
EXPORTS = ["fibonacci", "paper_fps", "dense"]
N_CASES = int(os.environ.get("CALIB_CASES", "3"))


def score(pred, target):
    row = M.case_metrics(pred, target)
    pts = M.canonicalize_prediction(pred)
    d = cKDTree(pts).query(target["points"], k=1)[0]
    row["recall_0.02"] = float(np.mean(d <= 0.02))
    row["n_out"] = int(len(pred))
    return row


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "results.json"
    results = json.loads(path.read_text()) if path.is_file() else {}
    device = os.environ.get("MASH_DEVICE", "cuda")
    t0 = time.time()
    for idx in range(N_CASES):
        for exp in EXPS:
            man = json.loads((ROOT / "data/generated/train" / exp / "manifest.json").read_text())
            case = man["cases"][idx]
            key = f"{exp}/{case['id']}"
            x = np.load(ROOT / case["input"]).astype(np.float32)
            target = M.prepare_target(np.load(ROOT / case["target"]))
            entry = results.setdefault(key, {})
            if "disk_splat" not in entry:
                entry["disk_splat"] = score(splat(x), target)
                entry["input_points"] = score(x, target)
            for name, cfg in CONFIGS.items():
                if name in entry or (name == "WD" and idx >= 2):
                    continue
                start = time.time()
                _, info = mash.fit_mash(x, cfg, device, seed=7, keep_model=True)
                secs = time.time() - start
                model = info.pop("model")
                translation, scale = info.pop("frame")
                with __import__("torch").no_grad():
                    h = (model.coeff[:, 0] * mash.Y00).abs().cpu().numpy() / scale
                    alpha = mash.mask_alpha(model.mask, model.boundary_phi.expand(model.M, -1)).mean(dim=1).cpu().numpy()
                row = {"seconds": round(secs, 1), "steps": info["steps"], "stage2": info["stage2_start"],
                       "final_covered": info["history"][-1]["covered_fraction"],
                       "h_median": float(np.median(h)), "alpha_mean_over_pi": float(np.mean(alpha) / np.pi)}
                for ex in EXPORTS:
                    p = mash.export_surface(model, cfg, 7, translation, scale, mode=ex)
                    row[ex] = score(p, target)
                entry[name] = row
                path.write_text(json.dumps(results, indent=1) + "\n")
                print(f"[{time.time()-t0:7.0f}s] {key} {name}: {secs:.0f}s steps={info['steps']} "
                      + " ".join(f"{ex}:F={row[ex]['fscore']:.3f}/R={row[ex]['recall']:.3f}/CD={row[ex]['chamfer_l1']:.5f}"
                                 for ex in EXPORTS)
                      + f" | splat F={entry['disk_splat']['fscore']:.3f}/R={entry['disk_splat']['recall']:.3f}"
                      + f"/CD={entry['disk_splat']['chamfer_l1']:.5f}", flush=True)
    summarize(results)


def summarize(results):
    keys = ["chamfer_l1", "fscore", "precision", "recall", "recall_0.02", "hausdorff",
            "normal_consistency", "normal_angle", "surface_thickness"]
    summary = {}
    for exp in EXPS:
        rows = {k: v for k, v in results.items() if k.startswith(exp + "/")}
        out = {}
        for meth in ["disk_splat", "input_points"]:
            vals = [r[meth] for r in rows.values() if meth in r]
            if vals:
                out[meth] = {k: float(np.mean([v[k] for v in vals])) for k in keys}
        for name in CONFIGS:
            for ex in EXPORTS:
                vals = [r[name][ex] for r in rows.values() if name in r]
                if vals:
                    out[f"{name}/{ex}"] = {k: float(np.mean([v[k] for v in vals])) for k in keys}
                    out[f"{name}/{ex}"]["n"] = len(vals)
            secs = [r[name]["seconds"] for r in rows.values() if name in r]
            if secs:
                out[f"{name}/seconds"] = float(np.mean(secs))
        summary[exp] = out
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    for exp, out in summary.items():
        print("==", exp)
        for meth, v in out.items():
            if isinstance(v, dict):
                print(f"  {meth:20s} " + " ".join(f"{k[:8]}={v[k]:.4f}" for k in keys))
            else:
                print(f"  {meth:20s} {v:.1f}")


if __name__ == "__main__":
    main()
