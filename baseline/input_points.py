"""Baseline that returns the sparse/noisy input points as the reconstruction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/generated/core/manifest.json")
    parser.add_argument("--output-dir", default="outputs/input_baseline")
    args = parser.parse_args()
    manifest = json.loads(Path(args.manifest).read_text())
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_manifest = {"run": out_dir.name, "cases": []}
    for case in manifest["cases"]:
        name = case["name"]
        inp = np.load(case["input"])
        target = np.load(case["target"])
        pred_path = out_dir / f"pred_{name}.npz"
        target_path = out_dir / f"target_{name}.npz"
        input_path = out_dir / f"input_{name}.npz"
        np.savez_compressed(pred_path, points=inp)
        np.savez_compressed(target_path, points=target)
        np.savez_compressed(input_path, points=inp)
        out_manifest["cases"].append(
            {"name": name, "prediction": str(pred_path), "target": str(target_path), "input": str(input_path)}
        )
    (out_dir / "manifest.json").write_text(json.dumps(out_manifest, indent=2) + "\n")
    print(out_dir / "manifest.json")


if __name__ == "__main__":
    main()
