"""Baseline: return the observed (sparse, noisy) input points as the reconstruction.

Uses the gym's method interface: reads the input manifest written by the
evaluator and writes ``<output_dir>/<id>.npy`` for every case.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--experiment", default=None, help="unused; accepted for interface compatibility")
    args = parser.parse_args()
    manifest = json.loads(Path(args.input_manifest).read_text())
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for case in manifest["cases"]:
        points = np.load(case["input"]).astype(np.float32)
        np.save(out_dir / f"{case['id']}.npy", points)
    print(f"wrote {len(manifest['cases'])} copied-input reconstructions to {out_dir}")


if __name__ == "__main__":
    main()
