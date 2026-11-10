"""Audit-only wrapper: run a method command, then keep a compact copy of its outputs.

    python scripts/hardening/keep.py <outputs-dir> <save-dir> -- <command ...>

Runs <command> unchanged, and if it succeeds stores every <outputs-dir>/<id>.npy
in <save-dir>, reduced to the one-point-per-occupied-0.01-voxel set (and the
fixed-seed 200k cap) that the evaluators score anyway.  The reduction is
idempotent, so a later change to the metrics (but not to the voxel size or cap)
can be rescored from the saved files without refitting.  The saved files live
under the gitignored outputs/ tree and are deleted at the end of the hardening
iteration (they approximate held-out surfaces).  Exit code = the command's.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

VOXEL_SIZE = 0.01  # same values as eval/*/metrics.py (copied: audit code does not import eval/)
MAX_EVAL_POINTS = 200_000
COORD_CLIP = 100.0
SUBSAMPLE_SEED = 1234


def reduce_points(pred: np.ndarray) -> np.ndarray:
    pred = np.clip(np.asarray(pred, dtype=np.float64), -COORD_CLIP, COORD_CLIP)
    keys = np.floor(pred / VOXEL_SIZE).astype(np.int64)
    _, first = np.unique(keys, axis=0, return_index=True)
    reps = pred[np.sort(first)]
    if len(reps) > MAX_EVAL_POINTS:
        rng = np.random.Generator(np.random.PCG64(SUBSAMPLE_SEED))
        reps = reps[np.sort(rng.choice(len(reps), size=MAX_EVAL_POINTS, replace=False))]
    return reps.astype(np.float32)


def main() -> int:
    if len(sys.argv) < 5 or sys.argv[3] != "--":
        raise SystemExit(__doc__)
    out_dir, save_dir, command = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[4:]
    code = subprocess.run(command, check=False).returncode
    if code == 0:
        save_dir.mkdir(parents=True, exist_ok=True)
        for path in sorted(out_dir.glob("*.npy")):
            try:
                arr = np.load(path, allow_pickle=False)
                if arr.ndim == 2 and arr.shape[1] == 3 and len(arr) and np.isfinite(arr).all():
                    np.save(save_dir / path.name, reduce_points(arr))
            except Exception as exc:  # noqa: BLE001 - keeping a copy must never fail the run
                print(f"keep.py: could not keep {path.name}: {exc}", flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
