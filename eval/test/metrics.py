"""Point-set surface-reconstruction metrics (held-out test copy; kept identical to the train copy).

All metrics are computed from raw arrays only:

* the prediction is the (P, 3) array a method wrote for a case;
* the target is a dense uniform sample of the clean surface owned by eval/.

Before scoring, the prediction is made density-invariant: points are snapped
to a fixed voxel grid and one representative point per occupied voxel is kept
(duplicating or jittering points therefore changes nothing), and if more than
``MAX_EVAL_POINTS`` representatives remain, a fixed-seed uniform subset is
used.  Per-point distances are clipped at ``DIST_CLIP`` (the diameter of the
normalized domain) so no single stray point can dominate an average.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


FSCORE_THRESHOLD = 0.03
VOXEL_SIZE = 0.01
MAX_EVAL_POINTS = 8192
MAX_PRED_POINTS = 500_000
COORD_CLIP = 100.0
DIST_CLIP = 2.0
SUBSAMPLE_SEED = 1234
CHUNK = 512

# Worst attainable value of every metric; used for failed runs.
FAILURE_VALUES = {
    "chamfer_l1": DIST_CLIP,
    "chamfer_l2": DIST_CLIP**2,
    "fscore": 0.0,
    "precision": 0.0,
    "recall": 0.0,
    "hausdorff": DIST_CLIP,
}
METRIC_NAMES = tuple(FAILURE_VALUES)


class InvalidPrediction(ValueError):
    """Raised when a prediction file is missing or not a finite (P, 3) array."""


def load_prediction(path: Path) -> np.ndarray:
    path = Path(path)
    if not path.is_file():
        raise InvalidPrediction(f"missing prediction file {path.name}")
    try:
        arr = np.load(path, allow_pickle=False)
    except Exception as exc:  # noqa: BLE001 - any unreadable file is invalid
        raise InvalidPrediction(f"unreadable prediction {path.name}: {exc}") from None
    if not isinstance(arr, np.ndarray) or arr.ndim != 2 or arr.shape[1] != 3:
        raise InvalidPrediction(f"{path.name}: expected shape (P, 3), got {getattr(arr, 'shape', None)}")
    if arr.dtype.kind not in "fiu":
        raise InvalidPrediction(f"{path.name}: non-numeric dtype {arr.dtype}")
    if not 1 <= arr.shape[0] <= MAX_PRED_POINTS:
        raise InvalidPrediction(f"{path.name}: {arr.shape[0]} points (allowed 1..{MAX_PRED_POINTS})")
    arr = arr.astype(np.float64)
    if not np.all(np.isfinite(arr)):
        raise InvalidPrediction(f"{path.name}: NaN or infinite coordinates")
    return arr


def canonicalize_prediction(pred: np.ndarray) -> np.ndarray:
    """Voxel de-duplication followed by a fixed-seed cap on the point count."""

    pred = np.clip(np.asarray(pred, dtype=np.float64), -COORD_CLIP, COORD_CLIP)
    keys = np.floor(pred / VOXEL_SIZE).astype(np.int64)
    _, first = np.unique(keys, axis=0, return_index=True)
    reps = pred[np.sort(first)]
    if len(reps) > MAX_EVAL_POINTS:
        rng = np.random.Generator(np.random.PCG64(SUBSAMPLE_SEED))  # == default_rng(SUBSAMPLE_SEED)
        reps = reps[np.sort(rng.choice(len(reps), size=MAX_EVAL_POINTS, replace=False))]
    return reps


def _nearest_both(pred: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t2 = (target * target).sum(axis=1)
    p2 = (pred * pred).sum(axis=1)
    pred_to_target = np.empty(len(pred))
    target_to_pred = np.full(len(target), np.inf)
    for start in range(0, len(pred), CHUNK):
        block = pred[start : start + CHUNK]
        d2 = p2[start : start + CHUNK, None] + t2[None, :] - 2.0 * (block @ target.T)
        np.maximum(d2, 0.0, out=d2)
        pred_to_target[start : start + CHUNK] = d2.min(axis=1)
        np.minimum(target_to_pred, d2.min(axis=0), out=target_to_pred)
    return np.sqrt(pred_to_target), np.sqrt(target_to_pred)


def case_metrics(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    """Metrics for one case.  Chamfer terms average the two directions."""

    pts = canonicalize_prediction(pred)
    tgt = np.asarray(target, dtype=np.float64)
    d_pt, d_tp = _nearest_both(pts, tgt)
    d_pt = np.minimum(d_pt, DIST_CLIP)
    d_tp = np.minimum(d_tp, DIST_CLIP)
    precision = float((d_pt <= FSCORE_THRESHOLD).mean())
    recall = float((d_tp <= FSCORE_THRESHOLD).mean())
    fscore = 0.0 if precision + recall == 0.0 else 2.0 * precision * recall / (precision + recall)
    return {
        "chamfer_l1": float(0.5 * (d_pt.mean() + d_tp.mean())),
        "chamfer_l2": float(0.5 * ((d_pt**2).mean() + (d_tp**2).mean())),
        "fscore": float(fscore),
        "precision": precision,
        "recall": recall,
        "hausdorff": float(max(d_pt.max(), d_tp.max())),
    }


def aggregate(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        raise ValueError("cannot aggregate an empty case list")
    return {name: float(np.mean([row[name] for row in rows])) for name in METRIC_NAMES}


def failure_metrics() -> dict[str, float]:
    return {name: float(value) for name, value in FAILURE_VALUES.items()}


def evaluation_settings() -> dict[str, float]:
    return {
        "fscore_threshold": FSCORE_THRESHOLD,
        "voxel_size": VOXEL_SIZE,
        "max_eval_points": MAX_EVAL_POINTS,
        "max_pred_points": MAX_PRED_POINTS,
        "distance_clip": DIST_CLIP,
        "chamfer_convention": "mean of the two directional mean distances",
    }
