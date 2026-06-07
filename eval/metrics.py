"""Point-cloud metrics for 3D surface reconstruction.

The functions in this module are intentionally method-agnostic.  They operate
only on two Nx3 point arrays: the reconstruction target and a prediction.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, log, sqrt
from typing import Dict, Iterable, List, Sequence, Tuple

try:
    import numpy as _np
except ModuleNotFoundError:  # pragma: no cover - exercised on minimal login envs.
    _np = None

Point = Tuple[float, float, float]
PointCloud = List[Point]


@dataclass(frozen=True)
class NearestDistances:
    """Nearest-neighbor distances in both point-cloud directions."""

    pred_to_target: List[float]
    target_to_pred: List[float]


def as_point_cloud(
    points: Iterable[Sequence[float]], *, name: str = "point cloud"
) -> PointCloud:
    """Validate and return a point cloud as ``[(x, y, z), ...]``."""

    cloud: PointCloud = []
    for row in points:
        if len(row) != 3:
            raise ValueError(f"{name} rows must have 3 coordinates")
        point = (float(row[0]), float(row[1]), float(row[2]))
        if not all(isfinite(value) for value in point):
            raise ValueError(f"{name} contains NaN or infinite coordinates")
        cloud.append(point)
    if not cloud:
        raise ValueError(f"{name} must contain at least one point")
    return cloud


def _squared_distance(a: Point, b: Point) -> float:
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    dz = a[2] - b[2]
    return dx * dx + dy * dy + dz * dz


def _nearest_distances(source: PointCloud, reference: PointCloud) -> List[float]:
    """Return distance from each source point to its nearest reference.

    This dependency-free implementation is intentionally simple and portable.
    It is quadratic in point count, so benchmark outputs should be sampled to a
    reasonable evaluation size before scoring very dense meshes.
    """

    distances = []
    for point in source:
        best_sq = min(_squared_distance(point, other) for other in reference)
        distances.append(sqrt(best_sq))
    return distances


def nearest_distances(
    target: Iterable[Sequence[float]],
    pred: Iterable[Sequence[float]],
    *,
    chunk_size: int = 4096,
) -> NearestDistances:
    """Compute nearest-neighbor distances in both directions."""

    if _np is not None:
        target_array = _np.asarray(list(target), dtype=_np.float64)
        pred_array = _np.asarray(list(pred), dtype=_np.float64)
        if target_array.ndim != 2 or target_array.shape[1] != 3:
            raise ValueError(f"target must have shape (N, 3), got {target_array.shape}")
        if pred_array.ndim != 2 or pred_array.shape[1] != 3:
            raise ValueError(f"prediction must have shape (N, 3), got {pred_array.shape}")
        if target_array.shape[0] == 0 or pred_array.shape[0] == 0:
            raise ValueError("point clouds must contain at least one point")
        if not _np.all(_np.isfinite(target_array)) or not _np.all(_np.isfinite(pred_array)):
            raise ValueError("point clouds contain NaN or infinite coordinates")
        return NearestDistances(
            pred_to_target=_nearest_distances_numpy(pred_array, target_array, chunk_size),
            target_to_pred=_nearest_distances_numpy(target_array, pred_array, chunk_size),
        )

    target_cloud = as_point_cloud(target, name="target")
    pred_cloud = as_point_cloud(pred, name="prediction")
    del chunk_size
    return NearestDistances(
        pred_to_target=_nearest_distances(pred_cloud, target_cloud),
        target_to_pred=_nearest_distances(target_cloud, pred_cloud),
    )


def _nearest_distances_numpy(source, reference, chunk_size: int) -> List[float]:
    distances = []
    for start in range(0, source.shape[0], chunk_size):
        chunk = source[start : start + chunk_size]
        diff = chunk[:, None, :] - reference[None, :, :]
        sq = _np.einsum("ijk,ijk->ij", diff, diff, optimize=True)
        distances.extend(_np.sqrt(sq.min(axis=1)).tolist())
    return distances


def point_cloud_metrics(
    target: Iterable[Sequence[float]],
    pred: Iterable[Sequence[float]],
    *,
    fscore_threshold: float = 0.01,
    chunk_size: int = 4096,
) -> Dict[str, float]:
    """Compute symmetric reconstruction metrics for one point-cloud pair.

    ``chamfer_l1`` is the sum of the two mean nearest-neighbor Euclidean
    distances. ``chamfer_l2`` is the sum of the two mean squared distances.
    ``fscore`` is the harmonic mean of precision and recall at the supplied
    distance threshold. ``hausdorff_max`` is a symmetric max nearest distance.
    ``precision_recall_gap`` penalizes one-sided reconstructions, and
    ``point_count_log_error`` penalizes changing output density as a shortcut.
    """

    if fscore_threshold <= 0:
        raise ValueError("fscore_threshold must be positive")

    distances = nearest_distances(target, pred, chunk_size=chunk_size)
    pred_to_target = distances.pred_to_target
    target_to_pred = distances.target_to_pred

    precision = sum(value <= fscore_threshold for value in pred_to_target) / len(
        pred_to_target
    )
    recall = sum(value <= fscore_threshold for value in target_to_pred) / len(
        target_to_pred
    )
    fscore = 0.0
    if precision + recall > 0.0:
        fscore = 2.0 * precision * recall / (precision + recall)

    return {
        "chamfer_l1": sum(pred_to_target) / len(pred_to_target)
        + sum(target_to_pred) / len(target_to_pred),
        "chamfer_l2": (
            sum(value * value for value in pred_to_target) / len(pred_to_target)
            + sum(value * value for value in target_to_pred) / len(target_to_pred)
        ),
        "fscore": fscore,
        "precision": precision,
        "recall": recall,
        "precision_recall_gap": abs(precision - recall),
        "point_count_log_error": abs(log(len(pred_to_target) / len(target_to_pred))),
        "hausdorff_max": max(max(pred_to_target), max(target_to_pred)),
    }


def mean_metrics(rows: list[Dict[str, float]]) -> Dict[str, float]:
    """Average a non-empty list of metric dictionaries key by key."""

    if not rows:
        raise ValueError("cannot average an empty metric list")
    keys = rows[0].keys()
    return {key: sum(row[key] for row in rows) / len(rows) for key in keys}
