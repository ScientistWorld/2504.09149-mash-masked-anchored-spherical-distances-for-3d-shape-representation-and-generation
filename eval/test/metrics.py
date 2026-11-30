"""Independent split-local raw point-surface metrics. No method imports.

A fixed evaluation sample budget prevents increased output count buying recall.
Local normals and normal residuals measure orientation and surface thickness.
Both surfaces use the supplement's 50,000-point FPS evaluation budget.
Per-point distances are clipped at 0.2 (a tenth of the unit-sphere diameter,
twenty F-score tolerances), so a failed run's worst values (0.2 / 0.04 / 0.2)
stay on the scale of real reconstructions instead of swamping the spread that
the rank divides improvements by.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import fpsample

FSCORE_THRESHOLD = 0.01
VOXEL_SIZE = 0.0025
MAX_EVAL_POINTS = 50000
MAX_PRED_POINTS = 500000
COORD_CLIP = 100.0
DIST_CLIP = 0.2
SUBSAMPLE_SEED = 1234
NORMAL_K = 24
THICKNESS_CLIP = 2 * FSCORE_THRESHOLD
FAILURE_VALUES = dict(chamfer_l1=DIST_CLIP, chamfer_l2=DIST_CLIP**2, fscore=0., precision=0., recall=0., hausdorff=DIST_CLIP, normal_consistency=0., normal_angle=90., surface_thickness=THICKNESS_CLIP)
METRIC_NAMES = tuple(FAILURE_VALUES)

class InvalidPrediction(ValueError):
    """Missing, malformed, empty, excessive or nonfinite raw output."""

def load_prediction(path):
    try:
        a = np.load(Path(path), allow_pickle=False)
    except Exception as exc:
        raise InvalidPrediction(f"{Path(path).name}: unreadable prediction ({exc})") from None
    if not isinstance(a, np.ndarray) or a.ndim != 2 or a.shape[1] != 3 or a.dtype.kind not in 'fiu':
        raise InvalidPrediction('expected numeric (P, 3) array')
    if not 1 <= len(a) <= MAX_PRED_POINTS:
        raise InvalidPrediction(f'point count {len(a)} outside 1..{MAX_PRED_POINTS}')
    a = a.astype(np.float64)
    if not np.isfinite(a).all():
        raise InvalidPrediction('nonfinite coordinates')
    if len(np.unique(a, axis=0)) < .99 * len(a):
        raise InvalidPrediction('more than 1% exact duplicate rows')
    return a

def canonicalize_prediction(pred):
    # Lexicographic ordering makes repetition AND permutation immaterial.
    a = np.unique(np.clip(np.asarray(pred, dtype=np.float64), -COORD_CLIP, COORD_CLIP), axis=0)
    keys = np.floor(a / VOXEL_SIZE).astype(np.int64)
    center_dist = np.sum((a - (keys + .5) * VOXEL_SIZE)**2, axis=1)
    order = np.argsort(center_dist, kind='stable')
    _, first = np.unique(keys[order], axis=0, return_index=True)
    a = a[np.sort(order[first])]
    if len(a) > MAX_EVAL_POINTS:
        ids = fpsample.bucket_fps_kdline_sampling(a.astype(np.float32), MAX_EVAL_POINTS, h=7, start_idx=0)
        a = a[np.sort(ids)]
    return a

def normals(points, tree=None):
    tree = tree or cKDTree(points)
    result = np.zeros_like(points)
    if len(points) < 3:
        return result
    for start in range(0, len(points), 8192):
        ids = tree.query(points[start:start+8192], k=min(NORMAL_K, len(points)))[1]
        q = points[ids]
        q = q - q.mean(axis=1, keepdims=True)
        vals, vecs = np.linalg.eigh(np.einsum('nki,nkj->nij', q, q))
        n = vecs[:,:,0]
        n[vals[:,1] < 1e-14] = 0. # a line or repeated point has no surface normal
        result[start:start+len(n)] = n
    return result

def prepare_target(target):
    if isinstance(target, dict):
        return target
    t = canonicalize_prediction(target)
    tree = cKDTree(t)
    return dict(points=t, tree=tree, normals=normals(t, tree))

def case_metrics(pred, target):
    pts = canonicalize_prediction(pred)
    target = prepare_target(target)
    tgt, tn = target['points'], target['normals']
    dp, ip = target['tree'].query(pts, k=1)
    ptree = cKDTree(pts)
    dt, it = ptree.query(tgt, k=1)
    pn = normals(pts, ptree)
    cp = np.clip(np.abs(np.sum(pn * tn[ip], axis=1)), 0., 1.)
    ct = np.clip(np.abs(np.sum(tn * pn[it], axis=1)), 0., 1.)
    residual = np.minimum(np.abs(np.sum((pts - tgt[ip]) * tn[ip], axis=1)), THICKNESS_CLIP)
    dp, dt = np.minimum(dp, DIST_CLIP), np.minimum(dt, DIST_CLIP)
    p, r = float(np.mean(dp <= FSCORE_THRESHOLD)), float(np.mean(dt <= FSCORE_THRESHOLD))
    out = dict(chamfer_l1=float(.5*(dp.mean()+dt.mean())), chamfer_l2=float(.5*((dp**2).mean()+(dt**2).mean())),
               fscore=0. if p+r==0 else 2*p*r/(p+r), precision=p, recall=r, hausdorff=float(max(dp.max(),dt.max())),
               normal_consistency=float(.5*(cp.mean()+ct.mean())), normal_angle=float(np.degrees(np.arccos(cp)).mean()),
               surface_thickness=float(np.sqrt(np.mean(residual**2))))
    if not all(np.isfinite(v) and 0 <= v <= (FAILURE_VALUES[k] or 1.) for k,v in out.items()):
        raise InvalidPrediction('impossible metric value')
    return out

def aggregate(rows):
    if not rows:
        raise InvalidPrediction('no cases')
    return {k:float(np.mean([r[k] for r in rows])) for k in METRIC_NAMES}

def failure_metrics():
    return dict(FAILURE_VALUES)

def evaluation_settings():
    return dict(fscore_threshold=FSCORE_THRESHOLD, voxel_size=VOXEL_SIZE, max_eval_points=MAX_EVAL_POINTS,
                max_pred_points=MAX_PRED_POINTS, max_duplicate_fraction=.01, distance_clip=DIST_CLIP, normal_neighbors=NORMAL_K, thickness_clip=THICKNESS_CLIP,
                chamfer_convention='mean of the two directional means', normal_angle_units='degrees',
                sampling='50000-point farthest point sampling (QuickFPS h=7, start=0), on both surfaces after de-duplication')
