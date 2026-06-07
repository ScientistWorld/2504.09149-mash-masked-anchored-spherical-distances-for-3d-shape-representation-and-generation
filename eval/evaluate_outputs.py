"""Evaluate 3D surface reconstruction outputs.

Expected default layout:

    outputs/<run>/target_*.npz
    outputs/<run>/pred_*.npz

Files are paired by the suffix after ``target_``/``pred_``.  A manifest can be
used instead when filenames do not follow that convention.  Supported manifest
formats are JSON, JSONL, and CSV with target/prediction path fields.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import struct
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from eval.metrics import mean_metrics, point_cloud_metrics


POINT_KEYS = ("points", "pointcloud", "point_cloud", "xyz", "vertices", "arr_0")
TARGET_FIELDS = ("target", "target_path", "target_file", "gt", "gt_path")
PRED_FIELDS = ("pred", "pred_path", "prediction", "prediction_path", "output")
ID_FIELDS = ("id", "case_id", "name", "sample", "sample_id")


def _read_npy_array(payload: bytes) -> List[List[float]]:
    if not payload.startswith(b"\x93NUMPY"):
        raise ValueError("array member is not in .npy format")

    major = payload[6]
    if major == 1:
        header_len = struct.unpack("<H", payload[8:10])[0]
        header_start = 10
    elif major in {2, 3}:
        header_len = struct.unpack("<I", payload[8:12])[0]
        header_start = 12
    else:
        raise ValueError(f"unsupported .npy format version {major}")

    header_end = header_start + header_len
    header_text = payload[header_start:header_end].decode("latin1").strip()
    header = ast.literal_eval(header_text)
    shape = tuple(header["shape"])
    if len(shape) != 2 or shape[1] != 3:
        raise ValueError(f"point array must have shape (N, 3), got {shape}")

    descr = header["descr"]
    if not isinstance(descr, str) or len(descr) < 3:
        raise ValueError(f"unsupported dtype descriptor {descr!r}")
    endian, kind, itemsize_text = descr[0], descr[1], descr[2:]
    if endian == "|":
        endian_prefix = "="
    elif endian == "<":
        endian_prefix = "<"
    elif endian == ">":
        endian_prefix = ">"
    else:
        raise ValueError(f"unsupported dtype byte order {descr!r}")

    itemsize = int(itemsize_text)
    format_map = {
        ("f", 4): "f",
        ("f", 8): "d",
        ("i", 1): "b",
        ("u", 1): "B",
        ("i", 2): "h",
        ("u", 2): "H",
        ("i", 4): "i",
        ("u", 4): "I",
        ("i", 8): "q",
        ("u", 8): "Q",
    }
    fmt = format_map.get((kind, itemsize))
    if fmt is None:
        raise ValueError(f"unsupported numeric dtype {descr!r}")

    values = [
        item[0]
        for item in struct.iter_unpack(
            endian_prefix + fmt,
            payload[header_end : header_end + shape[0] * 3 * itemsize],
        )
    ]
    if len(values) != shape[0] * 3:
        raise ValueError("array payload size does not match header shape")

    if header.get("fortran_order"):
        return [
            [float(values[row + col * shape[0]]) for col in range(3)]
            for row in range(shape[0])
        ]
    return [
        [float(values[index]), float(values[index + 1]), float(values[index + 2])]
        for index in range(0, len(values), 3)
    ]


def _load_npz_points(path: Path, key: Optional[str] = None) -> List[List[float]]:
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        arrays = {
            Path(name).stem: name
            for name in names
            if name.endswith(".npy") and not Path(name).name.startswith(".")
        }
        if key is not None:
            if key not in arrays:
                raise KeyError(f"{path} does not contain key {key!r}")
            return _read_npy_array(archive.read(arrays[key]))

        for candidate in POINT_KEYS:
            if candidate in arrays:
                return _read_npy_array(archive.read(arrays[candidate]))

        if len(arrays) == 1:
            return _read_npy_array(archive.read(next(iter(arrays.values()))))

    raise KeyError(
        f"{path} does not contain a known point array key; tried {POINT_KEYS}"
    )


def _resolve_path(path_text: str, *, base_dir: Path, workspace: Path) -> Path:
    path = Path(path_text)
    candidates = [path] if path.is_absolute() else [base_dir / path, workspace / path]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _case_id(row: Dict[str, Any], fallback: str) -> str:
    for field in ID_FIELDS:
        value = row.get(field)
        if value not in (None, ""):
            return str(value)
    return fallback


def _path_value(row: Dict[str, Any], fields: Iterable[str]) -> Optional[str]:
    for field in fields:
        value = row.get(field)
        if value not in (None, ""):
            return str(value)
    return None


def _rows_from_json(path: Path) -> List[Dict[str, Any]]:
    payload = json.loads(path.read_text())
    if isinstance(payload, list):
        return [dict(row) for row in payload]
    if isinstance(payload, dict):
        for key in ("pairs", "samples", "items", "examples", "cases"):
            if isinstance(payload.get(key), list):
                return [dict(row) for row in payload[key]]
    raise ValueError(f"{path} must contain a list or a dict with pairs/samples/items")


def _rows_from_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        if line.strip():
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            rows.append(row)
    return rows


def _rows_from_csv(path: Path) -> List[Dict[str, Any]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def pairs_from_manifest(
    manifest: Path,
    *,
    workspace: Path,
) -> List[Dict[str, Path]]:
    """Read target/prediction pairs from a manifest file."""

    suffix = manifest.suffix.lower()
    if suffix == ".json":
        rows = _rows_from_json(manifest)
    elif suffix in {".jsonl", ".ndjson"}:
        rows = _rows_from_jsonl(manifest)
    elif suffix == ".csv":
        rows = _rows_from_csv(manifest)
    else:
        raise ValueError("manifest must be .json, .jsonl, or .csv")

    pairs = []
    for index, row in enumerate(rows):
        target = _path_value(row, TARGET_FIELDS)
        pred = _path_value(row, PRED_FIELDS)
        if target is None or pred is None:
            raise ValueError(
                f"manifest row {index} must include target and prediction paths"
            )
        pairs.append(
            {
                "id": _case_id(row, str(index)),
                "target": _resolve_path(
                    target, base_dir=manifest.parent, workspace=workspace
                ),
                "pred": _resolve_path(
                    pred, base_dir=manifest.parent, workspace=workspace
                ),
            }
        )
    return pairs


def pairs_from_output_dir(output_dir: Path) -> List[Dict[str, Path]]:
    """Pair ``target_*.npz`` and ``pred_*.npz`` files by suffix."""

    targets = {
        path.name[len("target_") :]: path
        for path in sorted(output_dir.glob("target_*.npz"))
    }
    preds = {
        path.name[len("pred_") :]: path
        for path in sorted(output_dir.glob("pred_*.npz"))
    }
    missing_preds = sorted(set(targets) - set(preds))
    missing_targets = sorted(set(preds) - set(targets))
    if missing_preds or missing_targets:
        raise FileNotFoundError(
            "unpaired output files: "
            f"missing predictions for {missing_preds}, "
            f"missing targets for {missing_targets}"
        )

    return [
        {
            "id": suffix.removesuffix(".npz"),
            "target": targets[suffix],
            "pred": preds[suffix],
        }
        for suffix in sorted(targets)
    ]


def find_pairs(
    run_path: Path, *, manifest: Optional[Path], workspace: Path
) -> List[Dict[str, Path]]:
    if manifest is not None:
        return pairs_from_manifest(manifest, workspace=workspace)

    manifest_candidates = [
        run_path / "manifest.json",
        run_path / "manifest.jsonl",
        run_path / "manifest.csv",
    ]
    for candidate in manifest_candidates:
        if candidate.exists():
            return pairs_from_manifest(candidate, workspace=workspace)

    return pairs_from_output_dir(run_path)


def evaluate_run(
    run: str,
    *,
    outputs_root: Path,
    manifest: Optional[Path],
    fscore_threshold: float,
    chunk_size: int,
    target_key: Optional[str],
    pred_key: Optional[str],
) -> Dict[str, Any]:
    workspace = Path.cwd()
    run_path = Path(run)
    if not run_path.exists():
        run_path = outputs_root / run

    pairs = find_pairs(run_path, manifest=manifest, workspace=workspace)
    if not pairs:
        raise FileNotFoundError(
            f"no point-cloud pairs found for {run}; expected target_*.npz/pred_*.npz "
            "or a manifest"
        )

    per_case = []
    for pair in pairs:
        target = _load_npz_points(pair["target"], key=target_key)
        pred = _load_npz_points(pair["pred"], key=pred_key)
        metrics = point_cloud_metrics(
            target,
            pred,
            fscore_threshold=fscore_threshold,
            chunk_size=chunk_size,
        )
        per_case.append({"id": pair["id"], **metrics})

    aggregate = mean_metrics(
        [{k: v for k, v in row.items() if k != "id"} for row in per_case]
    )
    aggregate["num_cases"] = len(per_case)
    aggregate["fscore_threshold"] = fscore_threshold

    return {"name": Path(run).name, "aggregate": aggregate, "per_case": per_case}


def evaluate(
    runs: list[str],
    *,
    outputs_root: Path,
    manifest: Optional[Path],
    scoring_dir: Path,
    fscore_threshold: float,
    chunk_size: int,
    target_key: Optional[str],
    pred_key: Optional[str],
    experiment: str,
    merge_existing: bool,
) -> Dict[str, Any]:
    run_results = [
        evaluate_run(
            run,
            outputs_root=outputs_root,
            manifest=manifest,
            fscore_threshold=fscore_threshold,
            chunk_size=chunk_size,
            target_key=target_key,
            pred_key=pred_key,
        )
        for run in runs
    ]

    scores = {
        "experiments": {
            experiment: {
                "results": {row["name"]: row["aggregate"] for row in run_results}
            }
        },
        "per_case": {
            experiment: {row["name"]: row["per_case"] for row in run_results}
        },
    }

    scoring_dir.mkdir(parents=True, exist_ok=True)
    output_path = scoring_dir / "scores.json"
    if merge_existing and output_path.exists():
        existing = json.loads(output_path.read_text())
        existing.setdefault("experiments", {}).update(scores["experiments"])
        existing.setdefault("per_case", {}).update(scores["per_case"])
        scores = existing
    output_path.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n")
    return scores


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="Run names under outputs/ or direct output directories")
    parser.add_argument("--outputs-root", default="outputs", type=Path)
    parser.add_argument("--manifest", type=Path, help="Optional JSON/JSONL/CSV pair manifest")
    parser.add_argument("--scoring-dir", default=Path("scoring"), type=Path)
    parser.add_argument("--experiment", default="surface_reconstruction")
    parser.add_argument("--fscore-threshold", default=0.01, type=float)
    parser.add_argument("--chunk-size", default=4096, type=int)
    parser.add_argument("--target-key", help="Array key inside target .npz files")
    parser.add_argument("--pred-key", help="Array key inside prediction .npz files")
    parser.add_argument(
        "--merge-existing",
        action="store_true",
        help="Merge this experiment into an existing scores.json instead of replacing it",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    evaluate(
        args.runs,
        outputs_root=args.outputs_root,
        manifest=args.manifest,
        scoring_dir=args.scoring_dir,
        fscore_threshold=args.fscore_threshold,
        chunk_size=args.chunk_size,
        target_key=args.target_key,
        pred_key=args.pred_key,
        experiment=args.experiment,
        merge_existing=args.merge_existing,
    )


if __name__ == "__main__":
    main()
