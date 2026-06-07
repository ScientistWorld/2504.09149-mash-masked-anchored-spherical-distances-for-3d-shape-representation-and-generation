"""Evaluate the held-out test slice of procedural reconstruction outputs.

The default mode reads scoring/scores_train.json and scores the same method
entries on complementary held-out cases. It never imports from method/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from eval.evaluate_outputs import _load_npz_points, find_pairs
from eval.metrics import mean_metrics, point_cloud_metrics


SLICE = "test"
OUTPUT_FILE = "scores_test.json"
SPLIT_DESCRIPTION = (
    "Complementary held-out shape split over the procedural reconstruction "
    "outputs. Across the two procedural experiments, train and test each score "
    "three shape-condition cases."
)

EXPERIMENTS: Dict[str, Dict[str, Any]] = {
    "procedural_reconstruction": {
        "case_ids": {"double_sphere"},
        "fscore_threshold": 0.03,
    },
    "procedural_sparse_noisy_reconstruction": {
        "case_ids": {"double_sphere", "torus"},
        "fscore_threshold": 0.03,
    },
}


def _run_name(run: str) -> str:
    return Path(run).name


def _is_output_run(path: Path) -> bool:
    if not path.is_dir():
        return False
    if any((path / name).exists() for name in ("manifest.json", "manifest.jsonl", "manifest.csv")):
        return True
    return bool(list(path.glob("target_*.npz")) and list(path.glob("pred_*.npz")))


def _infer_experiment(run: str) -> str:
    name = _run_name(run).lower()
    if "sparse_noisy" in name or ("sparse" in name and "noisy" in name):
        return "procedural_sparse_noisy_reconstruction"
    return "procedural_reconstruction"


def _enumerate_runs(outputs_root: Path) -> Dict[str, List[str]]:
    grouped: Dict[str, List[str]] = {experiment: [] for experiment in EXPERIMENTS}
    if not outputs_root.exists():
        return grouped
    for path in sorted(outputs_root.iterdir()):
        if _is_output_run(path):
            grouped[_infer_experiment(str(path))].append(str(path))
    return {experiment: runs for experiment, runs in grouped.items() if runs}


def _runs_from_train_scores(train_scores: Path) -> Dict[str, List[str]]:
    payload = json.loads(train_scores.read_text())
    grouped: Dict[str, List[str]] = {}
    run_paths = payload.get("run_paths", {})
    for experiment, body in payload.get("experiments", {}).items():
        if experiment not in EXPERIMENTS:
            continue
        results = body.get("results", {})
        experiment_paths = run_paths.get(experiment, {})
        grouped[experiment] = [
            str(experiment_paths.get(name, name)) for name in sorted(results)
        ]
    return {experiment: runs for experiment, runs in grouped.items() if runs}


def _group_runs(
    runs: Iterable[str],
    experiment: Optional[str],
    outputs_root: Path,
    train_scores: Path,
) -> Dict[str, List[str]]:
    run_list = list(runs)
    if run_list:
        if experiment is not None:
            if experiment not in EXPERIMENTS:
                raise ValueError(f"unsupported test-slice experiment {experiment!r}")
            return {experiment: run_list}
        grouped: Dict[str, List[str]] = {}
        for run in run_list:
            grouped.setdefault(_infer_experiment(run), []).append(run)
        return grouped

    if train_scores.exists():
        grouped = _runs_from_train_scores(train_scores)
        if grouped:
            return grouped

    return _enumerate_runs(outputs_root)


def _resolve_run_path(run: str, outputs_root: Path) -> Path:
    run_path = Path(run)
    if run_path.exists():
        return run_path
    return outputs_root / run


def _evaluate_one(
    run: str,
    *,
    experiment: str,
    outputs_root: Path,
    manifest: Optional[Path],
    chunk_size: int,
    target_key: Optional[str],
    pred_key: Optional[str],
) -> Dict[str, Any]:
    config = EXPERIMENTS[experiment]
    selected_ids = set(config["case_ids"])
    run_path = _resolve_run_path(run, outputs_root)
    pairs = find_pairs(run_path, manifest=manifest, workspace=Path.cwd())
    by_id = {str(pair["id"]): pair for pair in pairs}
    missing = sorted(selected_ids - set(by_id))
    if missing:
        raise ValueError(
            f"{run} is missing held-out test cases for {experiment}: {missing}"
        )

    per_case = []
    for case_id in sorted(selected_ids):
        pair = by_id[case_id]
        target = _load_npz_points(pair["target"], key=target_key)
        pred = _load_npz_points(pair["pred"], key=pred_key)
        metrics = point_cloud_metrics(
            target,
            pred,
            fscore_threshold=float(config["fscore_threshold"]),
            chunk_size=chunk_size,
        )
        per_case.append({"id": case_id, "slice": SLICE, **metrics})

    aggregate = mean_metrics(
        [{key: value for key, value in row.items() if key not in {"id", "slice"}} for row in per_case]
    )
    aggregate["num_cases"] = len(per_case)
    aggregate["fscore_threshold"] = float(config["fscore_threshold"])
    return {"name": _run_name(run), "aggregate": aggregate, "per_case": per_case}


def evaluate(
    grouped_runs: Dict[str, List[str]],
    *,
    outputs_root: Path,
    manifest: Optional[Path],
    scoring_dir: Path,
    chunk_size: int,
    target_key: Optional[str],
    pred_key: Optional[str],
) -> Dict[str, Any]:
    if not grouped_runs:
        raise FileNotFoundError(
            "no train-score method entries or output runs found for held-out scoring"
        )

    scores: Dict[str, Any] = {
        "slice": SLICE,
        "split": SPLIT_DESCRIPTION,
        "experiments": {},
        "per_case": {},
    }
    for experiment, runs in sorted(grouped_runs.items()):
        if experiment not in EXPERIMENTS:
            raise ValueError(f"unsupported test-slice experiment {experiment!r}")
        run_results = [
            _evaluate_one(
                run,
                experiment=experiment,
                outputs_root=outputs_root,
                manifest=manifest,
                chunk_size=chunk_size,
                target_key=target_key,
                pred_key=pred_key,
            )
            for run in runs
        ]
        scores["experiments"][experiment] = {
            "results": {row["name"]: row["aggregate"] for row in run_results}
        }
        scores["per_case"][experiment] = {
            row["name"]: row["per_case"] for row in run_results
        }

    scoring_dir.mkdir(parents=True, exist_ok=True)
    output_path = scoring_dir / OUTPUT_FILE
    output_path.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n")
    return scores


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", help="Run names under outputs/ or direct output directories")
    parser.add_argument("--outputs-root", default="outputs", type=Path)
    parser.add_argument("--manifest", type=Path, help="Optional JSON/JSONL/CSV pair manifest")
    parser.add_argument("--scoring-dir", default=Path("scoring"), type=Path)
    parser.add_argument("--experiment", choices=sorted(EXPERIMENTS), help="Score all supplied runs under one experiment")
    parser.add_argument("--fscore-threshold", type=float, help="Accepted for evaluate.sh CLI compatibility; split thresholds are fixed")
    parser.add_argument("--chunk-size", default=4096, type=int)
    parser.add_argument("--target-key", help="Array key inside target .npz files")
    parser.add_argument("--pred-key", help="Array key inside prediction .npz files")
    parser.add_argument("--merge-existing", action="store_true", help="Accepted for evaluate.sh CLI compatibility; ignored")
    parser.add_argument(
        "--train-scores",
        type=Path,
        help="Train-slice score file to mirror; defaults to <scoring-dir>/scores_train.json",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    del args.fscore_threshold, args.merge_existing
    train_scores = args.train_scores or args.scoring_dir / "scores_train.json"
    grouped_runs = _group_runs(
        args.runs,
        args.experiment,
        args.outputs_root,
        train_scores,
    )
    evaluate(
        grouped_runs,
        outputs_root=args.outputs_root,
        manifest=args.manifest,
        scoring_dir=args.scoring_dir,
        chunk_size=args.chunk_size,
        target_key=args.target_key,
        pred_key=args.pred_key,
    )


if __name__ == "__main__":
    main()
