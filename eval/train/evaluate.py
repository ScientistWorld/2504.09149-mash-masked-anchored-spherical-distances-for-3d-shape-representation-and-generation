"""Visible train-split evaluator for the surface-reconstruction gym.

Method interface (identical for the train and the held-out test split)
---------------------------------------------------------------------
A method is a directory ``outputs/<run>/`` containing ``method.json``::

    {
      "command": ["python", "-m", "my_package.reconstruct",
                  "--input-manifest", "{inputs}",
                  "--output-dir", "{outputs}",
                  "--experiment", "{experiment}"]
    }

Optionally ``"commands": {"<experiment>": [...]}`` overrides the command for
one experiment.  For every experiment the evaluator writes ``{inputs}``, a JSON
file ``{"experiment": ..., "cases": [{"id": ..., "input": "/abs/path.npy"}]}``
whose input arrays are (N, 3) float32 unoriented point clouds, runs the
command from the workspace root, and then reads exactly one file per case:
``{outputs}/<id>.npy``, a (P, 3) array of points on the reconstructed surface.
Nothing else the method writes is read.  Every number below is recomputed
here from those arrays and the clean targets.

A run fails all experiments (and receives the worst value of every metric) if
the command exits non-zero, if any
case file is missing or not a finite (P, 3) array with 1 <= P <= 500000, or if
its mean F-score is below the F-score of simply returning the input points.
Every (experiment, run) entry is written as a failure before any command runs
and replaced once that run is scored; the score file is rewritten after every
run, so an interrupted evaluation leaves worst values rather than gaps.

Usage::

    python -m eval.train.evaluate                       # every outputs/*/method.json
    python -m eval.train.evaluate outputs/my_run        # selected runs (merged into the file)
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from eval.train import metrics as M
from eval.train.sandbox import restrict_method_fs


WORKSPACE = Path(__file__).resolve().parents[2]
SLICE = "train"
FORMAT_VERSION = 3
DEFAULT_OUTPUT = WORKSPACE / "scoring" / "scores_train.json"
OUTPUTS_ROOT = WORKSPACE / "outputs"
DATA_ROOT = WORKSPACE / "data" / "generated" / "train"
EXPERIMENTS = (
    "procedural_reconstruction",
    "procedural_noisy_reconstruction",
    "procedural_sparse_reconstruction",
    "procedural_nonuniform_reconstruction",
)

NOT_EVALUATED = "not evaluated: the evaluation stopped before this run was scored"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def load_cases(experiment: str) -> list[dict]:
    from data import procedural_shapes

    manifest = DATA_ROOT / experiment / "manifest.json"
    if not procedural_shapes.split_is_current(DATA_ROOT, experiment):
        procedural_shapes.write_split(DATA_ROOT, [experiment])
    payload = json.loads(manifest.read_text())
    cases = []
    for row in payload["cases"]:
        input_path = Path(row["input"])
        target_path = Path(row["target"])
        cases.append(
            {
                "id": str(row["id"]),
                "input_path": input_path if input_path.is_absolute() else WORKSPACE / input_path,
                "target_path": target_path if target_path.is_absolute() else WORKSPACE / target_path,
            }
        )
    for case in cases:
        case["target"] = M.prepare_target(np.load(case["target_path"]))
    return cases


# ---------------------------------------------------------------------------
# Running a method
# ---------------------------------------------------------------------------


def discover_runs() -> list[Path]:
    return sorted(path.parent for path in OUTPUTS_ROOT.glob("*/method.json"))


def load_spec(run_dir: Path) -> dict:
    spec = json.loads((run_dir / "method.json").read_text())
    if not isinstance(spec, dict):
        raise ValueError(f"{run_dir}/method.json must be a JSON object")
    return spec


def command_for(spec: dict, experiment: str, inputs: Path, outputs: Path) -> list[str]:
    template = (spec.get("commands") or {}).get(experiment, spec.get("command"))
    if not isinstance(template, list) or not template or not all(isinstance(p, str) for p in template):
        raise ValueError("method.json needs a non-empty 'command' list of strings")
    return [
        part.replace("{inputs}", str(inputs)).replace("{outputs}", str(outputs)).replace("{experiment}", experiment)
        for part in template
    ]


def run_method(run_dir: Path, experiment: str, cases: list[dict], reuse: bool) -> tuple[Path, str | None, float]:
    """Run the method on the experiment's inputs; return (prediction dir, error, seconds)."""

    work = run_dir / SLICE / experiment
    pred_dir = work / "pred"
    if reuse and all((pred_dir / f"{case['id']}.npy").is_file() for case in cases):
        return pred_dir, None, 0.0
    if pred_dir.exists():
        shutil.rmtree(pred_dir)
    pred_dir.mkdir(parents=True)
    inputs = work / "inputs.json"
    inputs.write_text(
        json.dumps(
            {
                "experiment": experiment,
                "cases": [{"id": case["id"], "input": str(case["input_path"])} for case in cases],
            },
            indent=2,
        )
        + "\n"
    )
    try:
        cmd = command_for(load_spec(run_dir), experiment, inputs, pred_dir)
    except (ValueError, json.JSONDecodeError) as exc:
        return pred_dir, f"invalid method.json: {exc}", 0.0
    start = time.time()
    try:
        with open(work / "run.log", "w") as log:
            proc = subprocess.run(
                cmd, cwd=WORKSPACE, stdout=log, stderr=subprocess.STDOUT, check=False, preexec_fn=restrict_method_fs
            )
    except OSError as exc:
        return pred_dir, f"command could not be started: {exc}", time.time() - start
    if proc.returncode != 0:
        return pred_dir, f"command exited with code {proc.returncode} (see {work / 'run.log'})", time.time() - start
    return pred_dir, None, time.time() - start


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def score_experiment(
    run_dir: Path, experiment: str, cases: list[dict], baseline: dict[str, float], reuse: bool
) -> dict:
    pred_dir, error, seconds = run_method(run_dir, experiment, cases, reuse)
    rows: list[dict] = []
    if error is None:
        for case in cases:
            try:
                pred = M.load_prediction(pred_dir / f"{case['id']}.npy")
            except M.InvalidPrediction as exc:
                error = f"case {case['id']}: {exc}"
                break
            target = case["target"]
            rows.append({"id": case["id"], **M.case_metrics(pred, target)})
    status = {"failed": False, "reason": None, "seconds": round(seconds, 2)}
    if error is None:
        mean = M.aggregate(rows)
        if mean["fscore"] < baseline["fscore"]:
            error = (
                f"mean F-score {mean['fscore']:.4f} is below the copied-input reference "
                f"{baseline['fscore']:.4f} (task not solved)"
            )
    if error is not None:
        status.update({"failed": True, "reason": error})
        return {"aggregate": M.failure_metrics(), "per_case": rows, "status": status}
    return {"aggregate": mean, "per_case": rows, "status": status}


def copied_input_reference(cases: list[dict]) -> dict[str, float]:
    rows = [M.case_metrics(np.load(case["input_path"]), case["target"]) for case in cases]
    return M.aggregate(rows)


def load_existing(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError:
        return None
    if payload.get("format_version") != FORMAT_VERSION or payload.get("slice") != SLICE:
        return None
    return payload


def fail_run(scores, name, reason):
    for experiment in EXPERIMENTS:
        scores['experiments'].setdefault(experiment, {'results': {}})['results'][name] = M.failure_metrics()
        scores['per_case'].setdefault(experiment, {})[name] = []
        scores['status'].setdefault(experiment, {})[name] = dict(failed=True, reason=reason, seconds=0.)


def evaluate(run_dirs: list[Path], experiments: list[str], output: Path, merge: bool, reuse: bool) -> dict:
    scores = (load_existing(output) if merge else None) or {
        "format_version": FORMAT_VERSION,
        "slice": SLICE,
        "split": "Visible procedural train split generated by data/procedural_shapes.py.",
        "evaluation": M.evaluation_settings(),
        "experiments": {},
        "per_case": {},
        "status": {},
        "input_reference": {},
    }
    scores["evaluation"] = M.evaluation_settings()
    failed_runs = set()
    pending = {run.name: {} for run in run_dirs}
    # Every (experiment, run) starts as a failure and is overwritten once scored; the
    # file is rewritten after each run, so an interrupted evaluation leaves worst values.
    for experiment in EXPERIMENTS:
        exp_entry = scores["experiments"].setdefault(experiment, {"results": {}})
        for run_dir in run_dirs:
            exp_entry["results"][run_dir.name] = M.failure_metrics()
            scores["per_case"].setdefault(experiment, {})[run_dir.name] = []
            scores["status"].setdefault(experiment, {})[run_dir.name] = {
                "failed": True, "reason": NOT_EVALUATED, "seconds": 0.0,
            }
    save_scores(scores, output)
    for experiment in experiments:
        cases = load_cases(experiment)
        baseline = copied_input_reference(cases)
        scores["input_reference"][experiment] = baseline
        scores["evaluation"].setdefault("num_cases", {})[experiment] = len(cases)
        results = scores["experiments"].setdefault(experiment, {"results": {}})["results"]
        per_case = scores["per_case"].setdefault(experiment, {})
        status = scores["status"].setdefault(experiment, {})
        for run_dir in run_dirs:
            name = run_dir.name
            if name in failed_runs:
                continue
            print(f"[{SLICE}] {experiment} :: {name}", flush=True)
            try:
                outcome = score_experiment(run_dir, experiment, cases, baseline, reuse)
            except Exception as exc:  # noqa: BLE001 - anything unexpected about a run's outputs fails that run
                outcome = {
                    "aggregate": M.failure_metrics(),
                    "per_case": [],
                    "status": {"failed": True, "reason": f"scoring error: {exc!r}", "seconds": 0.0},
                }
            pending[name][experiment] = outcome
            if outcome['status']['failed']:
                failed_runs.add(name)
                fail_run(scores, name, outcome['status']['reason'])
            elif set(pending[name]) == set(EXPERIMENTS):
                # Publish a complete successful run atomically. An interruption earlier
                # leaves worst numbers in every experiment, including finished ones.
                for done_exp, done in pending[name].items():
                    scores['experiments'][done_exp]['results'][name] = done['aggregate']
                    scores['per_case'][done_exp][name] = done['per_case']
                    scores['status'][done_exp][name] = done['status']
            save_scores(scores, output)
            flag = "FAILED: " + outcome["status"]["reason"] if outcome["status"]["failed"] else "ok"
            print(
                f"    chamfer_l1={outcome['aggregate']['chamfer_l1']:.5f} fscore={outcome['aggregate']['fscore']:.4f} {flag}",
                flush=True,
            )
    save_scores(scores, output)
    print(f"wrote {output}")
    return scores


def save_scores(scores: dict, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(f".{output.name}.tmp")
    tmp.write_text(json.dumps(scores, indent=2, sort_keys=False) + "\n")
    tmp.replace(output)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Score methods on the visible train split.")
    parser.add_argument("runs", nargs="*", help="run directories containing method.json (default: all under outputs/)")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--experiments", nargs="+", default=list(EXPERIMENTS), choices=list(EXPERIMENTS))
    parser.add_argument(
        "--reuse-predictions",
        action="store_true",
        help="skip running a method when all of its train predictions already exist",
    )
    args = parser.parse_args(argv)
    if args.runs:
        run_dirs = []
        for run in args.runs:
            path = Path(run)
            if not path.is_absolute() and not path.exists():
                path = OUTPUTS_ROOT / run
            if not (path / "method.json").is_file():
                raise SystemExit(f"{path} has no method.json")
            run_dirs.append(path.resolve())
    else:
        run_dirs = [path.resolve() for path in discover_runs()]
    if not run_dirs:
        raise SystemExit("no methods found: create outputs/<run>/method.json (see the docstring)")
    evaluate(run_dirs, args.experiments, Path(args.output), merge=bool(args.runs), reuse=args.reuse_predictions)


if __name__ == "__main__":
    sys.exit(main())
