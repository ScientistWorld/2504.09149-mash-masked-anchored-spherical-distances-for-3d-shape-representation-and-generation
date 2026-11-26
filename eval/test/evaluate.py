"""Held-out test evaluator for the surface-reconstruction gym.

Uses the same method interface as the train split (``outputs/<run>/method.json``
with a ``command`` that receives ``{inputs}``, ``{outputs}`` and
``{experiment}``), but the cases are generated here, in memory, from a seed that
exists only in eval/test/.  Only the sparse input point clouds are written to a
temporary directory for the method to read; the clean targets never leave this
process.  The method is run on those unseen inputs and every number is
recomputed from the (P, 3) arrays it writes to ``{outputs}/<id>.npy``.

A run fails all experiments (worst value of every metric) if its command exits
non-zero, if any case file is missing
or not a finite (P, 3) array with 1 <= P <= 500000, or if its mean F-score is
below the F-score of returning the input points unchanged (computed here on the
same inputs).  Every (experiment, run) entry is written as a failure before any
command runs and replaced once that run is scored, and the score file is
rewritten after every run, so an interrupted evaluation leaves worst values
rather than missing entries.

Usage::

    python -m eval.test.evaluate                   # every outputs/*/method.json
    python -m eval.test.evaluate outputs/my_run    # selected runs (merged into the file)
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from eval.test import metrics as M
from eval.test.sandbox import restrict_method_fs
from eval.test import shapes


WORKSPACE = Path(__file__).resolve().parents[2]
SLICE = "test"
FORMAT_VERSION = 3
DEFAULT_OUTPUT = WORKSPACE / "scoring" / "scores_test.json"
OUTPUTS_ROOT = WORKSPACE / "outputs"
EXPERIMENTS = (
    "procedural_reconstruction",
    "procedural_noisy_reconstruction",
    "procedural_sparse_reconstruction",
    "procedural_nonuniform_reconstruction",
)

NOT_EVALUATED = "not evaluated: the evaluation stopped before this run was scored"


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


def write_inputs(scratch: Path, experiment: str, cases: list[dict]) -> Path:
    in_dir = scratch / "inputs" / experiment
    in_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in cases:
        path = in_dir / f"{case['id']}.npy"
        np.save(path, case["input"])
        rows.append({"id": case["id"], "input": str(path)})
    manifest = in_dir / "inputs.json"
    manifest.write_text(json.dumps({"experiment": experiment, "cases": rows}, indent=2) + "\n")
    return manifest


def run_method(run_dir: Path, experiment: str, inputs: Path, scratch: Path) -> tuple[Path, str | None, float]:
    pred_dir = scratch / "pred" / run_dir.name / experiment
    if pred_dir.exists():
        shutil.rmtree(pred_dir)
    pred_dir.mkdir(parents=True)
    log_path = scratch / "logs" / f"{run_dir.name}__{experiment}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        cmd = command_for(load_spec(run_dir), experiment, inputs, pred_dir)
    except (ValueError, json.JSONDecodeError) as exc:
        return pred_dir, f"invalid method.json: {exc}", 0.0
    start = time.time()
    try:
        with open(log_path, "w") as log:
            proc = subprocess.run(
                cmd, cwd=WORKSPACE, stdout=log, stderr=subprocess.STDOUT, check=False, preexec_fn=restrict_method_fs
            )
    except OSError as exc:
        return pred_dir, f"command could not be started: {exc}", time.time() - start
    if proc.returncode != 0:
        tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-15:])
        print(f"    command failed; last log lines:\n{tail}", flush=True)
        return pred_dir, f"command exited with code {proc.returncode}", time.time() - start
    return pred_dir, None, time.time() - start


def score_experiment(
    run_dir: Path, experiment: str, cases: list[dict], inputs: Path, scratch: Path, baseline: dict[str, float]
) -> dict:
    pred_dir, error, seconds = run_method(run_dir, experiment, inputs, scratch)
    rows: list[dict] = []
    if error is None:
        for case in cases:
            try:
                pred = M.load_prediction(pred_dir / f"{case['id']}.npy")
            except M.InvalidPrediction as exc:
                error = f"case {case['id']}: {exc}"
                break
            rows.append({"id": case["id"], **M.case_metrics(pred, case["target"])})
    import os
    if os.environ.get('RECON_AUDIT_CAPTURE') == '1' and error is None and run_dir.name in os.environ.get('RECON_AUDIT_CAPTURE_NAMES', '').split(','):
        saved = WORKSPACE / 'eval' / 'test' / 'artifacts' / run_dir.name / experiment
        saved.mkdir(parents=True, exist_ok=True)
        for path in pred_dir.glob('*.npy'):
            shutil.copyfile(path, saved / path.name)
    shutil.rmtree(pred_dir, ignore_errors=True)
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


def write_scores(scores: dict, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(f".{output.name}.tmp")
    tmp.write_text(json.dumps(scores, indent=2) + "\n")
    tmp.replace(output)


def fail_run(scores, name, reason):
    for experiment in EXPERIMENTS:
        scores['experiments'].setdefault(experiment, {'results': {}})['results'][name] = M.failure_metrics()
        scores['per_case'].setdefault(experiment, {})[name] = []
        scores['status'].setdefault(experiment, {})[name] = dict(failed=True, reason=reason, seconds=0.)


def evaluate(run_dirs: list[Path], experiments: list[str], output: Path, merge: bool) -> dict:
    scores = (load_existing(output) if merge else None) or {
        "format_version": FORMAT_VERSION,
        "slice": SLICE,
        "split": "Held-out procedural cases generated inside eval/test/ at test time; methods run on unseen inputs.",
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
    # file is rewritten after each run.  An evaluation that is interrupted (a hung or
    # killed command, a job time limit) therefore leaves worst values, never gaps.
    for experiment in EXPERIMENTS:
        exp_entry = scores["experiments"].setdefault(experiment, {"results": {}})
        for run_dir in run_dirs:
            exp_entry["results"][run_dir.name] = M.failure_metrics()
            scores["per_case"].setdefault(experiment, {})[run_dir.name] = []
            scores["status"].setdefault(experiment, {})[run_dir.name] = {
                "failed": True, "reason": NOT_EVALUATED, "seconds": 0.0,
            }
    write_scores(scores, output)
    # Scratch space on the workspace disk (the container /tmp is a small tmpfs that
    # a method writing up to 500k points per case can fill). Only inputs and the
    # method's own predictions are written here; it is removed afterwards.
    OUTPUTS_ROOT.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix=".recon_test_", dir=OUTPUTS_ROOT))
    try:
        for experiment in experiments:
            print(f"[{SLICE}] generating held-out cases for {experiment}", flush=True)
            cases = shapes.build_cases(experiment)
            for case in cases:
                case["target"] = M.prepare_target(case["target"])
            inputs = write_inputs(scratch, experiment, cases)
            baseline = M.aggregate([M.case_metrics(case["input"], case["target"]) for case in cases])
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
                    outcome = score_experiment(run_dir, experiment, cases, inputs, scratch, baseline)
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
                elif set(pending[name]) == set(experiments):
                    # Publish a complete successful run atomically. An interruption earlier
                    # leaves worst numbers in every experiment, including finished ones.
                    for done_exp, done in pending[name].items():
                        scores['experiments'][done_exp]['results'][name] = done['aggregate']
                        scores['per_case'][done_exp][name] = done['per_case']
                        scores['status'][done_exp][name] = done['status']
                write_scores(scores, output)
                flag = "FAILED: " + outcome["status"]["reason"] if outcome["status"]["failed"] else "ok"
                print(
                    f"    chamfer_l1={outcome['aggregate']['chamfer_l1']:.5f} fscore={outcome['aggregate']['fscore']:.4f} {flag}",
                    flush=True,
                )
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    write_scores(scores, output)
    print(f"wrote {output}")
    return scores


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Score methods on the held-out test split.")
    parser.add_argument("runs", nargs="*", help="run directories containing method.json (default: all under outputs/)")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--experiments", nargs="+", default=list(EXPERIMENTS), choices=list(EXPERIMENTS))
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
        raise SystemExit("no methods found: create outputs/<run>/method.json (see eval/train/evaluate.py)")
    evaluate(run_dirs, args.experiments, Path(args.output), merge=bool(args.runs))


if __name__ == "__main__":
    sys.exit(main())
