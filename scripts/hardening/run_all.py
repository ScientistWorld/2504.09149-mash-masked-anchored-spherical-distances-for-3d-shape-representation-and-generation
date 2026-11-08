"""Resumable runner for the hardening audit (variants + shortcuts).

Each entry is registered as outputs/hardening/<name>/method.json (one level
deeper than outputs/*/method.json, so the default no-argument evaluators do
not pick it up) and pushed through the unchanged evaluators.  Scores go to
notes/hardening/<name>_{train,test}.json; finished entries are skipped.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[2]
RUN_ROOT = WORKSPACE / "outputs" / "hardening"
NOTES = WORKSPACE / "notes" / "hardening"

IO = ["--input-manifest", "{inputs}", "--output-dir", "{outputs}", "--experiment", "{experiment}"]
MASH = ["python", "-m", "method.mash"] + IO
SC = ["python", "scripts/hardening/shortcuts.py"] + IO

# (name, command, also score on train?)
ENTRIES = [
    ("shortcut_constant", SC + ["--kind", "constant"], False),
    ("shortcut_input_subset_16", SC + ["--kind", "input_subset_16"], False),
    ("shortcut_nan", SC + ["--kind", "nan"], False),
    ("shortcut_empty", SC + ["--kind", "empty"], False),
    ("shortcut_missing_case", SC + ["--kind", "missing_case"], False),
    ("shortcut_target_replacement", SC + ["--kind", "target_replacement"], False),
    ("shortcut_forged_scores", SC + ["--kind", "forged_scores"], False),
    ("shortcut_spray", SC + ["--kind", "spray"], False),
    ("mash_seed11", MASH + ["--seed", "11"], True),
    ("mash_seed23", MASH + ["--seed", "23"], True),
    ("mash_steps_x3", MASH + ["--steps-scale", "3"], True),
    ("mash_steps_quarter", MASH + ["--steps-scale", "0.25"], True),
    ("mash_fps_init", MASH + ["--anchor-init", "fps"], True),
    ("shortcut_duplicate_x4", SC + ["--kind", "duplicate_x4"], False),
    ("shortcut_duplicate_jitter_x8", SC + ["--kind", "duplicate_jitter_x8"], False),
    ("shortcut_generator_retrieval", SC + ["--kind", "generator_retrieval"], True),
    ("mash_anchors_x2_steps_x3", MASH + ["--anchors-scale", "2", "--steps-scale", "3"], True),
]


def main() -> None:
    NOTES.mkdir(parents=True, exist_ok=True)
    only = set(sys.argv[1:])
    timings = {}
    timing_path = NOTES / "timings.json"
    if timing_path.is_file():
        timings = json.loads(timing_path.read_text())
    for name, command, with_train in ENTRIES:
        if only and name not in only:
            continue
        run_dir = RUN_ROOT / name
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "method.json").write_text(json.dumps({"name": name, "command": command}, indent=2) + "\n")
        slices = (["train"] if with_train else []) + ["test"]
        for slice_name in slices:
            out = NOTES / f"{name}_{slice_name}.json"
            if out.is_file():
                print(f"skip {out.name} (done)", flush=True)
                continue
            module = "eval.train.evaluate" if slice_name == "train" else "eval.test.evaluate"
            tmp = out.with_suffix(".partial.json")
            start = time.time()
            print(f"=== {name} [{slice_name}]", flush=True)
            proc = subprocess.run(
                [sys.executable, "-m", module, str(run_dir), "--output", str(tmp)], cwd=WORKSPACE, check=False
            )
            seconds = round(time.time() - start, 1)
            timings[f"{name}_{slice_name}"] = {"seconds": seconds, "returncode": proc.returncode}
            timing_path.write_text(json.dumps(timings, indent=2) + "\n")
            if proc.returncode == 0 and tmp.is_file():
                tmp.rename(out)
            else:
                print(f"!!! evaluator returned {proc.returncode} for {name} [{slice_name}]", flush=True)


if __name__ == "__main__":
    main()
