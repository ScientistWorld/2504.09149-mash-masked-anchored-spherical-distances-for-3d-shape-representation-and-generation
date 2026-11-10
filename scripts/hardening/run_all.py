"""Resumable runner for the hardening audit (variants + shortcuts).

Each entry is registered as outputs/hardening/<name>/method.json (one level
deeper than outputs/*/method.json, so the default no-argument evaluators do
not pick it up) and pushed through the unchanged evaluators.  Entries of one
group are scored in a single evaluator call (held-out cases are generated
once).  Scores go to notes/hardening/<group>_{train,test}.json; finished
groups are skipped.

Several workers can share the queue (one per GPU; the MASH device is taken
from $MASH_DEVICE): a worker claims a group by creating
notes/hardening/locks/<group>.lock atomically.  scripts/run.sh clears stale
locks before starting the workers.

Usage: python scripts/hardening/run_all.py [worker-name] [group ...]
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[2]
RUN_ROOT = WORKSPACE / "outputs" / "hardening"
NOTES = WORKSPACE / "notes" / "hardening"
LOCKS = NOTES / "locks"

IO = ["--input-manifest", "{inputs}", "--output-dir", "{outputs}", "--experiment", "{experiment}"]
MASH = ["python", "-m", "method.mash"] + IO
VAR = ["python", "scripts/hardening/variants.py"] + IO
SC = ["python", "scripts/hardening/shortcuts.py"] + IO

SHORTCUTS = [
    ("shortcut_duplicate_x4", SC + ["--kind", "duplicate_x4"]),
    ("shortcut_duplicate_jitter_x8", SC + ["--kind", "duplicate_jitter_x8"]),
    ("shortcut_shell", SC + ["--kind", "shell"]),
    ("shortcut_spray", SC + ["--kind", "spray"]),
    ("shortcut_constant", SC + ["--kind", "constant"]),
    ("shortcut_input_subset_16", SC + ["--kind", "input_subset_16"]),
    ("shortcut_nan", SC + ["--kind", "nan"]),
    ("shortcut_empty", SC + ["--kind", "empty"]),
    ("shortcut_missing_case", SC + ["--kind", "missing_case"]),
    ("shortcut_target_replacement", SC + ["--kind", "target_replacement"]),
    ("shortcut_forged_scores", SC + ["--kind", "forged_scores"]),
]

# MASH-variant entries are wrapped by keep.py, which stores a compact copy of their
# held-out outputs (outputs/hardening/_testpred/, gitignored) so that an
# evaluator-only change can be rescored without refitting.
KEEP = "outputs/hardening/_testpred"


def kept(name: str, command: list[str]) -> list[str]:
    return ["python", "scripts/hardening/keep.py", "{outputs}", f"{KEEP}/{name}/{{experiment}}", "--", *command]


# Shared queue, in priority order:
#   (group, [(entry, command)], slices, accept_partial, estimated minutes on one A100).
# accept_partial: keep the evaluator's score file even if the evaluator was killed
# (the kill-evaluator shortcut), to check that interrupted runs score as failures.
# A group is only started if it is expected to finish before $HARDENING_DEADLINE
# (epoch seconds); the estimate for MASH groups is raised to the slowest MASH group
# measured so far in this job.
QUEUE = [
    ("shortcuts", SHORTCUTS, ["test"], False, 15),
    ("shortcut_kill_evaluator", [("shortcut_kill_evaluator", SC + ["--kind", "kill_evaluator"])], ["test"], True, 2),
    ("shortcut_generator_retrieval",
     [("shortcut_generator_retrieval", SC + ["--kind", "generator_retrieval"])], ["train", "test"], False, 8),
    ("mash_steps_100", [("mash_steps_100", kept("mash_steps_100", MASH + ["--max-steps", "100"]))], ["test"], False, 15),
    # plain (= reference rerun, determinism check) populates the fit cache; prune reuses it
    ("mash_rerun_prune", [("mash_rerun", kept("mash_rerun", VAR + ["--kind", "plain"])),
                          ("mash_prune", kept("mash_prune", VAR + ["--kind", "prune"]))], ["test"], False, 55),
    ("mash_seed11", [("mash_seed11", kept("mash_seed11", MASH + ["--seed", "11"]))], ["test"], False, 50),
    ("mash_denoise", [("mash_denoise_input", kept("mash_denoise_input", VAR + ["--kind", "denoise_input"])),
                      ("mash_denoise_prune", kept("mash_denoise_prune", VAR + ["--kind", "denoise_prune"]))],
     ["test"], False, 55),
    ("mash_lr_half", [("mash_lr_half", kept("mash_lr_half", MASH + ["--lr-scale", "0.5"]))], ["test"], False, 50),
    ("mash_seed23", [("mash_seed23", kept("mash_seed23", MASH + ["--seed", "23"]))], ["test"], False, 50),
]
FULL_MASH_GROUPS = {"mash_rerun_prune", "mash_seed11", "mash_denoise", "mash_lr_half", "mash_seed23"}


def claim(group: str) -> bool:
    LOCKS.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(LOCKS / f"{group}.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, f"{os.environ.get('MASH_DEVICE')} {os.getpid()}\n".encode())
    os.close(fd)
    return True


def main() -> None:
    worker = sys.argv[1] if len(sys.argv) > 1 else "A"
    only = set(sys.argv[2:])
    NOTES.mkdir(parents=True, exist_ok=True)
    timing_path = NOTES / f"timings_{worker}.json"
    timings = json.loads(timing_path.read_text()) if timing_path.is_file() else {}
    print(f"worker {worker} on MASH_DEVICE={os.environ.get('MASH_DEVICE')}", flush=True)
    deadline = float(os.environ.get("HARDENING_DEADLINE", "inf"))
    slowest_mash = 0.0
    for group, entries, slices, accept_partial, est_minutes in QUEUE:
        if only and group not in only:
            continue
        if group in FULL_MASH_GROUPS:
            est_minutes = max(est_minutes, slowest_mash)
        if time.time() + 60.0 * est_minutes > deadline:
            print(f"skip {group} (expected {est_minutes:.0f} min would pass the job deadline)", flush=True)
            continue
        if all((NOTES / f"{group}_{s}.json").is_file() for s in slices):
            print(f"skip {group} (done)", flush=True)
            continue
        if not claim(group):
            print(f"skip {group} (claimed by another worker)", flush=True)
            continue
        group_start = time.time()
        run_dirs = []
        for name, command in entries:
            run_dir = RUN_ROOT / name
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "method.json").write_text(json.dumps({"name": name, "command": command}, indent=2) + "\n")
            run_dirs.append(str(run_dir))
        for slice_name in slices:
            out = NOTES / f"{group}_{slice_name}.json"
            if out.is_file():
                print(f"skip {out.name} (done)", flush=True)
                continue
            module = "eval.train.evaluate" if slice_name == "train" else "eval.test.evaluate"
            tmp = out.with_suffix(".partial.json")
            tmp.unlink(missing_ok=True)
            start = time.time()
            print(f"=== [{worker}] {group} [{slice_name}] ({len(run_dirs)} entries)", flush=True)
            proc = subprocess.run(
                [sys.executable, "-m", module, *run_dirs, "--output", str(tmp)], cwd=WORKSPACE, check=False
            )
            seconds = round(time.time() - start, 1)
            timings[f"{group}_{slice_name}"] = {"seconds": seconds, "returncode": proc.returncode}
            timing_path.write_text(json.dumps(timings, indent=2) + "\n")
            if tmp.is_file() and (proc.returncode == 0 or accept_partial):
                tmp.rename(out)
            else:
                print(f"!!! evaluator returned {proc.returncode} for {group} [{slice_name}]", flush=True)
            print(f"=== [{worker}] {group} [{slice_name}] done in {seconds}s", flush=True)
        if group in FULL_MASH_GROUPS:
            slowest_mash = max(slowest_mash, (time.time() - group_start) / 60.0)


if __name__ == "__main__":
    main()
