"""Time the reference method on CPU (2 train cases per experiment) to document hidden-test cost without a GPU."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[2]


def main() -> None:
    out = {}
    for experiment in (
        "procedural_reconstruction",
        "procedural_sparse_noisy_reconstruction",
        "procedural_nonuniform_reconstruction",
    ):
        manifest = json.loads((WORKSPACE / "data/generated/train" / experiment / "manifest.json").read_text())
        with tempfile.TemporaryDirectory(dir=WORKSPACE / "outputs") as tmp:
            tmp = Path(tmp)
            inputs = tmp / "inputs.json"
            cases = [{"id": c["id"], "input": str(WORKSPACE / c["input"])} for c in manifest["cases"][:2]]
            inputs.write_text(json.dumps({"experiment": experiment, "cases": cases}))
            start = time.time()
            subprocess.run(
                [sys.executable, "-m", "method.mash", "--input-manifest", str(inputs), "--output-dir", str(tmp / "pred"),
                 "--experiment", experiment, "--device", "cpu"],
                cwd=WORKSPACE, check=True,
            )
            out[experiment] = round((time.time() - start) / len(cases), 1)
            print(experiment, out[experiment], "s/case on 1 CPU", flush=True)
    (WORKSPACE / "notes/hardening/cpu_timing.json").write_text(json.dumps({"seconds_per_case_cpu": out}, indent=2) + "\n")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
