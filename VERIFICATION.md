# Verification Report

## Initial Assessment

The workspace started this verification pass at `core_claim_plus`. The package
is substantially complete: briefing files exist, evaluation is artifact-based
and method-agnostic, train/test scoring artifacts are present, and
`python validate.py --compare` passes on the saved outputs. The saved scores
show the reproduced method beating the sparse-input baseline on the two
packaged procedural reconstruction experiments.

## Issues Found

- Critical: `method/mash.py` did not exactly follow the paper's per-iteration
  ray filtering. Rays outside the current view cone were clamped to the mask
  boundary with low soft weights, and the coverage term still saw those
  clamped samples. This could materially change the optimization objective.
- Minor: the two scaled procedural experiments in `scoring/reference.json`
  were described as local substitutes, but did not include explicit `notes`
  fields saying their values are not paper-published ShapeNet/Objaverse
  numbers.
- Not an issue: method-agnostic files (`briefing/problem.md`,
  `briefing/evaluation.md`, `scoring/EXPERIMENTS.md`, `eval/`, and `data/`)
  do not expose the paper's algorithmic design. The high-level constraint and
  direction files are suitable for from-scratch agents.

## Fixes Applied

- Replaced the soft/clamped outside-ray handling in `method/mash.py` with the
  paper's non-differentiable mask filtering: only Fibonacci rays whose angle is
  inside the current anisotropic view cone are sampled and used by the losses.
- Added explicit `notes` fields to the two local procedural experiments in
  `scoring/reference.json`.
- Removed local Python `__pycache__` directories.
- Ran lightweight checks: `python -m py_compile ...` passed, and
  `python validate.py --compare` still passes against the currently saved
  scores.

## Final Judgment

The workspace is structurally ready for gym use, but because executable method
semantics changed during final verification, the saved reproduction scores need
to be refreshed by a compute job before a final `done` signal. The job submitted
from this verification pass reruns `scripts/reproduce.sh`, which regenerates
both packaged experiments and writes fresh `scoring/scores.json`.

- Milestone: core_claim_plus
- Ready for gym use: partial
- Confidence: medium
- Key limitation: corrected MASH ray filtering is pending a fresh reproduction
  run on the deterministic procedural benchmarks.
