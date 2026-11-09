> **Superseded by HARDENING.md (iteration 11):** the evaluation described below (3 fixed shapes, point-count and precision-recall-gap metrics, artifact manifests) was replaced.

# Verification Report

## Initial Assessment

The workspace started this verification pass at `core_claim_plus`. The package
was substantially complete: briefing files existed, evaluation was
artifact-based and method-agnostic, train/test scoring artifacts were present,
and `python validate.py --compare` passed on the saved outputs. The saved scores
showed the reproduced method beating the sparse-input baseline on the two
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
- Submitted verification rerun job `8a2532a7-91a`; it completed with exit code
  0 and regenerated both packaged experiments with the corrected sampler.

## Final Judgment

The workspace is ready for gym use. The corrected rerun preserves
`core_claim_plus`: MASH improves over the sparse-input baseline on average
Chamfer distance and F-score in both the core procedural reconstruction setting
and the harder sparse/noisy setting. The evaluation remains reusable for
future methods because it reads saved reconstruction artifacts rather than
calling the paper's implementation.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: scaled procedural reconstruction benchmarks only; full
  ShapeNet/Objaverse and generation experiments are not reproduced.
