# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-07 12:37] - method_runs
- Continuation audit reset the active milestone to `method_runs` pending rerun after implementation fixes.
- Audited `method/`, `eval/`, scripts, and scoring; the method is recognizably MASH rather than a surrogate, and evaluation is artifact-based and separated from method code.
- Fixed the boundary-continuity loss to measure anchor boundary points against samples from other anchors only, matching the paper's `j != i` definition.
- Submitted a fresh GPU rerun to determine whether the corrected method restores `core_claim`.

### [2026-06-07 12:42] - core_claim
- Corrected-boundary GPU rerun `4261ed6c-345` completed successfully.
- MASH improved over the sparse input baseline on `chamfer_l1` (0.054466 vs 0.085420), `chamfer_l2` (0.002521 vs 0.006388), and `fscore` (0.704504 vs 0.314259) across all three packaged procedural cases.
- The corrected method also improved over the previous MASH run on average Chamfer, F-score, precision, recall, and Hausdorff metrics.
- `python validate.py --compare` passes after the rerun.

### [2026-06-07 12:37] - core_claim
- Implemented the paper's core MASH optimization at reduced scale: masked spherical-harmonic distance patches, free-form view masks, Fibonacci ray sampling, anchored inverse transformation, Chamfer fitting/coverage losses, and boundary-continuity regularization.
- Ran GPU jobs on three deterministic procedural reconstruction cases: sphere, torus, and disconnected double sphere.
- MASH improved over the sparse input baseline on `chamfer_l1` (0.057638 vs 0.085420), `chamfer_l2` (0.002877 vs 0.006388), and `fscore` (0.675996 vs 0.314259), supporting the central reconstruction claim on the packaged benchmark.
- Workspace validation passes with evaluation separated from method code.

## Stop Justification
- Completed at milestone `core_claim`. Higher milestones would require packaging a real ShapeNet-V2 subset or implementing the paper's secondary generation pipeline.
