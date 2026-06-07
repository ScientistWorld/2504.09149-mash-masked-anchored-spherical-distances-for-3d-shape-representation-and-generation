# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-07 12:18] - none
- Read the MASH paper and identified the core reproducible claim as surface reconstruction from unoriented point clouds using masked anchored spherical harmonic patches.
- Implemented the paper's differentiable MASH optimization at reduced scale and wired a procedural reconstruction benchmark, baseline, evaluator, and job script.
- Submitted status remains `none` until the first compute job confirms the method runs end-to-end.

### [2026-06-07 12:31] - none
- Audited the workspace as a continuation agent. The method code implements the paper's MASH-style anchored masked spherical harmonic optimization rather than a surrogate model, and evaluation remains independent of `method/`.
- Found no completed job outputs or scores. Reduced the default submitted run to a compact CPU smoke benchmark so the first job can validate the full pipeline within the test-node limit.
- Kept milestone at `none` pending real execution results.

### [2026-06-07 12:44] - method_runs
- CPU smoke job `052a81b3-b44` completed successfully and produced baseline, MASH outputs, and `scoring/scores.json`.
- The run confirms the paper's MASH-style algorithm executes end-to-end, but it does not yet support `core_claim`: the compact setting improves `chamfer_l2` and Hausdorff slightly while underperforming the sparse input baseline on `chamfer_l1` and F-score.
- Updated the method export to sample denser learned MASH surfaces and prepared a stronger GPU run over all three procedural reconstruction cases.

## Stop Justification
