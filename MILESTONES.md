# Reproduction Milestones

**Current: core_claim**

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

### [2026-06-07 12:55] - core_claim
- GPU test job `42b56523-8f3` completed successfully on sphere, torus, and double-sphere procedural reconstruction cases.
- MASH improved over the sparse-input baseline on the primary reconstruction metrics: `chamfer_l1` dropped from `0.085420` to `0.057638`, `chamfer_l2` dropped from `0.006388` to `0.002877`, and F-score increased from `0.314259` to `0.675996`.
- Hausdorff remained worse (`0.252437` versus `0.203513`), so a follow-up run will test stricter final sample filtering to reduce low-confidence patch outliers.

### [2026-06-07 13:02] - core_claim
- Follow-up GPU test job `fa2b3cc4-6e6` completed successfully with stricter final sample filtering.
- The final sample counts and metrics were unchanged, indicating the retained MASH samples already exceeded the stricter gate.
- Kept the milestone at `core_claim`: the core reconstruction claim is reproduced on the scaled procedural benchmark, while Hausdorff remains a documented limitation rather than a solved secondary constraint.

## Stop Justification
- Stopped at `core_claim` after validating the method on three procedural reconstruction cases. Further progress would require implementing substantially more of the paper's ShapeNet/Objaverse generation evaluation or a deeper method change to address Hausdorff outliers; the reusable environment, scoring, scripts, and documentation are in place for follow-up agents.
