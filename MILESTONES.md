# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-07 12:37] - core_claim
- Implemented the paper's core MASH optimization at reduced scale: masked spherical-harmonic distance patches, free-form view masks, Fibonacci ray sampling, anchored inverse transformation, Chamfer fitting/coverage losses, and boundary-continuity regularization.
- Ran GPU jobs on three deterministic procedural reconstruction cases: sphere, torus, and disconnected double sphere.
- MASH improved over the sparse input baseline on `chamfer_l1` (0.057638 vs 0.085420), `chamfer_l2` (0.002877 vs 0.006388), and `fscore` (0.675996 vs 0.314259), supporting the central reconstruction claim on the packaged benchmark.
- Workspace validation passes with evaluation separated from method code.

## Stop Justification
- Completed at milestone `core_claim`. Higher milestones would require packaging a real ShapeNet-V2 subset or implementing the paper's secondary generation pipeline.
