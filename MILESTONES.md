# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-07 00:00] - method_runs
- Implemented and ran the paper's actual MASH optimization end-to-end on procedural point-cloud reconstruction data.
- Verified that `method/mash.py` contains the MASH-specific masked spherical harmonic patches, view masks, inverse transform, Chamfer fitting/coverage losses, and boundary continuity loss.

### [2026-06-07 00:00] - core_claim
- Corrected-boundary GPU run completed successfully on three procedural reconstruction cases.
- MASH beat the sparse-input baseline on average `chamfer_l1`, `chamfer_l2`, and `fscore`, supporting the core representation/reconstruction claim at reduced scale.

## Stop Justification
- Not stopped. Continuing with an additional sparse/noisy setting before considering `core_claim_plus`.
