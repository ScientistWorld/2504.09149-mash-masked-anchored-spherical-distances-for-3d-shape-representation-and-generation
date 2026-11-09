# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-07 00:00] - method_runs
- Implemented and ran the paper's actual MASH optimization end-to-end on procedural point-cloud reconstruction data.
- Verified that `method/mash.py` contains the MASH-specific masked spherical harmonic patches, view masks, inverse transform, Chamfer fitting/coverage losses, and boundary continuity loss.

### [2026-06-07 00:00] - core_claim
- Corrected-boundary GPU run completed successfully on three procedural reconstruction cases.
- MASH beat the sparse-input baseline on average `chamfer_l1`, `chamfer_l2`, and `fscore`, supporting the core representation/reconstruction claim at reduced scale.

### [2026-06-07 12:51] - core_claim
- Continuation audit restored `core_claim` after the reset to `method_runs`.
- Verified that the method code implements identifiable MASH steps, evaluation remains method-agnostic and artifact-based, and `python validate.py --compare` passes against the saved core scores.

### [2026-06-07 12:57] - core_claim_plus
- GPU job `cf488297-de8` completed the additional sparse/noisy procedural reconstruction setting.
- MASH improved over the sparse-input baseline on `chamfer_l1` (`0.084731` vs `0.123179`), `chamfer_l2` (`0.006077` vs `0.011922`), `fscore` (`0.450821` vs `0.108612`), and `hausdorff_max` (`0.246912` vs `0.295151`).

### [2026-06-07 13:29] - core_claim_plus
- Final verification found and fixed a method-semantics issue in MASH ray sampling: outside-cone Fibonacci rays are now filtered out instead of clamped to the mask boundary.
- Submitted a fresh reproduction job to refresh `scoring/scores.json` under the corrected sampler before final sign-off.

### [2026-06-07 13:36] - core_claim_plus
- Verification rerun job `8a2532a7-91a` completed successfully with the corrected ray sampler.
- Corrected MASH still beats the sparse-input baseline on both packaged experiments: core `chamfer_l1=0.057206` vs `0.085420`, `fscore=0.653011` vs `0.314259`; sparse/noisy `chamfer_l1=0.083384` vs `0.123179`, `fscore=0.438019` vs `0.108612`.

### [2026-11-09] - core_claim_plus (hardening)
- Rebuilt the benchmark: random composite procedural solids; held-out cases generated inside eval/test at test time; methods run on hidden inputs via outputs/<run>/method.json; density-invariant metrics with a failure gate; added a non-uniform-density experiment.
- Reference MASH reproduced bit-identically in two jobs; it beats copied input by +0.59 rank (35 seed-SDs) on all three settings. Better MASH variants rank higher (+0.048, +0.073; 3-5 paired SE), weaker ones lower.
- A simple disk-splatting baseline outranks the reduced-scale MASH under noise and non-uniform sampling (ties on core). See HARDENING.md.

## Stop Justification
- Completed at milestone `core_claim_plus`.
