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

### [2026-11-10] - core_claim_plus (final hardening)
- Paper-scale MASH (M=400, K=3, L=2, coverage-triggered stages, run to convergence) at the paper's 8,192-point input density, reproduced end to end on train + hidden test (job a627df35-a50); a second process reproduced it bit-identically.
- MASH far exceeds copied input in all four conditions (core F 0.966 vs 0.389; noisy 0.684 vs 0.212; sparse 0.851 vs 0.143; non-uniform 0.897 vs 0.392). A pruning variant ranks higher (+0.162, 8 paired SE), early stopping lower (-3.2, 47 SE).
- Evaluators now pre-fill failures and write incrementally, so killing or outlasting the evaluator scores as failed instead of leaving empty entries. All REDTEAM shortcuts fail or rank far below.
- Open: the local-plane baseline disk_splat beats MASH on the high-noise condition (and on Hausdorff); it ranks below overall except when the copied-input baseline sets the metric spreads. See HARDENING.md.

## Stop Justification
- Verification continues at `core_claim_plus`; final hardening is not complete.

### [2026-11-20] - core_claim_plus
- Final hardening verification remains pending. Job a4661016-865 failed before
  fitting because the new filesystem boundary prevented namespace discovery.
- Repaired directory-listing permission and verified namespace discovery plus
  hidden-file denial with stdlib-only probes. Preserved previous measurements;
  the same bundled scientific audit is being resubmitted.

### [2026-11-20] - core_claim_plus
- Job a3eeec6e-b77 failed the sparse output constraint after fitting, because
  distinct rays collapsed to repeated coordinates. No new reference published.
- Restored the authors' ReLU SH nonnegativity and set-valued sample export;
  prepared algebra checks and a five-step paired weak variant. The full audit,
  including the review's local-plane hybrid issue, is still pending.

### [2026-11-21] - core_claim_plus
- Job db427de1-1dd passed correctness checks, completed core training evaluation,
  and saved 27 final reference fits before external worker loss (exit -1).
- Added atomic, source/input-bound fit-cache resume and partial-file rejection.
  No new scientific milestone; paired hidden-test verification is pending.

### [2026-11-21] - core_claim_plus
- Job `65231d23-8d7` completed all four conditions on both splits and passed
  correctness, failure-fill, hidden-read and bit-identical repeatability checks.
- The 100-step fit improves hidden rank by +0.052125 (paired SE 0.003735),
  and five steps loses -0.856141 (0.012288). Major executed attacks fail or
  lose, but the noisy-only local-plane hybrid wins +0.194760 (0.006190).
- Restored remaining source settings (normalization, tiny-plane initialization,
  signed inverse radius, FPS anchors and author optimizer/residual settings).
  Preserved interim evidence; a fresh bundled source-restoration audit is
  pending. No higher milestone or completed-hardening claim.

### [2026-11-21] - core_claim_plus
- Source-restoration job `a96dd356-f2f` passed correctness checks and saved
  48 complete reference fits and nine denoised fits before SLURM worker drain.
- Cancelled after progress stopped; resume the same audit with validated
  source/input-bound arrays and recompute all metrics. No scientific settings,
  official reference scores or milestone changed; hidden verification remains
  pending.
