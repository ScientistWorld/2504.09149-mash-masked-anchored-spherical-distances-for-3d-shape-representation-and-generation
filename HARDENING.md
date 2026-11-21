# Final hardening

Verification is pending the single bundled job. The previous report and its
measured scores are preserved in `notes/hardening/previous_HARDENING.md`;
`notes/hardening/final_before.json` freezes the pre-change reference and train
and test measurements. No new result is claimed before that job completes.

The first verification job `a4661016-865` failed before any method ran: the
filesystem boundary denied directory listing at the workspace root, which
Python needs to discover namespace packages. Its FPS, invalid-output, metric
parity and hidden-file denial probes passed, but package discovery was missing
from the probe. Both split boundaries now grant directory names without file
contents, and the probe verifies namespace discovery as well as denied reads.
A lightweight subprocess check passed for both boundaries. Failed-job audit
outputs are archived in `notes/hardening/failed_a4661016/`; those zeros are
not scientific measurements. Publication now requires successful reference and
baseline runs on both splits, so an infrastructure failure cannot replace the
stored reference. The same bundled audit is being resubmitted without any
experimental adjustment.

The second verification job `a3eeec6e-b77` fitted the reference successfully
on the first three visible conditions, but the sparse output contained more
than 1% repeated coordinates and failed the new output constraint. Global
failure handling correctly assigned worst values to every experiment and
prevented publication. This was natural patch-ray collapse, not a duplication
attack. Reference serialization now exports each distinct sampled coordinate
once, including at audit checkpoints; it does not remove any distinct surface
point or change the losses. The authors' compiled `toSHValues` also revealed
an earlier approximation: it uses ReLU rather than this reproduction's
softplus. The implementation now restores ReLU. All reference fits and
baselines will therefore be rerun from the final code, not reused. Small
container checks cover the initial inverse plane, mask derivative, and exact
set preservation when rays collapse. The failed train audit and logs are
archived in `notes/hardening/failed_a3eeec6e/`.

That job's incomplete visible comparisons showed the 100-step checkpoint is
not reliably weaker under the revised setup (noisy Chamfer-L1 0.00935 versus
0.00947 at convergence). It remains a diagnostic rather than being labeled
weak. A five-step checkpoint from the same trajectory supplies the weaker
comparison. The local-plane baseline still beat the incomplete reference in
noisy Chamfer/F-score; the review's hybrid issue is unresolved until the
paired full-metric test completes. No successful full-test comparison exists
yet for this final setup.

Job `db427de1-1dd` passed all correctness checks and the core visible
condition, then lost its worker during the noisy reference fits (scheduler
exit -1, "Worker node ... died"). There was no fitting exception or reported
divergence. It saved 27 complete reference fits from the final method source:
all 24 core cases and three noisy cases. Their raw arrays will be rescored.
Audit reference/FPS caches now resume only complete finite arrays matching
both the method-source hash and input bytes; missing or truncated files cause
a full refit of that case. New cache writes are atomic, and the container
check exercises rejection of an interrupted file. No optimizer state is
resumed, and no per-case time limit is introduced. Method, data and scoring
are unchanged from that run. The logs and successful checks are archived in
`notes/hardening/interrupted_db427de1/`. Full comparisons remain pending.

## Changes decided from REDTEAM.md and REVIEW.md

- Restored fitting of both mask-boundary and interior samples, as in the
  authors' `base_trainer.trainStep`; previously only interior samples were
  fitted while boundary continuity could move unrestrained rims. Loss sampling
  increased from 256/32 interior directions/boundary points to 512/64, retaining
  the paper's 400 anchors, K=3, L=2 and two-stage losses. No alternate algorithm
  replaces MASH. The stage transition now uses the paper's 80% coverage rule
  without the earlier forced 50/800-step bounds; the total step cap remains a
  compute limit. Failed optimization no longer silently returns copied input.
- Restored the supplement's bbox-relative Gaussian noise (0.002/0.005 times
  diagonal) and 1024-point sparse setting. Strong nonuniform sampling remains
  an explicitly harder condition. No published number was used to tune these.
- Replaced count-dependent evaluation sampling with the supplement's 50000
  FPS budget on both surfaces, deterministic starting point and fine 0.0025
  voxel de-duplication. The local-plane baseline emits 60 instead of 24 samples
  per input point so its sparse output also exceeds the evaluation budget.
- Added raw-output normal consistency and normal-angle measurements, quantities
  the paper reports but the earlier gym omitted. Normals are estimated by the
  evaluator, never trusted from methods. Added RMS normal surface displacement
  to penalize the thickening found by REVIEW.md. Normal residuals cap at
  0.02 (twice the F-score tolerance), so this fidelity scale remains relevant
  when complete failures set the normalization spread. Coefficients are 0.5, 0.25,
  and 1 respectively. The four experiment weights and existing coefficients
  are unchanged; fidelity must count alongside coverage.
- More than 1% exact duplicate rows fails a run. Fine voxel normalization also
  makes small harmless repetition/permutation score identically. Random jitter
  is assessed at fixed sample count with orientation/thickness penalties.
- A failed constraint now fills worst values for every metric in every
  experiment. Scores are prefilled and saved incrementally; missing metrics
  cannot escape the rank. No method wall-clock cutoff remains.
- Ranking now normalizes over all ranked attempts, including copied input,
  failures and shortcuts. Coefficients use magnitude and better direction.
  The old selective normalization pool has been removed from the audit code.
- Linux Landlock denies method subprocesses reads of evaluator code, hidden
  generator seeds, scoring files, audit notes and Git history. Arbitrary
  reconstruction code remains expressible. Failure to enforce the boundary
  fails closed. Clean hidden targets exist only in evaluator memory; optional
  parent-side raw prediction captures stay inside `eval/test/artifacts`.

## Verification plan and pre-change numbers

The one sequential job reruns reference and baselines end to end from final
code on both splits. It scores input-only pruning (previous normalized rank
+0.162, paired SE 0.020), five-step and 100-step fits (the latter previously
-3.212, SE 0.069),
farthest-point anchor initialization on the nonuniform condition (same fitting
procedure, other conditions unchanged), the review's noisy-only local-plane
hybrid (previous +0.08), repeatability,
reference and baseline duplication/jitter, offset sheets, answer-source reads,
replacement targets, forged metrics, NaNs, empty and missing outputs. Fixed
seeds and identical inputs support paired comparisons. No reference fitting
runs alongside another fit, and no elapsed-time limit affects its outputs.

REDTEAM's original baseline was stale: rerunning it ranked -0.084752; more
training -0.037325 despite better geometry; five steps -0.241984. Fourfold
copies scored +0.036549; copied/regenerated repeated targets and replacement
targets scored +0.181593. Those numbers refer to the old two-condition gym,
not the current scale. The pre-change four-condition reference had test
F-scores 0.966460 / 0.683527 / 0.850794 / 0.896865 and Chamfer-L1
0.005043 / 0.008724 / 0.007035 / 0.006210. Its own improvement is always zero;
raw before/after metrics will be reported without comparing incompatible ranks.

## Remaining limitations to reassess after verification

This packages MASH point-patch fitting on composite procedural solids, not
ShapeNet/Objaverse mesh extraction or generation. FPS and normal estimates
operate on point clouds. No parameter-count or wall-clock claim is scored.
Generic reconstruction is allowed, but generator-specific parameter fitting,
external retrieval and adversarial process-level attacks are left to the
separate attempt grader. The visible generator's independent candidate-bank
retrieval was already far below reference and is not replayed. No defenses
against leftover processes or Python package modification are added.

The reference was below the favorable bound on all six old metrics; the
sparse/nonuniform conditions already exposed headroom. The job must establish
that an honest improved variant still wins beyond paired noise, that no simple
baseline/hybrid wins, and that the newly scored fidelity quantities vary and
remain below their favorable bounds. If those checks fail, this report must
say so explicitly instead of claiming complete hardening.

Sources: paper Sec. 3 and Table 1; [supplement](https://565353780.github.io/MASH/paper/2025_SIG_MASH_Suppl.pdf);
[authors' implementation](https://github.com/565353780/ma-sh).
