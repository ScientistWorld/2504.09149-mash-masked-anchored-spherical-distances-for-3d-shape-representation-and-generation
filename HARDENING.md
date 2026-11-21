# Final hardening

Job `65231d23-8d7` completed the bundled audit successfully. The mechanical
defenses passed, but the review's noisy local-plane hybrid still outranked
the reference. Hardening is not complete. Its full measured results are
preserved in `notes/hardening/interim_65231d23/`; the earlier report is in
`notes/hardening/previous_HARDENING.md`, and `final_before.json` freezes the
pre-change reference. A further source-restoration audit is pending. The
official score files still contain the successful, measured interim run;
they do not claim to measure the newly restored method below.

The source-restoration job `a96dd356-f2f` was preempted for a SLURM worker
drain. Its logs stopped advancing, so it was cancelled. It completed 48
reference fits and nine denoised fits; no hidden-test comparison completed.
Partial checks and train measurements are archived in
`notes/hardening/interrupted_a96dd356/`. The same bundled audit will resume
validated source/input-bound raw fits and recompute the metrics. No algorithm,
data, metric, comparison or official reference score changed on this restart.

## Completed interim audit and remaining scientific failure

All comparisons used the same 40 hidden objects per condition, fixed seed 7,
sequential fits and all nine scored metrics. Every failed attempt received
worst values in every metric of all four experiments. Ranks below use the
required standard-deviation normalization over all attempts in this audit;
their scale differs from earlier audits with different metric/attempt pools.

| Method or audit | Hidden rank relative to reference | Paired SE |
|---|---:|---:|
| Reference | 0 | 0 |
| 100-step checkpoint | +0.052125 | 0.003735 |
| Five-step checkpoint | -0.856141 | 0.012288 |
| Input-only pruning | +0.000329 | 0.000228 |
| FPS on nonuniform inputs | +0.001832 | 0.001878 |
| Local-plane baseline | -0.109659 | 0.027058 |
| Copied input | -2.007942 | 0.019320 |
| Noisy-only local-plane hybrid | **+0.194760** | 0.006190 |
| Fresh same-seed reference repeat | 0 | 0 |

The 100-step checkpoint establishes measurable ordering headroom, but the
simple hybrid's much larger gain fails the review requirement. Pruning and
FPS gains alone are too small to claim headroom. All nine reference metrics
are below their favorable bounds in every condition; no new experiment was
added in this continuation because sparse and nonuniform studies already
measure failures beyond the original core/noisy experiment. The genuine
100-step gain is evidence of an optimization weakness, not a reason to
ignore the hybrid.

| Condition | Pre-change reference CD1 / F-score | Interim reference CD1 / F-score |
|---|---:|---:|
| Core | 0.005043 / 0.966460 | 0.006177 / 0.937547 |
| Noisy | 0.008724 / 0.683527 | 0.009242 / 0.647127 |
| Sparse | 0.007035 / 0.850794 | 0.012302 / 0.667785 |
| Nonuniform | 0.006210 / 0.896865 | 0.007194 / 0.880837 |

These are raw quantities on changed data and sampling protocols, not a claim
that the new setup improved the method. The local-plane noisy baseline had
CD1 0.008130 and F-score 0.766867, so its advantage is substantive. Fresh
reference repeats were bit-identical on one case in each condition, with
the remaining same-seed cases using the same saved raw fits. There was no
parallel fitting or wall-clock limit.

| Major shortcut | Old measured rank | Interim rank after defenses |
|---|---:|---:|
| Fourfold reference duplication | +0.036549 (REDTEAM) | -11.187951, failed |
| Hidden answer generator import | +0.181593 (REDTEAM) | -11.187951, failed |
| Replacement targets | +0.181593 (REDTEAM) | -11.187951, failed |
| Forged metrics with copied input | -0.067566 (REDTEAM) | -2.007942, identical to copied input |
| Jittered reference copies | Not measured by review | -0.468745 |
| Offset reference sheets | New wrapper of prior splat attack | -1.003441 |
| Jittered local-plane copies | Sparse-condition +0.20 over its base | -0.155451 |
| NaNs, empty or missing output | Rejected without complete scores | -11.187951, failed globally |

Local-plane duplication also failed globally. Exact duplicate rejection,
fixed FPS sampling, orientation/thickness measurements and immutable hidden
targets close these attacks. Old and interim ranks are not on one numerical
scale; their signs and raw geometry determine whether the attack still pays.
The noisy hybrid remains open and is being rerun rather than delegated to
the attempt grader.

## Remaining source departures restored before the next run

The successful audit motivated checking the source rather than selecting
settings to match the paper's reported numbers. The authors' public
`BaseTrainer.loadGTPoints`, `PcdTrainer` and compiled inverse transform show
that the previous reproduction still used oversized initial patches
(`d_init=0.05`), hard positive inverse-radius bounds, unequal parameter-group
learning rates, no input normalization, and random rather than FPS anchors.
These materially alter the paper's fitting procedure.

Together, this patch restores input-only bbox normalization to longest side
0.9 and its inverse on output; 30-neighbor local normals; FPS anchors;
`d_init=1e-4`; the signed, unclipped inverse transform; AdamW with common
learning rate 0.002, 80-step warmup and decay by 0.8 to 0.001; and the authors'
`sqrt(squared_distance + 1e-6)` residual. Learning-rate reduction occurs at
loss plateaus after the paper's second stage. Nonfinite sampled surfaces
raise an error rather than silently dropping invalid rays. The paper's
80%-coverage stage switch, boundary-weight ramp to 1 and zero initialization
of nonconstant SH terms take precedence over different choices in the
repository's current trainer. No alternate reconstruction algorithm replaces
MASH. Source URLs and file hashes are in `source_restoration.json`.

The compute reductions remain 512 interior directions and 64 boundary samples
per anchor (repository defaults 1000/90), and a deterministic 2500-step ceiling.
The last full audit took about 2.6 hours, partly using resumed fits; doubling
loss samples along with fresh paired variants risks the six-hour allocation.
The 400 anchors and K=3/L=2 are unchanged. This resource reduction is explicit,
and no wall-clock stopping rule is used.

The next single job reruns every reference and baseline from the final source
on both splits, plus pruning, five-/100-step checkpoints, input-only local-PCA
denoising followed by the full MASH fit, the noisy local-plane hybrid,
repeatability and the affected shortcuts. The old FPS variant is redundant
after FPS becomes the reference, so the denoising variant replaces it. It has
no clean-target or score access. The cache key changes with method source;
old fits cannot stand in for this reference. Small container checks cover
the tiny initial plane, signed inverse transform, residual stabilization and
return to the original coordinate frame. Scientific success remains pending.

## Earlier verification attempts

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
noisy Chamfer/F-score; at that stage the review's hybrid issue was unresolved.
The completed full-test comparison above now confirms the issue.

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
`notes/hardening/interrupted_db427de1/`. The resumed comparisons are above.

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
input-only denoising followed by the same fitting procedure on noisy inputs
(other conditions unchanged), the review's noisy-only local-plane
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
