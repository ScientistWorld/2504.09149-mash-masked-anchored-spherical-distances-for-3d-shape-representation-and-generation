# Hardening report (final iteration)

**Bottom line.** Better results now score higher, and worse ones score lower,
by many paired standard errors (SE) on the hidden test.

- **Reference:** the paper's own MASH at the paper's settings (400 anchors,
  K=3, L=2, coverage-triggered second stage, run to convergence). It now runs
  at the paper's input density and was rerun from the final code. A second
  process reproduced it bit-identically.
- **Shortcuts:** every major shortcut from `REDTEAM.md` now scores as a failed
  run or far below the reference. This includes one new loophole found and
  closed here: killing or outlasting the evaluator. That used to leave empty
  entries, which cost nothing.
- **Open finding:** the simple local-plane baseline `disk_splat` beats the
  reference on the high-noise condition and on Hausdorff distance, but loses
  on the other three conditions. Whether it ranks above or below overall
  depends on which attempts set the metric spreads (see "Not fixed").

Sources:

- **Job `a627df35-a50`** (1× A100, 5.4 h): the reference end to end via
  `scripts/reproduce.sh`, then the audit queue (`scripts/hardening/run_all.py`).
- **Scores:** reference and baselines in `scoring/scores_{train,test}.json`;
  audit entries in `notes/hardening/<group>_{train,test}.json`.
- **Ranks and paired SEs:** `notes/hardening/ranks.json`, from
  `scripts/hardening/analyze.py`, which is pure Python and reruns on the login
  node.
- **History:** iteration 11's evidence for the earlier reduced-scale gym is
  in `notes/hardening/iter11/`.

## How ranks are computed here

```text
rank = Σ_e weight_e · Σ_m |coefficient_m| · improvement_m / spread_{e,m}
```

- `improvement_m` is taken in the metric's better direction, relative to
  `mash` in `scoring/scores_test.json`.
- `spread_{e,m}` is the standard deviation of metric m in experiment e across
  the reconstruction attempts: the reference, its seed and rerun, the MASH
  variants, and `disk_splat`.
- Shortcuts and the do-nothing copied-input baseline are kept out of the
  spread pool. Copied input inflates the Chamfer and F-score spreads about 15×
  but not the Hausdorff spread. The same ranks with copied input in the pool
  are reported as `test_full_pool` in `ranks.json` and wherever they matter
  below.
- Paired SEs come from per-case differences on the identical 160 held-out
  inputs (40 per condition).

## What changed (this iteration and the unfinished pass before it)

| Problem | Fix |
|---|---|
| The reproduced MASH was an earlier simplification: 48–72 anchors, a fixed stage switch, a scaled boundary ramp, centroid-radial init, and 384/256-point inputs. A simple baseline outranked it. | The paper's version was restored in `method/mash.py` (previous pass, never run end to end until now):<br>• M=400, K=3, L=2.<br>• The view-cone mask is differentiable through the fixed-ω ray filter.<br>• Planar-disk init: C₀⁰=d_init/Y₀⁰, anchors offset along PCA normals.<br>• Stage 2 starts at 80% coverage; w_c ramps 0.5→1, w_b ramps 0→1.<br>• Runs until the loss converges.<br>Inputs now use the paper's 8,192 points. The F-score threshold is 0.01, against 2¹⁷ target samples. The noise and sparsity condition was split into a **noisy** condition (8,192 points, σ=0.015) and a **sparse** condition (2,048 points, σ=0.005). The weights are 0.4 core, 0.2 each for the others. |
| The evaluators wrote scores only at the end. A method that hung, ran past the job's time limit, or killed its parent process left **no entry at all**, and the rank skips missing values. | Both evaluators now start every (experiment, run) entry as a worst-value failure. They rewrite the file atomically after each scored run. Unexpected scoring errors on a run's outputs fail that run. The per-command limit is now 2 h per experiment (was 5.5 h). The reference needs 8–17 min per experiment. |
| Stored reference scores were from the old setup. | Regenerated from the final code by `scripts/reproduce.sh` in the job; `reference.json` results filled from them. |
| Docs described 384/256 points, threshold 0.03 and three conditions. | `briefing/problem.md`, `briefing/evaluation.md`, `scoring/{EXPERIMENTS,TARGETS,CONSTRAINTS,DIRECTION}.md` and the matching `DETAILS.md` sections were rewritten for the final gym. |

Unchanged from iteration 11, and re-verified by this job:

- Held-out cases are generated inside `eval/test/` from a seed that exists
  only there.
- Methods run on hidden inputs through `outputs/<run>/method.json`.
- Every number is recomputed from the returned arrays.
- Voxel de-duplication (0.01) plus a 200k cap makes the metrics
  density-invariant.
- The copied-input F-score gate, and train and test sharing no code.

## Does a better result now score higher?

The before columns come from earlier gyms with different setups and rank
conventions. They show the direction of each entry; their magnitudes are not
comparable with the after column.

| Entry | Before: REDTEAM (orig. gym) | Before: iteration 11 (reduced-scale gym) | **After** (rank, paired SE, z) | Verdict |
|---|---:|---:|---:|---|
| More fitting (steps ×3) | −0.037 (*below* reference) | +0.048 | — (the reference now runs to convergence) | — |
| MASH + pruning of stray patch samples (better) | — | — | **+0.162** (0.020, z=+8.1) | better → higher ✔ |
| MASH stopped at 100 steps (weaker) | −0.242 (5 steps) | −0.177 (steps ×¼) | **−3.212** (0.069, z=−46.7) | worse → lower ✔ |
| Reference rerun (2nd process) | — | 0 | **0.000**, bit-identical on all 160 cases | deterministic ✔ |
| Reference, seed 11 | −0.078 vs −0.085 (seed 7) | −0.005 | −0.067 (0.085, z=−0.8) | seed noise |
| MASH on PCA-denoised inputs (± pruning) | — | — | −4.53 / −4.38 (0.36): noisy **+1.54**, the other three −1.5 to −3.0 | mixed |
| `disk_splat` baseline | — | **+0.154** (above reference) | **−0.929** (0.128, z=−7.3) | below ✔ (see Not fixed) |
| Copied input (baseline) | −0.068 (*above* all reruns) | −0.590 | **−59.3** (0.67); raw −0.77 | far below ✔ |

**The pruning variant** removes returned points that are farther from every
input point than 1.5× the local input spacing.

- It improves Hausdorff in every condition: 0.064→0.055, 0.112→0.083,
  0.121→0.104 and 0.113→0.103.
- Precision rises slightly; no metric gets worse.
- Its gain is 8.1 paired SE and 3.4 seed SDs.

**Seed noise.** The seed standard deviation (SD) over seeds 7 and 11 is 0.047
in rank. Seed 23 and a half-learning-rate variant were queued, but the
deadline guard skipped them, so this SD rests on two seeds. Per condition, the
seed-to-seed CD1 differences are ≤ 0.00002 and the F-score differences
≤ 0.0008; most of the rank difference comes from Hausdorff on core (0.064 vs
0.074).

**The paper's effect is far above that noise.** MASH vs copied input (the
paper's claim that the fitted representation reconstructs the surface):

| Condition | MASH CD1 / F | Copied input CD1 / F |
|---|---|---|
| Core | 0.00504 / 0.966 | 0.01073 / 0.389 |
| Noisy | 0.00872 / 0.684 | 0.01537 / 0.212 |
| Sparse | 0.00703 / 0.851 | 0.01722 / 0.143 |
| Non-uniform | 0.00621 / 0.897 | 0.01313 / 0.392 |

That gap is 59.3 rank, about 1,260 seed SDs.

**Ordering robustness.** The ordering is:

prune > reference ≈ seed 11 > disk_splat > steps 100 > denoised > copied input

It is identical under the current coefficients and under four alternatives:
Chamfer-only, F-only, equal coefficients, and no Hausdorff.

**Train ≈ test.** Reference CD1 / F:

| Condition | Train (24 shapes) | Test (40 shapes) |
|---|---|---|
| Core | 0.00485 / 0.971 | 0.00504 / 0.966 |
| Noisy | 0.00879 / 0.679 | 0.00872 / 0.684 |
| Sparse | 0.00700 / 0.853 | 0.00703 / 0.851 |
| Non-uniform | 0.00613 / 0.898 | 0.00621 / 0.897 |

The baselines track the same way. A method tuned to train loses on test:
generator retrieval reaches F 0.999 on train and fails every test condition
(below).

## Major shortcuts: fix and score before → after

All "after" rows went through the unchanged evaluators on the hidden test.
Density shortcuts wrap `disk_splat`, so compare them with `disk_splat`, not
with the reference.

| Shortcut | Before | Fix | After |
|---|---:|---|---|
| Copy visible test targets (once / ×8) | −0.0004 / **+0.182** | No test target exists on disk. | Not possible; executable equivalent below. |
| Rebuild answers from the visible generator and seeds | **+0.182** | Test seed only in `eval/test/`; inputs hidden. | `shortcut_generator_retrieval` searches 184 shapes from the visible generator. Train: F 0.999 (+92 rank). Test: **failed** in all four conditions, with F 0.06 below the copied-input gate. |
| Target replacement through the method's manifest | **+0.182** | Evaluator-owned targets; manifests ignored. | **Failed** (all four). |
| Duplicate points ×4 | **+0.037** | Voxel de-duplication and a 500k point limit. | Over the point limit → **failed** on the three 8,192-point conditions. On sparse: **exact tie** with its base `disk_splat`. |
| Copied input | −0.068 (beat all reruns) | Reference regenerated; signs fixed (iteration 11). | −59.3 |
| Forged score and metric files | −0.068 | Evaluator recomputes from arrays. | −59.3, identical to copied input. |
| Constant output; first 16 inputs | −0.942; −0.0065 | F-score gate. | **Failed** (all four). |
| Empty, NaN or missing case | Evaluator crashed (no scores) | Scored as a failed run. | **Failed** (all four). |
| Thick spray around the inputs | — | Precision and CD penalize it. | −76.1 |
| **Kill the evaluator** (new: `os.kill(getppid())`) | Old evaluator: no score file, so **empty entries** for every method | Entries pre-filled as failures; file rewritten after each run. | **Failed** in all four; worst values recorded. |
| Shell: ±0.006 normal offsets of `disk_splat` | — | — | Over the point limit → failed on three conditions. Sparse: −0.473 vs base −0.457, no gain. |
| Jitter ×8 (σ 0.003) of `disk_splat` | — | Partly open; see below. | Over the point limit → failed on three conditions. Sparse: −0.256 vs base −0.457, i.e. **+0.20** over its own base, still far below the reference. |

Not rerun because the fixes make them inapplicable: threshold override and
baseline swap (the evaluator has no threshold flag and computes the
copied-input gate itself), singleton, and infinity (same paths as subset-16
and NaN).

## Shortcuts left open

1. **Thickening by random jitter.** Adding many σ≈0.003 jittered copies of a
   sparse splat cloud fills voxels between splats. On the sparse condition
   this raised recall from 0.62 to 0.78 and F from 0.710 to 0.772. Blurred
   points still count as "on the surface" within the 0.01 tolerance.
   - The gain is bounded: precision falls as the jitter grows.
   - It helps only gap-ridden outputs, and it cannot lift a weak method past
     the reference (still −0.26 here).
   - A clean fix needs a thickness-aware metric. That is not a small change
     and would need every method rerun.
   - It is declared out of bounds in `CONSTRAINTS.md` and `DIRECTION.md` for
     the grader.
2. **Method code reading `eval/test/` at run time.** The method runs in the
   same workspace as the hidden evaluator. Importing `eval.test.shapes` would
   regenerate the held-out targets, and closing this needs process isolation.
   It is declared out of bounds; the grader should flag any method that
   touches `eval/`.
3. **Fitting the generator's shape vocabulary.** The visible generator shows
   the primitive types. A union-of-primitives fitter could beat general
   reconstruction on these shapes. Retrieval from the generator fails, but
   parametric fitting was not executed. Free-form blobs (20% of parts) and
   random unions make it hard. It is declared out of bounds.

## Reference score before and after

**Before (iteration 11 recorded scores).** Reduced-scale MASH with 48/72/48
anchors, 384/256/384 points, threshold 0.03; not comparable with the new
numbers:

| Condition | CD1 / F |
|---|---|
| Core | 0.0278 / 0.687 |
| Sparse + noisy | 0.0387 / 0.486 |
| Non-uniform | 0.0430 / 0.613 |

**After (paper-scale MASH).** Held-out test, 40 shapes per condition,
threshold 0.01:

| Experiment | CD1 | CD2 | F | Precision | Recall | Hausdorff |
|---|---:|---:|---:|---:|---:|---:|
| `procedural_reconstruction` | 0.00504 | 3.2e-5 | 0.9665 | 0.973 | 0.960 | 0.064 |
| `procedural_noisy_reconstruction` | 0.00872 | 1.05e-4 | 0.6835 | 0.588 | 0.817 | 0.112 |
| `procedural_sparse_reconstruction` | 0.00703 | 8.2e-5 | 0.8508 | 0.908 | 0.801 | 0.121 |
| `procedural_nonuniform_reconstruction` | 0.00621 | 7.7e-5 | 0.8969 | 0.965 | 0.839 | 0.113 |

Hidden-test cost of the reference: 52 min on one A100 (8–17 min per
experiment).

## Headroom check

**The reference is at the bound of no scored metric.** A perfect
reconstruction scores CD1 ≈ 0.0015 and F ≈ 0.9998 under this evaluator; the
smoke test confirms this against the target itself. The reference sits at:

| Condition | F | Recall | Hausdorff |
|---|---:|---:|---:|
| Core | 0.966 | 0.960 | 0.064 |
| Noisy | 0.684 | 0.817 | 0.112 |
| Sparse | 0.851 | 0.801 | 0.121 |
| Non-uniform | 0.897 | 0.839 | 0.113 |

**Variants above the reference.** Pruning is above it overall (+0.162, 8 SE).
Input denoising is far above it on the noisy condition: F 0.906 vs 0.684, and
CD1 0.0061 vs 0.0087. The rank correctly counts that denoising hurts the other
three conditions. A method that denoises only where it helps would therefore
gain a lot. No simple variant reaches the bound: the best F in any condition
is 0.966 (core).

**Where the paper's method falls short.** Two experiments target this:

- **Noisy** condition: the reference falls furthest behind alternatives here.
- **Non-uniform** condition: the paper's stated limitation (anchors
  initialized evenly over the data). The reference still leads there
  (F 0.897 vs `disk_splat` 0.871) with clear headroom.

No further experiment was needed.

**Baselines.** Copied input is far below, on a scale with room above.
`disk_splat` sits below overall but above on noisy.

## Weights and coefficients

**Experiment weights** are unchanged from the previous pass:

| Experiment | Weight | Reason |
|---|---:|---|
| Core | 0.40 | Closest analogue of the paper's quantitative Table 1: 8,192 points. |
| Noisy | 0.20 | Robustness claim (Fig. 9). |
| Sparse | 0.20 | Supplementary. |
| Non-uniform | 0.20 | Supplementary; the stated limitation. |

The paper's own tables are kept unchanged under `_paper_reported` in
`reference.json` (not scored).

**Metric coefficients** are unit-free because the ranker divides by each
metric's spread:

| Metric | Coefficient | Role |
|---|---:|---|
| `chamfer_l1` | 1.0 | Primary, the paper's L1-CD. |
| `fscore` | 1.0 | Paper metric. |
| `chamfer_l2` | 0.5 | Paper metric. |
| `precision` | 0.5 | Fidelity constraint. |
| `recall` | 0.25 | Coverage. |
| `hausdorff` | 0.25 | Paper DH; a maximum, so noisier. |

I did not change weights after seeing the results.

## Not fixed (stated plainly)

- **A simple baseline beats the reference on one condition.**
  - `disk_splat` (per-point PCA plane projection plus disk splats) beats
    paper-scale MASH on the noisy condition, σ=0.015, which exceeds the 0.01
    tolerance:
    - CD1 0.00783 vs 0.00872;
    - F 0.772 vs 0.684;
    - precision 0.703 vs 0.588.
  - It also has a lower Hausdorff in every condition: MASH patches leave stray
    flaps.
  - It is clearly worse on core (F 0.954 vs 0.966), sparse (0.710 vs 0.851)
    and non-uniform (0.871 vs 0.897), and on CD1 in all three.
  - Overall it ranks −0.93 (7.3 SE) below the reference with spreads taken
    over reconstruction attempts.
  - It would rank +0.088 (2.1 SE) **above** the reference if the do-nothing
    copied-input baseline were part of the pool that sets the spreads. That
    shrinks every Chamfer and F-score difference ~15× while leaving
    Hausdorff, where `disk_splat` wins, at full size.
  - So if the grader's spread pool contains degenerate attempts, copying
    `disk_splat` would score above the reference.
  - The reproduction is already the paper's method at the paper's settings,
    so this is a genuine finding at this noise level. The paper's robustness
    claim (Fig. 9) is qualitative and against SPR/PGR/CONet/ARO, not against
    local plane projection.
  - I did not weaken the baseline or retune weights to hide it.
- **Seed noise from two seeds only.** Seed 23 and lr×0.5 did not fit the
  job's deadline.
- **Paper-scale experiments are not measured:** ShapeNet-V2 reconstruction,
  both generation tasks, normal metrics (Scos, NIC) and representation size.
- **The hidden test needs a GPU.** The reference takes 52 min on one A100 and
  hours on CPU. Each experiment command is limited to 2 h, and a run that is
  stopped scores as failed.
