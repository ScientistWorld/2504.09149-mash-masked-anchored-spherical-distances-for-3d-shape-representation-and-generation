# Final hardening (last iteration)

**Bottom line.**

- **Better results score higher.** Two honest improvements of the reference
  rank above it by 2.8 and 3.5 paired standard errors. Two weaker versions of
  the same method rank far below it.
- **Every major shortcut now fails or ranks below the reference.** That
  includes both REVIEW items:
  - REVIEW item 1, the noisy-only `disk_splat` hybrid: +0.181 → −0.336
    (SE 0.026).
  - REVIEW item 2, jitter thickening: it now costs rank in every condition.
- **The baseline that beat the reference no longer does.** At the start of
  this pass `disk_splat` beat the reference in two conditions. Now the
  reference leads it in all four, and the best per-condition mix of the two is
  the reference itself.

**The fix is restoring the paper's own pipeline.** The reproduction now
returns the paper's reconstruction: MASH fitting (Sec. 3.2) followed by its M+M
surface extraction (Sec. 4.2). The supplement's tables report M+M as "Ours".
The previous reproduction returned raw patch samples.

**Other changes:**

- The procedural shapes are now free-form.
- Per-point distances are clipped at 0.2, so failure values no longer erase
  the paper's distance metrics from the rank.
- The high-noise hidden condition doubled to 80 cases, because that is where
  results vary most between runs.

All ranks follow the required rule: improvement in the better direction,
divided by the population SD over every attempt in the audit pool (including
the failed one), times |coefficient| and the experiment weight. They come from
`scripts/rank.py`. Final numbers are in `notes/hardening/final/`. The 40-case
intermediate audit is in `notes/hardening/final_noisy40/`. The previous pass is
in `notes/hardening/pass1_final/`, and its report is
`notes/hardening/pass1_HARDENING.md`. Ranks from different passes come from
different attempt pools and distance clips, so compare their signs and
orderings, not their exact sizes.

## What changed

1. **Reference restored to the paper's reconstruction (M+M).** After the
   unchanged MASH fit (M=400, K=3, L=2, coverage-triggered stages, run to loss
   convergence), the patches are turned into a surface:
   - per-patch normals;
   - one global orientation per patch;
   - Eq. 20 normal blending;
   - the Gauss-formula iso-surface (as in PGR's iso-surfacing), returned as its
     marching-cubes vertices.

   Departures, all recorded in `scoring/reference.json`:
   - the global orientation is solved on the patch graph and checked against
     the indicator's on-surface condition, instead of running PGR on a
     farthest-point subset;
   - a uniform 0.008 narrow-band grid instead of a depth-10 octree;
   - extraction settings chosen on the visible train split only
     (`notes/hardening/calib_mm*`);
   - unchanged from before: per-group Adam step sizes and 512/64 loss
     directions.

   This was REVIEW's first remedy: score the paper's own pipeline.
2. **Shape complexity (generator v6).** Every composite solid is bent by a
   smooth random diffeomorphic warp, with Lipschitz constant 0.6 on 12 sine
   terms.
   - Faces are free-form, as on real objects, not exact planes, cylinders or
     spheres.
   - Writing down the generating process by hand is impractical.
   - Noise model (0.2% / 0.5% of the bbox diagonal) and point density (8,192
     points) already follow the paper's supplement.
3. **Distance clip 0.2, so the paper's distance metrics count in the rank.**
   - **The flaw:** a failed run used to receive chamfer 2.0, squared chamfer
     4.0 and Hausdorff 2.0. Any failed attempt in the ranking pool therefore set
     those metrics' spreads. In the previous audit, the noisy-condition spread
     was 0.97 for chamfer and 0.94 for Hausdorff, against a reference-vs-splat
     difference of 0.001. The paper's primary metric (L1-CD) and DH had
     effectively zero weight.
   - **The fix:** per-point distances are clipped at 0.2, twenty F-score
     tolerances (`eval/{train,test}/metrics.py`, `scripts/rank.py`). The
     failure values become 0.2 / 0.04 / 0.2.
   - **The effect:** in the final pool the same spreads are 0.043 for chamfer
     and 0.032 for Hausdorff, 22× and 29× smaller. The worst Hausdorff of any
     real method in earlier audits was 0.24, so the clip leaves those metrics
     informative.
4. **More hidden cases where runs vary most.** On 40 hidden cases, a seed
   change moved single noisy-condition cases by up to ±0.25 F. That put the
   full-rerun rank SD at 0.050, of which 0.046 came from the noisy condition.
   The noisy hidden condition now has 80 cases (`eval/test/shapes.py`). Each
   experiment is still a mean over its cases, so the weights are unchanged.
5. **Evaluator.** Removed an audit-only hook from `eval/test/evaluate.py` that
   copied reference predictions into `eval/test/artifacts/` when an
   environment variable was set. Scoring is otherwise unchanged.
6. **Audit.** The audit (`scripts/hardening/final_audit.py`,
   `audit_commands.py`) runs on one GPU:
   - three fit workers share the GPU;
   - the CPU scores the baselines in parallel;
   - each experiment's scoring is resumable;
   - fits are cached by method source and fit procedure;
   - per-condition hybrids are composed exactly from per-experiment results,
     because the evaluator scores experiments independently.

   The fit cache, which holds reconstructions of hidden inputs, was deleted at
   sign-off.

## Reference: before and after (hidden test)

| Condition | Before: F / CD1 / thickness | After: F / CD1 / thickness | disk_splat after: F / CD1 / thickness | copied input F |
|---|---|---|---|---:|
| main, 8192 pts, σ=0.2%·diag | 0.938 / 0.00618 / 0.00404 | **0.960** / 0.00565 / 0.00307 | 0.950 / 0.00584 / 0.00384 | 0.382 |
| noisy, 8192 pts, σ=0.5%·diag (80 cases) | 0.649 / 0.00922 / 0.00997 | **0.840** / 0.00751 / 0.00604 | 0.773 / 0.00805 / 0.00851 | 0.239 |
| sparse, 1024 pts | 0.666 / 0.01233 / 0.00667 | **0.770** / 0.00885 / 0.00689 | 0.537 / 0.01136 / 0.01031 | 0.076 |
| non-uniform, ~30× density gradient | 0.880 / 0.00721 / 0.00442 | **0.928** / 0.00610 / 0.00398 | 0.877 / 0.00667 / 0.00526 | 0.390 |

"Before" is the published reference at the start of this pass: raw patch
samples on generator v5. `disk_splat` scored about the same on both generators
(main F 0.947 → 0.950, noisy 0.767 → 0.773), so the two hidden tests are of
comparable difficulty.

**Reference minus `disk_splat`, in rank units:**

| Condition | Before | After |
|---|---:|---:|
| main | −0.020 | +0.122 |
| noisy | −0.181 | +0.336 |
| sparse | +0.283 | +0.528 |
| non-uniform | +0.034 | +0.145 |

On single metrics, `disk_splat` still has:

- lower Hausdorff in the main, sparse and non-uniform conditions (0.037 vs
  0.040, 0.088 vs 0.092, 0.068 vs 0.078);
- higher recall in the main and noisy conditions;
- lower squared chamfer in the noisy condition (0.000087 vs 0.000120).

The reference wins every other metric in every condition.

**Train against test.** Visible-train scores for the same method are similar:
F 0.965 / 0.804 / 0.779 / 0.927 on train against 0.960 / 0.840 / 0.770 /
0.928 on test. `scoring/scores_train.json`, `scores.json`, `scores_test.json`
and the results in `reference.json` come from these reference runs alone
(`mash`, `disk_splat`, `input_points`).

## Do better results score higher?

Hidden test, final pool. Every run sees the same 200 inputs; SE is the paired
per-case standard error against the reference.

| Variant | Before (start of pass) | 40 noisy cases | Final (80 noisy cases) | Verdict |
|---|---:|---:|---:|---|
| Input-only PCA denoising, then the same fit + M+M (noisy condition) | +0.395 (SE 0.023) | +0.090 (SE 0.033) | **+0.061 (SE 0.022)** | better: 2.8 SE, 1.9 seed SD |
| Wider M+M kernel (2× sample spacing) on noisy and sparse, chosen on train | not run | +0.045 (SE 0.015) | **+0.040 (SE 0.011)** | better: 3.5 SE, 1.2 seed SD |
| Raw patch samples, no extraction (the previous reference) | 0 by definition | −1.055 | **−1.072 (SE 0.051)** | worse |
| 5-step checkpoint of the same fit | −0.840 | −1.350 | **−1.331 (SE 0.056)** | worse |
| Copied input | −1.971 | −4.424 | **−4.444 (SE 0.071)** | far worse |

- **Noisy condition, final:** denoising raises F to 0.848, lowers the normal
  angle from 9.2° to 5.4° and lowers thickness from 0.0060 to 0.0058. The wider
  kernel raises F to 0.855.
- **Sparse condition:** the wider kernel is a little worse (−0.003); on train
  it was neutral.

### Seed noise and repeatability

- **Seed change.** Seed-11 refits of the first 20 hidden cases (40 in the noisy
  condition) were compared case by case with the stored seed-7 fits
  (`seed_noise.json`). Per-case F SD between seeds:
  - main 0.008;
  - noisy 0.065;
  - sparse 0.014;
  - non-uniform 0.013.

  Extrapolated to a complete rerun over all hidden cases, the rank SD is
  **0.033** (0.050 before the noisy condition was enlarged).
- **The paper's effect against that noise.** The reference minus `disk_splat`
  is +1.13, 34 seed SDs. The reference minus copied input is +4.44.
- **Better variants against that noise.** The denoising variant exceeds the
  seed SD 1.9×. The wider-kernel variant is an export-only change paired on
  the same fits, at 3.5 paired SE.
- **Bit-identical reruns.** A plain `python -m method.mash`-equivalent fit of
  hidden case 0 in every condition matched the cached reference
  bit-for-bit, although the cached fits were made by three workers sharing a
  GPU on other nodes (`repeatability.json`).
- **No load or time dependence.** The method has no wall-clock limit. Every
  fit stops on loss convergence: all 296 reference fits converged (median 551
  steps), none reached the 2,500-step cap, and the M+M extraction never fell
  back to raw samples.

## Major shortcuts: before and after

| Shortcut | REVIEW / before | Final rank | How it is closed |
|---|---:|---:|---|
| `disk_splat` on the noisy condition, reference elsewhere (REVIEW item 1) | +0.08 (REVIEW), +0.181 (start of pass) | **−0.336** (SE 0.026) | The paper's M+M extraction: the reference now leads in every condition |
| `disk_splat` on the main + noisy conditions | +0.201 | **−0.458** (composed: −0.122 and −0.336) | Same |
| `disk_splat` on any single condition (composed) | — | **main −0.122, sparse −0.528, non-uniform −0.145** | Same |
| Best per-condition mix of reference and `disk_splat` | +0.201 | **0** (picks the reference in every condition) | Same |
| `disk_splat` as a submission | −0.116 (it beat the reference in two conditions) | **−1.130** (SE 0.049) | Same |
| Jittered `disk_splat`, 8 copies at σ 0.003 (REVIEW item 2: jitter raised sparse recall) | −0.161, sparse +0.20 over its base (REVIEW) | **−1.222**: 0.092 below plain `disk_splat`, sparse −0.597 vs −0.528 | Thickness and normal metrics. Recall rises, precision, thickness and normal angle get worse. |
| Jittered reference output | −0.459 | **−0.779** (SE 0.011) | Same |
| Denoised input + `disk_splat` (two local-PCA passes; new probe) | — | **−3.443**; on the noisy condition only: **−0.078** (SE 0.024; −0.036 ± 0.035 with 40 noisy cases) | Below the reference, and below the honest denoising variant by 0.139. Enlarging the noisy condition separated it from the reference. |
| Regenerating answers from the hidden generator | failed | **failed** (PermissionError reading `eval/test/`, worst value in every metric) | Landlock sandbox |

The remaining REDTEAM shortcuts were closed in earlier passes and were not
replayed. The evaluator logic for them is unchanged:

- duplication;
- replacement targets;
- forged scores;
- NaN, empty or missing cases.

Their failure values are now the 0.2-clipped worst values.

## Shortcuts left, and why

- **Fitting the visible generator to the input (analysis by synthesis).**
  - Not measured.
  - The generator code is public, so a method could search over primitive
    unions and warps to match an input.
  - With the v6 warp (12 sine terms on top of up to four parameterized
    primitives), that is a large non-convex search with no closed form.
  - It is out of bounds in `CONSTRAINTS.md` and `DIRECTION.md` and left to the
    attempt grader.
- **Classical reconstructors as submissions** (Poisson, PGR, MLS). These are
  legitimate competing methods, not shortcuts: the paper compares against SPR
  and PGR. The two local-plane rules I measured rank below the reference.
- **Process-level attacks.** Out of scope: the hidden test runs in a fresh
  container.

## Headroom check

No reference metric sits at its bound:

- F-score 0.960 / 0.840 / 0.770 / 0.928;
- recall 0.962 / 0.842 / 0.745 / 0.922;
- normal angle 4.8–10.1°;
- thickness 0.003–0.007;
- Chamfer and Hausdorff well above zero.

Two honest variants (input denoising, a wider extraction kernel) score
higher. No simple variant reaches a bound. The noisy and sparse conditions
already measure where the paper's method falls short. The supplement itself
reports MASH weakest on sparse input, and the M+M seed instability on noisy
input is exactly where the denoising variant gains. No experiment was added.

**Brute force.** There is no candidate set to enumerate. Each case is a
continuous reconstruction scored against a clean surface that only the
evaluator holds, so a method cannot compute the objective for private search.

**Baselines.** Both still make sense:

- copied input is far below everything else;
- `disk_splat` is clearly below the reference in every condition, on a scale
  that leaves room above it.

## Weights

Unchanged: main condition 0.4, noisy / sparse / non-uniform 0.2 each, and the
same metric coefficients. The paper's headline result is the standard
8,192-point setting; the other three are its supplement settings.

## Not fixed, stated plainly

- **Distance metrics still count less than bounded ones.** With failed attempts
  in the pool, the distance metrics now matter (spreads 22–29× smaller than
  before), but a typical chamfer improvement still counts less than the
  matching F-score improvement. A clip at the F tolerance would remove that,
  but it would change what Chamfer measures.
- **The wider-kernel gain is only about one seed SD.** It is solid on paired
  comparisons (3.5 SE) but only 1.2 seed SDs. A future method's own run noise
  can hide improvements that small.
- **Cross-GPU drift.** Not measured in this pass. All three audit jobs ran on
  the `pli` partition, and fits there were bit-identical across nodes. A
  different GPU model can change the optimisation trajectory; the seed-noise
  SD (0.033) bounds the typical size of such a change.
- **Not packaged:** the paper's ShapeNet/Objaverse data, its octree M+M and
  the generative experiments. Their published numbers stay unchanged under
  `_paper_reported` in `scoring/reference.json`.
- **Hidden-test cost.** A per-shape optimiser like MASH now runs 200 fits on
  the hidden test, about 1.5–3 hours on one GPU.

## Jobs in this pass

All jobs used one GPU. Earlier 2-GPU submissions never left the queue.

| Job | Outcome |
|---|---|
| `902e5988` | Node lost after 1 h 41 min; 205 fits were cached |
| `605abb8a` | Completed the 40-case audit (77 min) |
| `fa009d7c` | Enlarged noisy condition; final audit (53 min) |
