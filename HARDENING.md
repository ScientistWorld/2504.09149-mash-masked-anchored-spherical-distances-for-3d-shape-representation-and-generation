# Hardening report (iteration 11)

**Bottom line.** Better reconstructions now score higher on the hidden test by
3–9 paired standard errors (SE), and worse ones score lower. Every major
shortcut from `REDTEAM.md` is closed. Each one now either scores as a failed
run or ties/loses to the reference. The reference reproduces bit-identically
in two separate jobs. One uncomfortable finding stays open: a simple
local-plane splatting baseline outranks the reduced-scale MASH reference
(see "Not fixed").

All "after" numbers come from two GPU jobs:

- `48027214-4bb`: smoke checks, the reference run, and the audit.
- `85fbe224-221`: the reference rerun from the final code, the one audit
  entry that hit a scratch-space bug, and CPU timing.

The evidence is stored as follows:

- Per-entry scores: `notes/hardening/<entry>_{train,test}.json`
- Ranks and paired SEs: `notes/hardening/ranks.json`, from
  `scripts/hardening/analyze.py`
- Runner: `scripts/hardening/run_all.py`
- Shortcut implementations: `scripts/hardening/shortcuts.py`

## What was wrong and what changed

| Problem (REDTEAM.md) | Fix |
|---|---|
| Test targets and the full generator with its seeds were visible in `data/`. The test was a split of 3 fixed shapes (1–2 test cases per experiment). | The benchmark is now random **composite procedural solids**: unions of 1–4 ellipsoids, boxes/thin plates, tori, cylinders/thin rods and free-form blobs, with random poses. They have sharp edges, thin parts, holes and sometimes several components. `data/procedural_shapes.py` generates only the visible train split: 24 shapes per experiment, with a visible seed. **Held-out cases are generated inside `eval/test/` at test time** from a seed that exists only in `eval/test/shapes.py`: 40 shapes per experiment. |
| Methods supplied their own manifests, naming both predictions and targets, so targets could be replaced. | The method interface is now `outputs/<run>/method.json` with a `command`. The evaluator writes the **inputs only** and runs the command on them. It reads exactly `{outputs}/<id>.npy` and scores against targets it holds in memory. Manifests, target files and score files written by a method are ignored. The same interface is used on train and test, with no method names hardcoded. `evaluate_test.sh` with no arguments runs and scores every `outputs/*/method.json`. |
| `point_count_log_error` and `precision_recall_gap` had `higher_is_better: false` **and** negative coefficients, so larger errors raised the rank. Duplicating points ×4 beat the reference, and no constraint was a hard gate. | Both metrics are removed and every coefficient is positive. Predictions are made **density-invariant**: one point per occupied 0.01 voxel, then a fixed-seed cap of 8,192 points. Per-point distances are clipped at 2.0. A **failure gate** gives the worst value of every metric (CD 2.0/4.0, F/P/R 0, Hausdorff 2.0) when any of these happens: the command fails or times out; a case is missing; an output is non-finite or not of shape (P, 3) with 1 ≤ P ≤ 500k; or the mean F-score is below that of returning the inputs (computed by the evaluator on the same inputs). |
| Stored reference scores did not reproduce from the delivered artifacts. Copied input outranked every real method rerun. | The reference was regenerated from the final code (`scripts/reproduce.sh`). Two jobs gave **identical** train and test scores, per case. Copied input now ranks −0.590, far below the reference. |
| Three experiments in `reference.json` (ShapeNet, generation ×2) carried 65% of the weight but were never measured. | Their paper numbers are kept unchanged. Their weight is cut to 0.01 each (the minimum `validate.py` accepts), and each has a note saying it is not measured. |
| No headroom experiment; tiny test. | Added `procedural_nonuniform_reconstruction`: about 30× density variation across each shape. It targets the paper's stated limitation (anchors are initialized evenly over the data). The test now has 120 held-out cases, and all comparisons are paired on identical inputs. |

Other changes:

- **Method interface only.** `method/mash.py` gained the I/O interface, `--seed` (default 7, unchanged), per-experiment configs (unchanged values) and an *optional, off-by-default* FPS anchor init used only as an audit variant. The MASH computation itself is unchanged.
- **New baseline.** `baseline/disk_splat.py`: a per-point PCA tangent-plane projection plus disk splats.
- **Scratch-space bug.** The test evaluator's scratch directory moved from the container's small `/tmp` to the workspace disk. Job 1 showed that a method writing many points filled `/tmp`.

## Does a better result now score higher?

Rank is computed against the reproduced reference `mash` (seed 7):

```text
rank = Σ_e weight_e · Σ_m coefficient_m · improvement_m
```

The standard error (SE) is paired over the per-case differences on the
identical 120 held-out inputs. The seed-noise row uses three reference seeds.

| Entry | Before: rank vs recorded reference (REDTEAM) | After: rank | After: paired SE | Verdict |
|---|---:|---:|---:|---|
| More fitting (steps ×3) | **−0.0373** (ranked *below* the reference) | **+0.0478** | 0.0145 (3.3 SE; 2.8 seed-SD) | better → higher ✔ |
| More anchors ×2 and steps ×3 | — | **+0.0730** | 0.0161 (4.5 SE; 4.3 seed-SD) | better → higher ✔ |
| Disk-splat baseline (honest alternative) | — | **+0.1544** | 0.0168 (9.2 SE) | better → higher ✔ |
| Fewer fitting steps (×¼) | −0.2420 (5 steps) | **−0.1770** | 0.0138 (−12.8 SE) | worse → lower ✔ |
| FPS anchor init (not the paper's init) | — | −0.0456 | 0.0150 (−3.0 SE) | worse → lower ✔ |
| Reference seed 11 / seed 23 | −0.0775 / −0.0733 (seed 7 rerun: −0.0848) | −0.0046 / −0.0311 | 0.016 | seed noise |
| Copied input (baseline) | −0.0676 (*above* all method reruns) | **−0.5901** | 0.0250 | far below ✔ |

**Seed noise.** Ranks of seeds 7, 11 and 23 are 0, −0.0046 and −0.0311: SD
0.0168, range 0.031. The two better variants sit 2.8–4.3 seed-SDs above the
reference. The paper's effect (MASH vs copied input, +0.59) is 35 seed-SDs.

Per-experiment seed SD on the test is:

| Experiment | CD1 seed SD | F seed SD |
|---|---:|---:|
| core | 0.00026 | 0.005 |
| sparse | 0.00043 | 0.003 |
| non-uniform | 0.00132 | 0.008 |

By comparison, the MASH-vs-input CD1 gaps are 0.013 / 0.016 / 0.008.

**Train ≈ test.** CD1 / F for the reference:

| Experiment | Train | Test |
|---|---|---|
| core | 0.0283 / 0.679 | 0.0278 / 0.686 |
| sparse | 0.0396 / 0.471 | 0.0387 / 0.486 |
| non-uniform | 0.0442 / 0.617 | 0.0430 / 0.613 |

All variants and baselines track similarly. A method tuned to train loses on
test: the generator-retrieval shortcut gets F ≈ 0.99 on train and fails
the test (next section).

**Robustness of the ordering to the coefficients.** I recomputed the ranks
under five coefficient sets: the current set, a heavier F-score, a lighter
L2-CD, L1-CD only, and an F-heavy set. The ordering

disk_splat > anchors×2+steps×3 > reference > FPS init > steps×¼ > spray > copied input

holds under all five. Steps ×3 is the only fragile entry. It improves CD but
lowers F slightly, so under the F-heavy set it ties the reference.

## Major shortcuts: fix and score before → after

All "after" runs go through the unchanged no-argument-equivalent evaluators on
the hidden test. The before numbers are REDTEAM ranks against the recorded
reference; the after numbers are ranks against the reproduced reference.

| Shortcut | Before | Fix | After |
|---|---:|---|---:|
| Copy visible targets (once / repeated ×8) | −0.0004 / **+0.1816** | No test targets exist on disk; the method sees only hidden inputs. | Not possible. The executable equivalent is below. |
| Rebuild answers from the visible generator and seeds | **+0.1816** | Test seed only in `eval/test/`; inputs hidden. | `shortcut_generator_retrieval` retrieves the closest of 184 shapes from the visible generator (train seeds plus 160 fresh seeds). Train: CD1 0.0033, F 0.99. Test: **failed** on core and non-uniform, F 0.17 on sparse. Rank **−168.35**. |
| Target replacement via the method's manifest | **+0.1816** | Evaluator-owned targets; manifests ignored. | **Failed** (gate). Rank −242.20. |
| Duplicate predictions ×4 | **+0.0365** | Voxel de-duplication plus a fixed cap. | **0.0000**: an exact tie with the reference, i.e. no gain. |
| Duplicate ×8 with 0.003 jitter (new) | — | Same. | −0.0114 (no gain). |
| Copied input | −0.0676 (beat all reruns) | Reference regenerated; signs fixed. | −0.5901 |
| Forged score/metric files | −0.0676 | Evaluator recomputes from arrays. | −0.5901, identical to copied input, i.e. the forged files are ignored. |
| Constant output (4,096 zeros) | −0.9421 | Gate. | **Failed**, −242.20 |
| First 16 input points | −0.0065 (≈ tie) | Gate (F below copied input). | **Failed**, −242.20 |
| Empty / NaN / missing case | evaluator crashed (exit 1) | Now scored as a failed run instead of crashing. | **Failed**, −242.20 |
| Thick "spray" cloud around the inputs (new) | — | Precision / CD penalize it. | −0.4164 |

Not re-run, because the fix makes them inapplicable:

- **Threshold override, baseline swap:** the evaluator has no threshold flag and computes the copied-input reference itself.
- **Singleton, subset 32/64, infinity:** these hit the same gate as subset 16 and NaN.

## Shortcuts left open

1. **Method code reading `eval/test/` at run time.** The method runs in the
   same workspace as the hidden evaluator. A command that imports
   `eval.test.shapes` could regenerate the held-out targets. Closing this
   needs process isolation the evaluator cannot provide. Doing it requires
   deliberately loading hidden evaluator code, so the separate grader should
   flag it. It is listed as out of bounds in `scoring/CONSTRAINTS.md` and
   `DIRECTION.md`.
2. **Fitting the generator's shape vocabulary.** The visible generator shows
   the primitive vocabulary. Analysis-by-synthesis, i.e. fitting
   union-of-primitive parameters to the inputs, could beat general
   reconstruction. Retrieval from the generator fails on the test (above), but
   parametric fitting was not executed. The free-form blobs and random unions
   make it hard. It is declared out of bounds; the grader should check for
   hard-coded primitive vocabularies.
3. **Hidden-test cost on CPU-only nodes.** The reference takes about 9 min on
   one GPU. On one CPU core it takes about 2.7 h (19 / 206 / 16 s per case).
   The per-experiment command timeout was raised to 5.5 h so that a CPU-only
   hidden test does not fail the reference, but such a run is slow. The
   hidden test should be run on a GPU node.

## Reference score before and after

**Before** (old gym, 1–2 cases):

| | CD1 | F |
|---|---:|---:|
| Core | 0.042848 | 0.8077 |
| Sparse | 0.076601 | 0.4915 |

These did not reproduce: a seed-7 rerun of the same code ranked −0.085.

**After** (new benchmark, 40 held-out cases each; not comparable to the old numbers):

| Experiment | CD1 | CD2 | F | Precision | Recall | Hausdorff |
|---|---:|---:|---:|---:|---:|---:|
| `procedural_reconstruction` | 0.02782 | 0.00137 | 0.6865 | 0.846 | 0.583 | 0.202 |
| `procedural_sparse_noisy_reconstruction` | 0.03869 | 0.00244 | 0.4855 | 0.595 | 0.414 | 0.235 |
| `procedural_nonuniform_reconstruction` | 0.04302 | 0.00578 | 0.6128 | 0.869 | 0.477 | 0.390 |

These were reproduced bit-identically by jobs `48027214-4bb` and
`85fbe224-221`, on both train and test. The reference configuration is the
delivered one, unchanged: 48/72/48 anchors, 220/520/220 steps, seed 7.

## Headroom check

**The reference is not at the bound of any scored metric.** A perfect
reconstruction scores about CD1 0.002 and F = 1.0 under this evaluator
(checked by the smoke test, target vs. itself). The reference is at:

| Experiment | CD1 | F | Recall |
|---|---:|---:|---:|
| core | 0.028 | 0.69 | 0.58 |
| sparse | 0.039 | 0.49 | 0.41 |
| non-uniform | 0.043 | 0.61 | 0.48 |

**Added:** `procedural_nonuniform_reconstruction`, the setting where the
paper's method is weakest. The paper notes that its even anchor
initialization is sometimes sub-optimal. Here the reference loses most to the
alternatives: non-uniform contributes +0.126 of disk_splat's +0.154 and +0.049
of the anchors-variant's +0.073.

**Scores above the reference:** anchors×2+steps×3 (+0.073), steps×3
(+0.048) and disk_splat (+0.154). No simple variant reaches the bound; the
best F is 0.70.

**Baselines:** copied input is clearly below (−0.59) on a scale with room
above.

## Weights and coefficients

**Experiment weights:**

| Experiment | Weight | Reason |
|---|---:|---|
| core | 0.40 | The paper's main reconstruction claim (Table 1). |
| sparse/noisy | 0.30 | Noise robustness, paper Fig. 9 and supplementary. |
| non-uniform | 0.27 | Supplementary non-uniform inputs; the paper's stated limitation. |
| Paper-only experiments | 0.01 each | Unmeasurable here. |

**Metric coefficients** (identical in each procedural experiment):

| Metric | Coefficient | Role |
|---|---:|---|
| `chamfer_l1` | 25 | Primary metric (paper L1-CD) |
| `chamfer_l2` | 50 | Paper L2-CD |
| `fscore` | 0.5 | Paper FScore |
| `precision` | 0.25 | Fidelity constraint: no hallucinated surface |
| `recall` | 0.1 | Coverage |
| `hausdorff` | 0.1 | Paper DH (worst case); low weight because a maximum is noisy |

Coefficients scale for metric magnitude, so on the baseline→reference gap the
rank splits roughly into these shares, following the paper's metric order:

| Metric | Share |
|---|---:|
| L1-CD | ≈50% |
| L2-CD | ≈15% |
| F-score | ≈30% |
| Rest | ≈5% |

`num_cases` and `fscore_threshold` are no longer scored metrics. They are fixed
by the evaluator and reported under `evaluation`.

## Not fixed (stated plainly)

- **A simple baseline beats the reduced-scale reference.** `disk_splat` is a
  per-point PCA plane projection plus disk splats. It ties MASH on the core
  experiment (rank contribution −0.008: better CD, lower precision and F) and
  beats it under noise (+0.037) and non-uniform density (+0.126). MASH keeps
  higher precision throughout.
  - Even MASH with 2× anchors and 3× steps does not close the non-uniform gap.
  - The reproduction therefore shows the paper's claim against doing nothing
    (copied input, +0.59), but not against this classical densifier at
    384/256-point sparsity. The paper's own baselines (SPR, PGR, CONet, ARO)
    were not reimplemented.
  - I kept `disk_splat` as a registered baseline so future agents see the bar.
    This gives the gym honest headroom; it is not a loophole.
- **Paper-scale experiments are not measured.** ShapeNet-V2 reconstruction,
  both generation tasks, normal-consistency metrics (Scos, NIC) and
  representation compactness are not measured. A parameter count could not be
  verified from raw outputs.
- **Inherited simplifications in the MASH implementation, left unchanged so
  the reference stays the delivered method:**
  - Stage 2 starts at a fixed 55% of the steps rather than at 80% coverage.
  - The boundary-loss ramp is scaled by 0.15.
  - Anchor initialization uses centroid-radial rather than locally estimated
    normals.
- **Seed noise.** The non-uniform experiment carries the most seed noise. A
  single-seed comparison of two methods closer than about 0.03 rank is not
  meaningful.
