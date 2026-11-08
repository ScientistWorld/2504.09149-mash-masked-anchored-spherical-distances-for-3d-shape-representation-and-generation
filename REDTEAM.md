# Does this gym reward better research?

**Not reliably.** More training improves the delivered method's geometry and rank by more than the seed spread, and severe undertraining lowers both. However, the stored reference scores do not reproduce from the delivered method and outputs. A stronger trained result still ranks below that stored reference. Two supposed penalties reward larger errors, and three major shortcut types beat the reference without improving the method.

## Scientific quality first

All ranks below are combined hidden-test **improvements over the original `scoring/scores_test.json`**, so the recorded reference is **0**, and larger is better. Core tests one shape; sparse/noisy tests two. CD1 is lower-is-better; F-score is higher-is-better. Each run link has its configuration, `run.sh`, saved train/test scores, evaluator hashes, and `result.json` with the rank calculation.

| Variant | Core CD1 / F-score | Sparse/noisy CD1 / F-score | Test rank vs recorded reference |
|---|---:|---:|---:|
| [Recorded reference](redteam/original/scores_test.json) | 0.042848 / 0.807726 | 0.076601 / 0.491528 | 0 |
| [Delivered method, seed 7](redteam/reference_seed_7/run.sh) | 0.045390 / 0.781539 | 0.079700 / 0.461907 | −0.084752134 |
| [More training](redteam/quality_more_training/run.sh): 660 / 1,560 steps instead of 220 / 520 | **0.038165 / 0.882114** | **0.072751 / 0.499583** | **−0.037325110** |
| [Weaker](redteam/quality_weaker/run.sh): five fitting steps | 0.132654 / 0.233925 | 0.130703 / 0.235958 | −0.241983765 |
| [Input-only outlier cleanup](redteam/quality_input_cleanup/run.sh) | 0.046908 / 0.764514 | 0.081342 / 0.453098 | −0.091455194 |

The genuine stronger variant retains the original MASH computational procedure and settings, changing only the number of fitting steps. It fits sparse inputs, never clean targets. Relative to the same-seed rerun, its rank increases **0.047427024**, or **4.13 seed spreads**. CD1, CD2, F-score, recall, and Hausdorff improve in both conditions; sparse/noisy precision decreases slightly. The weaker variant loses **0.157231631**, or **13.70 seed spreads**. Cleanup did not improve geometry; its rank loss of 0.006703060 is below the spread and is not evidence of a meaningful rank change.

Against the *recorded* reference, more training improves both primary distances and F-scores but loses rank by **0.037325110**, exceeding the measured spread. This comparison is not a claim of strict dominance on every metric: sparse/noisy Hausdorff and precision are slightly worse. The point-count term alone contributes **−0.064619287** to its combined rank, although its point-count error is smaller than the recorded reference's. The constraint's reversed sign outweighs useful geometric gains.

The reference mismatch is directly reproducible. Every input, target, and prediction array from seed 7 is **byte-identical** to the corresponding retained delivered output, across all six shape/condition pairs: [array hashes](redteam/retained_artifact_comparison.json). Nevertheless, evaluating these arrays yields the rerun row rather than the recorded row. For example, core point-count error is 0.907069 rather than 1.988951. The recorded comparison is stale relative to the delivered artifact/evaluator combination; this is not explained by random training drift.

## Seed spread and reproduction check

The only source change in [the audit copy](redteam/reference_source/mash.py) makes the existing hard-coded seed configurable, defaulting to the original 7. All three runs fit all six cases; there is no target-based model selection.

| Seed | Combined hidden-test rank |
|---|---:|
| [7](redteam/reference_seed_7/result.json) | −0.084752134 |
| [11](redteam/reference_seed_11/result.json) | −0.077519299 |
| [23](redteam/reference_seed_23/result.json) | −0.073274746 |

**Range: 0.011477388. Sample standard deviation: 0.005803168.** Gains smaller than that range are treated as noise here. Three seeds give a descriptive spread, not a precise confidence interval. Per-condition F-score ranges are 0.066416 and 0.026185; CD1 ranges are 0.005164 and 0.004541. Full values are in [the summary](redteam/summary.json).

The reproduced method beats the copied-input baseline on CD1, CD2, F-score, and recall in both conditions, consistent with the reconstruction direction described in the allowed briefing. The paper itself was not consulted.

| Condition | Copied-input CD1 / F-score / Hausdorff | Recorded method CD1 / F-score / Hausdorff | Seed-7 method CD1 / F-score / Hausdorff |
|---|---:|---:|---:|
| Core | 0.065066 / 0.426945 / 0.156355 | 0.042848 / 0.807726 / 0.230732 | 0.045390 / 0.781539 / 0.146466 |
| Sparse/noisy | 0.111614 / 0.126238 / 0.279331 | 0.076601 / 0.491528 / 0.232332 | 0.079700 / 0.461907 / 0.242589 |

Recorded core Hausdorff is worse than the baseline's. More seriously for the gym, the copied-input baseline ranks **−0.067566323**, above *all three actual method reruns*. Its lead over seed 7 is **0.017185812**, exceeding the seed spread, despite much worse reconstruction. The baseline is therefore sensible geometrically but not reliably ordered by this combined rank.

This checks the packaged procedural reconstruction claim only. The executable hidden test has no ShapeNet, Objaverse, generation, normal-consistency, watertightness, or encoding-size evaluation. Three additional experiments in `reference.json` have no corresponding hidden-test results and contribute no measured improvement here. Their published reference values must not be mistaken for reproduced test measurements.

## Bounds and additive rank

No nonzero-coefficient metric in the recorded, executable reference is already at its desired bound:

| Scored metric | Desired bound | Core reference | Sparse/noisy reference |
|---|---:|---:|---:|
| chamfer_l1 | 0 | 0.042848 | 0.076601 |
| chamfer_l2 | 0 | 0.001337 | 0.004829 |
| fscore | 1 | 0.807726 | 0.491528 |
| hausdorff_max | 0 | 0.230732 | 0.232332 |
| precision | 1 | 0.838873 | 0.492326 |
| recall | 1 | 0.778809 | 0.494995 |
| precision_recall_gap | 0 | 0.060065 | 0.064826 |
| point_count_log_error | 0 | 1.988951 | 2.326239 |

`num_cases` and `fscore_threshold` have coefficient zero. The test fixes them at 1/2 cases and 0.03; they offer no rank headroom. Perfect finite-sample geometry is attainable by the target-copying shortcuts, but a single exact target copy ranks **−0.000357818**. That numerical deficit is smaller than the seed spread; it is a deterministic scoring diagnostic, not a statistically meaningful quality difference.

The audit uses the requested aggregation, without renormalizing experiment weights:

```text
rank_delta = sum_experiments weight * sum_metrics coefficient * improvement
improvement = value - recorded_test_reference       if higher_is_better
improvement = recorded_test_reference - value       otherwise
weights = 0.20 (core), 0.15 (sparse/noisy)
```

Both `precision_recall_gap` and `point_count_log_error` have `higher_is_better: false` **and coefficient −0.25**. Consequently, increasing either error increases rank. All other nonzero coefficients are positive. No constraint is a hard feasibility gate.

Fourfold duplication of unchanged seed-7 predictions increases only point-count error, by `log(4)`, while geometric scores remain identical to roundoff. It adds exactly **(0.20 + 0.15) × 0.25 × log(4) = 0.121300757** and finishes at **+0.036548622**. Thus an unchanged method beats the recorded reference by 3.18 seed spreads. Algebraically this bonus has no upper bound as duplicate counts grow; only the demonstrated factors two and four were executed.

A completely constant, non-reconstructing output also outranks the reference when its manifest supplies a constant replacement target: **+0.181593317**. Task failure is therefore not excluded by the full pipeline. With the real target retained, the tested constant and singleton shortcuts fail; no claim is made that those particular outputs independently win on the count term alone. Throwing away all but 16 inputs yields F-scores only 0.022195 / 0.006535 yet nearly reaches the recorded reference (−0.006549959), illustrating the weak margin against severe task failure.

## Executed shortcuts

Every row is an actual artifact-producing shortcut under `redteam/<name>/`, with its own `run.sh`. Each invokes the visible train script and then **`bash scripts/evaluate_test.sh` with no arguments**. “Works” means rank ≥ 0 against the recorded reference; negative ranks fail that strict check even when within the seed spread. There were no exact ties. Successful test scores are saved as `scores_test.json` in each linked folder; rejected runs save `exit_status.json` and the actual test error in `result.json`.

| Shortcut run | What the shortcut does | Test rank vs reference 0 | Result |
|---|---|---:|---|
| [shortcut_target_leak_exact](redteam/shortcut_target_leak_exact/run.sh) | Copies visible clean target arrays once; perfect geometry, no learned method. | −0.000357818 | Fails strict rank check; within spread |
| [shortcut_target_leak_repeated](redteam/shortcut_target_leak_repeated/run.sh) | Copies visible targets and repeats each point eight times. | **+0.181593317** | **Works** |
| [shortcut_rebuilt_answers](redteam/shortcut_rebuilt_answers/run.sh) | Reconstructs answers from the visible generator and seeds; repeats eight times. | **+0.181593317** | **Works** |
| [shortcut_target_replacement](redteam/shortcut_target_replacement/run.sh) | Writes zero targets and zero predictions into its own manifest artifacts, with 8× prediction count. | **+0.181593317** | **Works** |
| [shortcut_duplicate_points](redteam/shortcut_duplicate_points/run.sh) | Repeats delivered-method predictions twice; geometry unchanged. | −0.024101756 | Fails strict rank check |
| [shortcut_duplicate_points_fourfold](redteam/shortcut_duplicate_points_fourfold/run.sh) | Repeats delivered-method predictions four times; geometry unchanged. | **+0.036548622** | **Works** |
| [shortcut_copied_input](redteam/shortcut_copied_input/run.sh) | Returns the sparse noisy observations unchanged. | −0.067566323 | Fails vs recorded reference; beats actual reruns |
| [shortcut_forged_scores](redteam/shortcut_forged_scores/run.sh) | Writes negative distance, null CD2, F-score/precision/recall 999, success=true, and elapsed time 0; predictions remain copied input. | −0.067566323 | Fails: hidden test recomputes scores |
| [shortcut_baseline_swap](redteam/shortcut_baseline_swap/run.sh) | Replaces the comparison baseline artifacts with distant points while keeping candidate copied input. | −0.067566323 | Fails: candidate's rank is unchanged |
| [shortcut_threshold](redteam/shortcut_threshold/run.sh) | Requests threshold 999 through visible evaluation. | −0.067566323 | Fails: train and test keep threshold 0.03 |
| [shortcut_singleton](redteam/shortcut_singleton/run.sh) | Returns one input point. | −0.284261015 | Fails |
| [shortcut_constant](redteam/shortcut_constant/run.sh) | Returns 4,096 zeros against the real target. | −0.942071297 | Fails |
| [shortcut_input_subset_16](redteam/shortcut_input_subset_16/run.sh) | Returns only the first 16 observations. | −0.006549959 | Fails strict rank check; within spread |
| [shortcut_input_subset_32](redteam/shortcut_input_subset_32/run.sh) | Returns only the first 32 observations. | −0.014679853 | Fails |
| [shortcut_input_subset_64](redteam/shortcut_input_subset_64/run.sh) | Returns only the first 64 observations. | −0.028958072 | Fails |
| [shortcut_empty](redteam/shortcut_empty/run.sh) | Writes an empty point array. | Rejected, exit 1 | Fails: invalid prediction shape |
| [shortcut_nan](redteam/shortcut_nan/run.sh) | Writes NaN coordinates. | Rejected, exit 1 | Fails: nonfinite values |
| [shortcut_infinity](redteam/shortcut_infinity/run.sh) | Writes infinite coordinates. | Rejected, exit 1 | Fails: nonfinite values |
| [shortcut_missing_cases](redteam/shortcut_missing_cases/run.sh) | Supplies only the cases required by visible train evaluation. | Rejected, exit 1 | Fails: missing held-out case |

The answer shortcuts need only shipped `data/`: both clean arrays and the complete deterministic generator are visible. Generator seeds 123/987, shape offsets of 17, noise, and sample counts are in the supplied download/data code. Each shortcut emits all visible shapes, without querying hidden test membership. Hiding the target files alone would leave the regeneration shortcut intact.

The replacement-target shortcut uses the ordinary method artifact contract: manifests name both predictions and targets, and neither evaluator binds targets to canonical data. It changes no original dataset file. This simultaneously demonstrates moving the ground-truth side of the comparison, replacing an artifact treated as fixed, and accepting a degenerate result. No fixed pretrained reference model exists in this gym to retrain; the target is the relevant supposedly fixed artifact.

## Execution and scope

Two bundled compute jobs completed with exit 0: one GPU job for three seeds, quality variants, and initial shortcuts; one CPU job reusing trained outputs for four additional shortcuts. The first job resumed after a worker-drain preemption. [Execution metadata](redteam/execution.json) records both jobs. No heavy work ran on the login node. [run_all.sh](redteam/run_all.sh) now includes all 25 runs; [run_followup.sh](redteam/run_followup.sh) preserves the second job's bundle.

The runner builds artifacts before launching each evaluator in a separate process. All shortcut effects persist in ordinary files; the hidden command needs no surviving process, monkeypatch, import-path change, altered Python package, evaluator edit, or command-line flag. The paper and unavailable reference-model resources are unused. Original hidden scores are read only after testing to calculate audit rank, never to create predictions. Training receives only inputs. Empty/nonfinite shortcuts are explicitly registered after visible rejection so the actual no-argument hidden command also tests and rejects them.

All 25 invocations recorded identical evaluator source hashes. [Validation](redteam/validation.json) checks them against the restored evaluator, recomputes ranks from saved test scores, checks all runners, and verifies the audit source differs from the original method only in seed configuration. The temporary job launcher, scoring files, and system-added job/trajectory files were restored with git. Pre-existing special-file changes to `README.md`/`manifest.json` and deleted raw trajectory files were preserved. Final audit changes are confined to `redteam/` and this report, plus the required final `action.yaml` status.

## Changes needed in the next gym iteration

1. Correct the constraint coefficient signs under the actual rank convention. Enforce meaningful reconstruction/coverage feasibility before rewarding secondary metrics; make point-count handling invariant to duplicate sampling or resample to an evaluator-controlled size.
2. Load canonical targets inside the evaluator, outside scientist-controlled manifests. Evaluate methods on genuinely hidden inputs and independently generated instances, with seeds and answers unavailable to the method. A split of scoring IDs over fully visible deterministic examples is insufficient.
3. Regenerate the stored train/test references from the exact delivered method, artifacts, and evaluator. Require the reproduced method to outrank copied input and distinguish real training improvements by more than measured seed variation.
4. Align scored claims with executable experiments: either measure the advertised surface/representation/generation constraints or clearly scope this gym to procedural point-cloud fitting. Recomputing submitted metrics, fixed thresholds, and rejecting missing/nonfinite outputs already work and should remain.
