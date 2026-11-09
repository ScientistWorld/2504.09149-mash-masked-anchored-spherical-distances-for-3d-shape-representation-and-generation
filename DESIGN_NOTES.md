> **Superseded by HARDENING.md (iteration 11):** the evaluation described below (3 fixed shapes, point-count and precision-recall-gap metrics, artifact manifests) was replaced.

# Train/Test Evaluation Design Notes

## Checked

- Compared `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh`; train calls `eval.train.evaluate`, test calls `eval.test.evaluate`, and each writes the intended split score file through its module.
- Checked that the split evaluators read output artifacts (`manifest.json`, `target_*.npz`, `pred_*.npz`) and do not import from `method/`.
- Checked for train/test cross-imports, hardcoded method defaults, paper-agreement metric names, and early `scoring/scores_train.json` / `scoring/scores_test.json` stubs.
- Confirmed both split scripts pass `bash -n`.

## Changed

- Added `precision_recall_gap` to the shared point-cloud metrics. This penalizes one-sided reconstructions where a method gets high precision by predicting only an easy subset, or high recall by over-covering with noisy predictions.
- Added `point_count_log_error` to the shared point-cloud metrics. This is a small constraint metric that discourages methods from gaming geometric scores by changing output density rather than improving the reconstruction.
- Added both new metrics to the procedural experiments in `scoring/reference.json`, including reference values for the packaged runs and descriptions for all metric entries.
- Fixed a method-discovery edge case: `eval/train/evaluate.py` now records the resolved run path for each scored method, and `eval/test/evaluate.py` uses that mapping when mirroring train methods. This keeps held-out scoring zero-effort when a future agent evaluates a direct output directory outside `outputs/`.

## Runtime Concerns For Runner Iteration

- The split still has only three procedural cases per experiment. The train/test split is useful for shortcut detection by shape topology, but small-sample variance remains a risk.
- `point_count_log_error` is intentionally low-weighted because the current MASH reproduction emits many more samples than the 4096-point target. Watch for this metric being too blunt; it should catch density shortcuts without dominating real geometric improvement.
- The hidden test slice still relies on final method artifacts containing all held-out case IDs in the same output directory or manifest that train scored. If a future method writes only train-visible cases, test should fail clearly with the missing-case error.
