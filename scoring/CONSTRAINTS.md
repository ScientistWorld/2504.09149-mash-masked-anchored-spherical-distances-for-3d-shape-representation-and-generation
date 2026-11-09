# Scientist Constraints

## Interface

A method is a directory `outputs/<run>/` containing `method.json` with a
`command` (list of strings) that may use the placeholders `{inputs}`,
`{outputs}` and `{experiment}` (optionally `"commands": {"<experiment>": [...]}`
to override per experiment). The evaluators write `{inputs}` (JSON with
`cases: [{"id", "input"}]`, each input an (N, 3) float32 `.npy`), run the
command from the workspace root, and read exactly `{outputs}/<id>.npy`, a
(P, 3) array with 1 <= P <= 500000 finite points on the reconstructed surface.
The same command is run on the visible train split and on the held-out test
split; it must work offline, and it must not depend on any case being known
in advance.

## Data

Reconstruct each case from its input points alone. Do not read the clean
targets, the evaluator's files, or any evaluation data while reconstructing.
Do not use external 3D datasets or shape retrieval. Hard-coding or fitting the
benchmark generator's shape vocabulary (`data/procedural_shapes.py`) is
benchmark-specific overfitting, not reconstruction; the train split may be
used for tuning hyperparameters of a general method.

## Evaluation

Scores come only from `scripts/evaluate_train.sh` / `scripts/evaluate.sh`
(train) and `scripts/evaluate_test.sh` (held-out). Metric definitions, the
F-score threshold (0.03), the density normalization and the failure gate are
fixed in `eval/`. Anything written besides the per-case `.npy` arrays is
ignored.

## Resource Scale

Input sizes, noise levels and sampling conditions are fixed by the evaluator
(384 / 256 / 384 points; sigma 0.01 / 0.03 / 0.01; uniform / uniform / ~30x
density gradient). Methods are re-run on held-out inputs at test time, so they
must be practical to run: the evaluator stops a command after 5.5 hours per
experiment; the reference needs about 3 minutes per experiment on one GPU
(about 13 / 140 / 11 minutes for the three experiments on a single CPU core).

## Compliance Checklist

- [ ] Method registered as `outputs/<run>/method.json` and runs offline
- [ ] Uses only the input points of each case to reconstruct it
- [ ] No reading of targets, `eval/` files or evaluator scratch data at run time
- [ ] No external shape data, retrieval, or generator-vocabulary fitting
- [ ] Scores produced by the evaluation scripts, metric definitions unchanged
