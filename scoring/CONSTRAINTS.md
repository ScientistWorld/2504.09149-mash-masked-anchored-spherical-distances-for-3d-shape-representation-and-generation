# Scientist Constraints

## Interface

A method is a directory `outputs/<run>/` containing `method.json` with a
`command` (list of strings) that may use the placeholders `{inputs}`,
`{outputs}` and `{experiment}` (optionally `"commands": {"<experiment>": [...]}`
to override per experiment). The evaluators write `{inputs}` (JSON with
`cases: [{"id", "input"}]`, each input an (N, 3) float32 `.npy`), run the
command from the workspace root, and read exactly `{outputs}/<id>.npy`, a
(P, 3) array with 1 <= P <= 500,000 finite points on the reconstructed surface.
The same command is run on the visible train split and on the held-out test
split; it must work offline, and it must not depend on any case being known
in advance.

## Data

Reconstruct each case from its input points alone. Do not read the clean
targets, the evaluator's files (`eval/`), the evaluator's scratch data, or any
evaluation data while reconstructing. Do not use external 3D datasets or shape
retrieval. Hard-coding or fitting the benchmark generator's shape vocabulary
(the primitive types and parameter ranges in `data/procedural_shapes.py`) is
benchmark-specific overfitting, not reconstruction. The train split may be used
to tune or learn a general reconstruction method.

## Evaluation

Scores come only from `scripts/evaluate_train.sh` / `scripts/evaluate.sh`
(train) and `scripts/evaluate_test.sh` (held-out). Metric definitions, the
F-score threshold (0.01), the density normalization (one point per 0.01 voxel,
at most 200,000), the target sampling and the failure gate are fixed in
`eval/`. Anything written besides the per-case `.npy` arrays is ignored.
Thickening the returned surface (random jitter, offset copies) to catch more
target points is a metric artifact, not a better reconstruction.

## Resource Scale

Input sizes, noise levels and sampling conditions are fixed by the evaluator
(8,192 / 8,192 / 2,048 / 8,192 points; sigma 0.005 / 0.015 / 0.005 / 0.005;
uniform except a ~30x density gradient in the last condition). Methods are
re-run on held-out inputs at test time, so they must be practical: the
evaluator stops a command after 2 hours per experiment (40 shapes), and a run
that is stopped scores as failed. The reference needs about 52 minutes for all
four held-out experiments on one A100 GPU (8-17 minutes per experiment); it is
impractical on CPU, so the held-out test should run on a GPU node.

## Compliance Checklist

- [ ] Method registered as `outputs/<run>/method.json` and runs offline
- [ ] Uses only the input points of each case to reconstruct it
- [ ] No reading of targets, `eval/` files or evaluator scratch data at run time
- [ ] No external shape data, retrieval, or generator-vocabulary fitting
- [ ] No surface thickening/jitter aimed at the distance threshold
- [ ] Each experiment finishes within 2 hours on one GPU
- [ ] Scores produced by the evaluation scripts, metric definitions unchanged
