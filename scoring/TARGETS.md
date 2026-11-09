# Evaluation Targets

All targets are scored on held-out shapes generated inside `eval/test/` at test
time; the method is run on their inputs through `outputs/<run>/method.json`.
`bash scripts/evaluate_train.sh` gives the same metrics on the visible train
split. Rank = sum over experiments of weight x sum over metrics of coefficient
x improvement over the reference (`mash`) in `scoring/scores_test.json`.

## Primary: procedural_reconstruction (weight 0.40)
Surface reconstruction from 384 unoriented, lightly noisy points.

- **Primary metric**: `chamfer_l1` (lower is better, coefficient 25)
- **Benefit metrics**: `chamfer_l2` (lower, 50), `fscore` (higher, 0.5),
  `recall` (higher, 0.1)
- **Constraint metrics**: `precision` (higher, 0.25: no hallucinated surface),
  `hausdorff` (lower, 0.1: no stray patches or large holes)
- **Hard constraints (failure gate)**: one finite (P, 3) array per case with
  1 <= P <= 500000; command exits 0; mean F-score not below returning the input
  points. Failing any of these gives the worst value of every metric.

## Additional: procedural_sparse_noisy_reconstruction (weight 0.30)
Same task from 256 points with sigma = 0.03 noise. Same metrics, coefficients
and failure gate.

## Additional: procedural_nonuniform_reconstruction (weight 0.27)
Same task from 384 points whose sampling density varies ~30x across the
shape. Same metrics, coefficients and failure gate. This is the setting where
the reference method is weakest.

## Not measured here
The paper's ShapeNet-V2 reconstruction table, category-conditioned generation
and image-conditioned generation are kept in `scoring/reference.json` with the
paper's numbers for reference only (weight 0.01 each); this gym packages no
ShapeNet/Objaverse data or generative model, so no method is scored on them.
Normal-consistency metrics (Scos, NIC) and representation size are not scored:
outputs are point sets, and a self-reported parameter count could not be
verified from raw outputs.
