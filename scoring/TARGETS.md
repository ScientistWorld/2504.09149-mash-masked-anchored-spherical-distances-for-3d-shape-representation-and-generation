# Evaluation Targets

All targets are scored on 40 held-out shapes per experiment that are generated
inside `eval/test/` at test time; the method is run on their inputs through
`outputs/<run>/method.json`. `bash scripts/evaluate_train.sh` gives the same
metrics on the visible train split (24 shapes per experiment). The rank sums,
over experiments, weight x sum over metrics of coefficient x improvement over
the reference (`mash`) in `scoring/scores_test.json`, each improvement taken in
the metric's better direction and divided by how much the metric varies
across the attempts ranked on this gym (coefficients set importance, not
units).

## Primary: procedural_reconstruction (weight 0.40)
Surface reconstruction from 8,192 unoriented points with light noise (sigma 0.005).

- **Primary metric**: `chamfer_l1` (lower is better, coefficient 1.0)
- **Benefit metrics**: `fscore` (higher, 1.0), `chamfer_l2` (lower, 0.5),
  `recall` (higher, 0.25)
- **Constraint metrics**: `precision` (higher, 0.5: no surface where the object
  is not), `hausdorff` (lower, 0.25: no stray patches or large holes)
- **Hard constraints (failure gate)**: one finite (P, 3) array per case with
  1 <= P <= 500,000; command exits 0 within 2 hours per experiment; mean F-score
  not below returning the input points. Failing any of these gives the worst
  value of every metric for that experiment.

## Additional: procedural_noisy_reconstruction (weight 0.20)
Same task from 8,192 points with sigma 0.015 noise. Same metrics, coefficients
and failure gate.

## Additional: procedural_sparse_reconstruction (weight 0.20)
Same task from 2,048 points with sigma 0.005 noise. Same metrics, coefficients
and failure gate.

## Additional: procedural_nonuniform_reconstruction (weight 0.20)
Same task from 8,192 points (sigma 0.005) whose sampling density varies ~30x
across the shape. Same metrics, coefficients and failure gate.

## Not measured here
The paper's ShapeNet-V2 reconstruction table, category-conditioned generation
and image-conditioned generation are kept in `scoring/reference.json` under
`_paper_reported` with the paper's numbers for reference only (not scored);
this gym packages no ShapeNet/Objaverse data or generative model.
Normal-consistency metrics (Scos, NIC) and representation size are not scored:
outputs are point sets, and a self-reported parameter count could not be
verified from raw outputs.
