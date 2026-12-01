# Experiment Overview

Recover a complete clean surface from noisy unoriented point observations.
Objects are composite solids with smooth bodies, sharp edges, thin plates and
rods, holes and occasionally disconnected components, bent by a smooth random
deformation (no face is an exact plane, cylinder or sphere) and normalized to
the unit sphere. Each condition has 24 visible train shapes and 40 independent held-out
shapes (80 in the high-noise condition, whose per-shape results vary most). The hidden evaluator runs the submitted procedure on unseen inputs.

Every experiment measures mean two-way distance (`chamfer_l1`, primary), mean
squared distance (`chamfer_l2`), precision, recall and F-score at tolerance
0.01, and symmetric worst distance (`hausdorff`). Normal cosine consistency
(`normal_consistency`, higher) and unoriented angular error in degrees
(`normal_angle`, lower) measure surface orientation. `surface_thickness`
(lower) is RMS displacement normal to the clean surface: covering more of an
object by returning a thick cloud must not count as recovering its surface.
These fidelity constraints are scored alongside coverage.

Both surfaces are sampled by deterministic farthest-point sampling to at most
50,000 points after fine de-duplication. Per-point distances are clipped at
0.2, so a failed run's worst values stay on the scale of real reconstructions. This fixes the sampling budget across
reconstructions. Invalid or incomplete output, command failure, more than 1%
exact repeated rows, or mean F-score below the evaluator's copied-input
comparison fails the entire run: every metric in every condition gets its
worst value. No elapsed-time quantity is scored or used to stop a method.

## procedural_reconstruction (weight 0.40)

8,192 input points with Gaussian noise of standard deviation 0.002 times the
object's bounding-box diagonal. Tests completion and fine geometric fidelity
under the standard observation density.

## procedural_noisy_reconstruction (weight 0.20)

8,192 input points with standard deviation 0.005 times the bounding-box
diagonal. Tests recovery of the underlying surface when observation noise
exceeds the distance tolerance, including orientation and surface thickness.

## procedural_sparse_reconstruction (weight 0.20)

1,024 input points with light noise (0.002 times the bounding-box diagonal).
Tests filling large gaps while preserving edges, holes and thin structures.

## procedural_nonuniform_reconstruction (weight 0.20)

8,192 lightly noisy points with roughly a 30-fold density gradient across the
object. Tests coverage of poorly observed regions as well as dense regions.
This condition and the sparse condition expose limitations beyond the standard
setting; none is an agreement test against published numbers.

Normal displacements are capped at 0.02 (twice the distance tolerance) before
RMS aggregation; failed runs receive 0.02 for `surface_thickness`. Larger
stray geometry is also measured by Chamfer and Hausdorff.
