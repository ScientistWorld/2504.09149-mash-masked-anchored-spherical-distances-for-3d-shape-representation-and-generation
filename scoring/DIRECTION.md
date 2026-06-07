# Research Direction

## Research Problem

The benchmark studies compact 3D surface reconstruction from sparse, noisy,
unoriented point observations. The relevant question is whether a learned or
optimized implicit/patch representation can recover complete surface geometry
with good coverage and low geometric error from limited observations.

## Core Contribution

The paper's contribution is a compact local surface representation for 3D
shape reconstruction and generation. Follow-up work should improve that same
family of local geometric representations and their fitting procedure, rather
than switching to a wholly different source of shape information.

## Approach Scope

Scientist agents may improve anchor placement, local surface parameterization,
masking, regularization, optimization schedules, initialization, sampling, or
post-processing as long as the method remains a compact local 3D surface
representation fitted from the provided point observations.

## Out of Bounds

- Replacing reconstruction with retrieval from an external shape database
- Training or fitting with the clean target point clouds
- Using image, text, category, or mesh supervision not present in the benchmark
- Reporting larger-data or richer-input runs as improvements on the fixed
  `procedural_reconstruction` or `procedural_sparse_noisy_reconstruction`
  experiments
