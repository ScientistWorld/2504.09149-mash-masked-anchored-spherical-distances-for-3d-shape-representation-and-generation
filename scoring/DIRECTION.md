# Research Direction

## Research Problem

The benchmark studies compact 3D surface reconstruction from sparse, noisy,
unoriented point observations. The relevant question is whether a learned or
optimized implicit/patch representation can recover complete surface geometry
with good coverage and low geometric error from limited observations.

## Approach Scope

Scientist agents may improve compact 3D surface representations and fitting
procedures that operate from the provided point observations. Acceptable work
includes changes to representation design, initialization, regularization,
optimization, sampling, or output cleanup, as long as the method does not use
additional supervision or external shape sources.

## Out of Bounds

- Replacing reconstruction with retrieval from an external shape database
- Training or fitting with the clean target point clouds
- Using image, text, category, or mesh supervision not present in the benchmark
- Reporting larger-data or richer-input runs as improvements on the fixed
  `procedural_reconstruction` or `procedural_sparse_noisy_reconstruction`
  experiments
