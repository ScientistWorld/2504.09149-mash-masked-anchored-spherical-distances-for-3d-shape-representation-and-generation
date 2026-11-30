# Research Direction

## Research Problem

Reconstruct complete, accurate 3D surfaces from unoriented, noisy point
observations of free-form objects with sharp edges, thin parts, holes and
several components. The open questions are fidelity at a fine tolerance, robustness to
input noise larger than that tolerance, filling the gaps of sparse
observations, coverage of poorly observed regions under strongly non-uniform
sampling, and returning surface only where the object actually is (no stray
patches).

## Approach Scope

Any reconstruction method that works per shape from its input points: compact
patch or primitive representations, implicit fields, optimization schemes,
initialization and placement strategies, regularization, denoising, outlier
removal, adaptive sampling, learned priors trained on the visible train split,
or hybrids. Methods are compared on all four conditions at once: a change that
helps one condition but hurts the others is ranked accordingly.

## Out of Bounds

- Reading the clean targets or anything under `eval/` at run time
- Retrieval from external shape databases or from the benchmark generator
- Hard-coding or fitting the generator's primitive vocabulary or parameters
- Thickening or jittering the output to exploit the distance threshold
- Reporting results on changed input sizes, noise levels or test sets as
  improvements on the packaged experiments
