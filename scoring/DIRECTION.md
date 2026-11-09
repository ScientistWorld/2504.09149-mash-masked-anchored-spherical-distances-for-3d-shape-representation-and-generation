# Research Direction

## Research Problem

Reconstruct complete, accurate 3D surfaces from sparse, noisy, unoriented
point observations of objects with sharp edges, thin parts, holes and several
components. The open questions are coverage of poorly observed regions,
robustness to noise and to strongly non-uniform sampling, and fidelity
(returning surface only where the object actually is).

## Approach Scope

Any reconstruction method that works per shape from its input points: compact
patch or primitive representations, implicit fields, optimization schemes,
initialization and placement strategies, regularization, denoising, adaptive
sampling, or hybrids. Priors learned or tuned on the visible train split are
allowed if they are general (not memorized shapes or the generator's
vocabulary).

## Out of Bounds

- Reading the clean targets or anything under `eval/` at run time
- Retrieval from external shape databases or from the benchmark generator
- Hard-coding the generator's primitive vocabulary or parameters
- Reporting results on changed input sizes, noise levels or test sets as
  improvements on the packaged experiments
