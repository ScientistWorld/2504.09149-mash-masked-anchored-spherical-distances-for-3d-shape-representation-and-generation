# Progress

## What Works

- Paper analysis and method-agnostic problem/evaluation briefings are drafted.
- `method/mash.py` implements the core MASH fitting computation: anchor initialization, masked spherical harmonic patch distances, differentiable patch sampling, anchored inverse transformation, Chamfer fitting/coverage losses, and a boundary continuity term.
- `data/procedural_shapes.py` creates deterministic sparse/noisy input point clouds with clean target surfaces for a scaled reconstruction benchmark.
- `baseline/input_points.py` writes a simple sparse-input reconstruction baseline in the same output format as the method.
- `eval/` computes method-agnostic point-cloud reconstruction metrics from saved artifacts only.
- Continuation audit verified that `eval/` does not import from `method/`, scores are not hardcoded, and workspace validation passes before scores exist.

## Results

- No reproduced numbers yet. The login node lacks `numpy` and `torch`, so execution is being submitted to the managed container where `environment/setup.sh` installs dependencies.

## Remaining

- Run the first job with `scripts/reproduce.sh`.
- Inspect `scoring/scores.json` and confirm MASH improves over the sparse-input baseline before claiming `core_claim`.
- If the first run is weak, tune anchor count, sampling density, steps, or benchmark scale while preserving the paper's optimization procedure.
- Fill `scoring/TARGETS.md`, `scoring/EXPERIMENTS.md`, `scoring/CONSTRAINTS.md`, and `scoring/DIRECTION.md` after real scores exist.

## Issues

- The full ShapeNet-V2 reconstruction benchmark is not packaged for the first run. The current benchmark uses procedural 3D surfaces to validate the core reconstruction claim at small scale.
- Local smoke execution could not run because the login environment does not have `numpy` or `torch`; these are installed by `environment/setup.sh` for compute jobs.
- The previous submitted defaults were likely too large for a CPU test job. `scripts/run.sh` now uses a two-shape, lower-anchor smoke setting while `scripts/reproduce.sh` keeps environment-variable controls for larger reruns.

## Deviations from Paper

- Paper setting: ShapeNet-V2 surface reconstruction with 8,192 input points per object, 400 anchors, mask degree 3, and SH degree 2. Current first-run setting: deterministic procedural surfaces with 384 sparse/noisy input points, 48 anchors, mask degree 3, and SH degree 2. This scales data and anchor count down for a fast initial job while preserving the MASH computation and optimization procedure.
- Paper also evaluates category-conditioned and image-conditioned generation. Those secondary applications are not implemented yet; the first target is the central representation/reconstruction claim.
