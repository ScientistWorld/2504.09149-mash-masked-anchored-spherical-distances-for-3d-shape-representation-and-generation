# Evaluation

## Metrics

Surface reconstruction is evaluated by comparing reconstructed meshes or sampled surfaces to ground-truth ShapeNet-V2 shapes. The paper reports:

- `L1-CD`: L1 Chamfer Distance, multiplied by 1000 in the reported table; lower is better.
- `L2-CD`: L2 Chamfer Distance; lower is better.
- `FScore`: surface F-score; higher is better.
- `DH`: Hausdorff-style distance reported by the paper; lower is better.
- `Scos`: normal cosine similarity; higher is better.
- `NIC`: mean unoriented normal angle in degrees; lower is better.

Category-conditioned generation is evaluated against real ShapeNet-V2 shapes using distributional quality metrics computed from 200 generated shapes and randomly selected real shapes per category:

- `R-KID` and `R-FID`: Kernel Inception Distance and Fréchet Inception Distance computed from rendered views; lower is better.
- `P-KID` and `P-FID`: KID and FID computed from point-based shape features; lower is better.

Image-conditioned generation uses the same distributional metrics plus:

- `L1-CD`: geometric Chamfer Distance to the target object; lower is better.
- `ULIP-I`: image-shape semantic alignment score; higher is better.

## Baselines and Targets

For surface reconstruction on ShapeNet-V2 with 8,192 input points, the reported reconstruction baselines are Screened Poisson Reconstruction (`SPR`), Parametric Gauss Reconstruction (`PGR`), Convolutional Occupancy Networks (`CONet`), ARO-Net (`ARO`), and the paper's mesh extraction variant `M+M`. The proposed method reports `L1-CD` 4.944, `L2-CD` 2.268, `FScore` 0.998, `DH` 0.013, `Scos` 0.984, and `NIC` 13.346.

For category-conditioned generation on ShapeNet-V2, the reported baselines are `LN3Diff` and `3DShape2VecSet`. The proposed method reports `R-KID` 0.136, `R-FID` 163.473, `P-KID` 0.093, and `P-FID` 30.344.

For image-conditioned generation on Objaverse-82K, the reported baselines are `InstantMesh`, `Make-a-Shape`, and `Hunyuan3D-1`. The proposed method reports `L1-CD` 9.555, `R-KID` 0.018, `R-FID` 156.141, `P-KID` 0.005, `P-FID` 25.074, and `ULIP-I` 7.530.

## Evaluation Protocol

Reconstruction should use the ShapeNet-V2 benchmark with 8,192 unoriented input points per object by default, compare generated/reconstructed surfaces against the ground-truth shapes, and report the same metrics and scaling as the paper. Methods should be evaluated under the same input-point budget and without using ground-truth normals unless a baseline explicitly requires them and is labeled accordingly.

Category-conditioned generation should train or sample category-conditioned 3D objects on ShapeNet-V2 and compare generated shapes with real shapes from the same category. The paper computes distributional metrics using 200 generated shapes and randomly selected ShapeNet-V2 shapes for each category.

Image-conditioned generation should use 100 randomly selected Objaverse objects, render one random-view image per object as input, generate one 3D shape per input, normalize and align generated and target shapes consistently, and evaluate geometry, distributional quality, and image-shape alignment.

## Evaluation In This Gym

Four conditions use procedural solids at unit-sphere scale: 8192 points with
Gaussian sigma 0.002 times the bounding-box diagonal; 8192 points with sigma
0.005 times the diagonal; 1024 lightly noisy points; and 8192 lightly noisy
points with a roughly 30x density gradient. There are 24 visible train shapes
per condition and 40 independent unseen test shapes per condition (80 in the
high-noise condition, whose per-shape results vary most). Input normals and clean
surfaces are not supplied to the method.

Register `outputs/<run>/method.json` with a command list using `{inputs}`,
`{outputs}`, `{experiment}` placeholders. The input manifest lists case IDs
and paths to noisy (N,3) float32 arrays. Write a finite numeric (P,3) array to
`{outputs}/<id>.npy` for every case, with 1..500000 rows and at most 1% exact
repeated rows. Arbitrary reconstruction procedures may use this interface.
Both evaluation scripts run with no arguments and score all registered
methods. Numbers appear under `experiments.<experiment>.results.<method>` in
`scoring/scores_train.json` and `scoring/scores_test.json` respectively.

The evaluator reduces both surfaces to 0.0025-voxel representatives and at
most 50000 samples by deterministic farthest-point sampling, starting from
the lexicographically first point. It recomputes mean two-way distance and
squared distance, precision/recall/F-score at 0.01, and symmetric worst
distance; per-point distances are clipped at 0.2 (twenty tolerances). It
estimates normals on both point sets by 24-neighbor PCA and
reports symmetric absolute normal cosine, prediction-to-target unoriented
normal angle (degrees), and RMS normal displacement from the clean surface
(`surface_thickness`). These measure fidelity as well as coverage: a thick
cloud may catch more true points but adds normal displacement and orientation
error. No submitted metric, success flag, baseline or threshold is trusted.

Any failed command, missing/invalid case, or mean F-score below returning
input points unchanged fails the whole run. Worst values are written for all
metrics of all four experiments: distance and worst distance 0.2, squared
distance 0.04, angle 90, thickness 0.02, and cosine/F-score/precision/recall 0. Entries are prefilled before execution
and saved incrementally. No metric or stopping rule uses wall-clock time.

Hidden targets and their generator live only in `eval/test/`. Method
subprocesses cannot read that tree, scoring files, audit notes or Git history;
only observations are given at runtime. Test reconstruction is per unseen
instance and never retrains a learned model. Methods and metric thresholds are
the same on train and test. Normal estimates and FPS here operate on point
samples rather than the paper's extracted meshes; published results are kept
separately under `_paper_reported` and are not scored reproduction targets.

Each metric improvement is taken in its better direction, divided by its
population standard deviation across all ranked attempts, and multiplied by
the absolute coefficient and experiment weight in `scoring/reference.json`.
`scripts/rank.py` provides this calculation and paired standard errors; no
method class or shortcut is excluded from the normalization population.

Normal displacements are capped at 0.02 (twice the distance tolerance) before
RMS aggregation; failed runs receive 0.02 for `surface_thickness`. Larger
stray geometry is also measured by Chamfer and Hausdorff.
