# Evaluation

## Metrics

Surface reconstruction is evaluated by comparing reconstructed meshes or sampled surfaces to ground-truth ShapeNet-V2 shapes. The paper reports:

- `L1-CD`: L1 Chamfer Distance, multiplied by 1000 in the reported table; lower is better.
- `L2-CD`: L2 Chamfer Distance; lower is better.
- `FScore`: surface F-score; higher is better.
- `DH`: Hausdorff-style distance reported by the paper; lower is better.
- `Scos`: normal cosine similarity; higher is better.
- `NIC`: normal inconsistency count or inconsistency score as reported by the paper; lower is better.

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
