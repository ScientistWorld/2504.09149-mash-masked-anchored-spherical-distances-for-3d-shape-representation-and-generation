# Paper's Method

## Key Contribution

The paper introduces Masked Anchored SpHerical Distances (MASH), a compact multi-view parametric representation for 3D shapes. A shape is represented as a set of local surface patches observed from anchors in 3D space. Each patch stores a masked spherical distance function, allowing the representation to combine local explicit patch support with continuous implicit geometry.

## Approach

Each MASH anchor is parameterized by:

- An anchor position `p`.
- A rotation-vector view parameter `v`.
- Spherical-harmonic distance coefficients `C`.
- A free-form view mask parameter set `V`.

For an anchor, the local surface distance is represented as a spherical harmonics expansion up to degree `L`. The visible angular region is constrained by a generalized view cone whose boundary angle is a periodic trigonometric function with degree `K`; a sigmoid maps the boundary angle into `[0, pi]`. This mask keeps each spherical-harmonic function local enough to approximate a continuous patch accurately.

To fit a shape, the method optimizes all anchor parameters differentiably from an input mesh or point cloud. It samples rays inside each anchor's current view cone using pre-sampled Fibonacci directions on the unit sphere, evaluates the spherical distance along each ray, applies an anchored inverse transformation to increase representability for locally planar regions, rotates/translates the sampled patch points into world space, and minimizes point-set losses against the input shape.

The optimization uses three loss terms:

- `L_f`: fitting loss from generated patch samples to input points.
- `L_c`: coverage loss from input points to generated patch samples.
- `L_b`: boundary-continuity loss encouraging neighboring patch boundaries to connect.

The paper uses a two-stage optimization. Stage 1 emphasizes fitting and coverage until roughly 80% of the source shape is covered. Stage 2 gradually increases the boundary-continuity weight to improve patch connectivity. The default experiments use `M = 400` anchors, mask degree `K = 3`, spherical-harmonic degree `L = 2`, giving `M * (2K + 1 + (L + 1)^2 + 6) = 8,800` parameters per shape.

For surface reconstruction, the optimized representation is converted to a mesh by sampling points on the patches, estimating normals with patch-level orientation consistency, smoothing/interpolating normals near boundaries, and extracting an iso-surface with marching cubes on octrees.

For generation, the fixed-length unordered set of MASH parameters is used directly as the generated 3D representation. The generative model follows the 3DShape2VecSet-style architecture: category-conditioned generation uses learned category embeddings, while image-conditioned generation extracts image features using a pretrained DINOv2-ViT-B/14 encoder. The paper applies an invertible piecewise linear transform to make the parameter distribution more Gaussian before diffusion-style generation. Because anchors are explicit local patches, subsets of anchors can be fixed during sampling to support completion and blending.

## Main Claims

Primary claims:

- MASH can accurately represent and reconstruct complex 3D surfaces from unoriented point clouds while using a compact parameterization.
- The representation improves surface reconstruction metrics over traditional, learning-free, and learned point-cloud reconstruction baselines on ShapeNet-V2.
- The representation is suitable for direct 3D generative modeling and improves category-conditioned and image-conditioned generation metrics over selected baselines.

Secondary claims:

- The masked local patch formulation preserves thin structures and local geometric details better than competing approaches.
- MASH-based generation converges and samples faster than comparable implicit-representation generation with the same backbone.
- The explicit patch structure enables part-preserving completion and blending by fixing selected anchors during generation.
