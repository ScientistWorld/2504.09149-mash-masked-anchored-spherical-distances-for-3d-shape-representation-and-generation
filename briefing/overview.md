# Overview

- **Paper ID:** 2504.09149
- **Title:** MASH: Masked Anchored SpHerical Distances for 3D Shape Representation and Generation
- **Domain:** Computer Graphics / 3D Shape Representation and Generation
- **TL;DR:** MASH represents 3D shapes as compact sets of masked anchored spherical distance patches, enabling accurate reconstruction and direct generative modeling.

## Short Summary

The paper proposes a 3D shape representation designed to bridge explicit local surface patches and continuous implicit geometry. It fits a set of anchored spherical distance functions to an input shape using differentiable optimization, then uses the resulting parameter sets for reconstruction and generation. On ShapeNet-V2, the method improves most reported surface reconstruction metrics over point-cloud reconstruction baselines. It also reports better category-conditioned and image-conditioned 3D generation metrics than selected recent generation systems.

## Key Results

- ShapeNet-V2 reconstruction with 8,192 input points: `L1-CD` 4.944, `L2-CD` 2.268, `FScore` 0.998, and `Scos` 0.984.
- ShapeNet-V2 category-conditioned generation: `R-FID` 163.473 and `P-FID` 30.344, better than the reported LN3Diff and 3DShape2VecSet baselines.
- Objaverse image-conditioned generation: `L1-CD` 9.555, `P-FID` 25.074, and `ULIP-I` 7.530, best among the reported methods in the table.
