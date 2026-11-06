# MASH: Masked Anchored SpHerical Distances for 3D Shape Representation and Generation

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2504.09149"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2504.09149-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2504.09149](https://arxiv.org/abs/2504.09149) |
|:---|:---|
| **Domain** | Computer Graphics / 3D Shape Representation and Generation |
| **TL;DR** | MASH represents 3D shapes as compact sets of masked anchored spherical distance patches, enabling accurate reconstruction and direct generative modeling. |

## Summary

The paper proposes a 3D shape representation designed to bridge explicit local surface patches and continuous implicit geometry. It fits a set of anchored spherical distance functions to an input shape using differentiable optimization, then uses the resulting parameter sets for reconstruction and generation. On ShapeNet-V2, the method improves most reported surface reconstruction metrics over point-cloud reconstruction baselines. It also reports better category-conditioned and image-conditioned 3D generation metrics than selected recent generation systems.

## Problem

The paper addresses how to represent 3D object geometry in a form that is accurate enough for surface reconstruction, compact enough for learning, and usable across generation tasks. A successful solution should convert sparse or unstructured 3D observations, such as unoriented point clouds, into a continuous object representation that can recover detailed surfaces with arbitrary topology. The same representation should also support direct generative modeling under category or image conditioning.

## The paper's method

The paper introduces Masked Anchored SpHerical Distances (MASH), a compact multi-view parametric representation for 3D shapes. A shape is represented as a set of local surface patches observed from anchors in 3D space. Each patch stores a masked spherical distance function, allowing the representation to combine local explicit patch support with continuous implicit geometry.

## Key results of the paper

- ShapeNet-V2 reconstruction with 8,192 input points: `L1-CD` 4.944, `L2-CD` 2.268, `FScore` 0.998, and `Scos` 0.984.
- ShapeNet-V2 category-conditioned generation: `R-FID` 163.473 and `P-FID` 30.344, better than the reported LN3Diff and 3DShape2VecSet baselines.
- Objaverse image-conditioned generation: `L1-CD` 9.555, `P-FID` 25.074, and `ULIP-I` 7.530, best among the reported methods in the table.

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.6-sol-xhigh` | +92.8 |
| `gpt-5.5-xhigh` | +76.5 |
| `gpt-5.6-luna-xhigh` | -89.0 |
| `gpt-5.6-terra-xhigh` | -191.2 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2504.09149 --mode innovate --agent claude-code
sw evaluate 2504.09149
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

