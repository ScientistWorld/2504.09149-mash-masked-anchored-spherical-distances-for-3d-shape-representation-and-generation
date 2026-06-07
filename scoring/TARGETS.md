# Evaluation Targets

## Primary: procedural_reconstruction
Tests whether a method reconstructs clean 3D surfaces from sparse, noisy,
unoriented point samples on deterministic procedural shapes.

- **Primary metric**: `chamfer_l1` (lower is better)
- **Secondary benefit metric**: `chamfer_l2` (lower is better)
- **Coverage constraint**: `fscore` (higher is better)
- **Worst-case constraint**: `hausdorff_max` (lower is better)
- **How to run**: `bash scripts/reproduce.sh`, or run a method that writes
  `outputs/<run>/manifest.json` and then call `bash scripts/evaluate.sh`.
