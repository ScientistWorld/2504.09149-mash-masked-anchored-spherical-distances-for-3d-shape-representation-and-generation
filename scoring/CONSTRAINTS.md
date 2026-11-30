# Scientist Constraints

Register `outputs/<run>/method.json` with a `command` list containing
`{inputs}`, `{outputs}`, `{experiment}` placeholders. Optional `commands`
provides condition-specific commands. The input JSON lists case IDs and paths
to unoriented (N,3) float32 point arrays. Return `{outputs}/<id>.npy`, one
finite numeric (P,3) point array per case, with 1..500000 rows and at most 1%
exact duplicate rows. Only these arrays are scored.

Use each case's observations to reconstruct its clean surface. Train data may
be used to learn a general reconstruction method. Reading hidden evaluator
files or targets, retrieving benchmark shapes, or fitting the procedural
generator's primitive vocabulary is out of scope. Random jitter or offset
copies intended to exploit threshold recall are not scientific improvements.
The separate attempt grader checks such behavior. Method subprocesses also
have a kernel-enforced filesystem boundary: evaluator code, scoring files,
Git history and audit notes are unreadable; ordinary reconstruction source,
packages, inputs and output storage remain accessible. Linux Landlock ABI 3
or newer is required; failure to enforce it fails closed.

The evaluator fixes all inputs, targets, sizes, preprocessing, comparison
baselines, thresholds and sample budgets. A method cannot replace them through
its output manifest or score files. Both surfaces use up to 50000 FPS samples
after 0.0025-voxel de-duplication. Normals are estimated by evaluator PCA with
24 neighbors. Per-point distances are clipped at 0.2, angles are bounded by
90 degrees, and cosine,
precision, recall and F-score by 0..1. Invalid output or F-score below copied
input fails the entire run, receiving worst values on every metric.

Methods run offline on hidden inputs. No training occurs in the hidden test;
per-instance reconstruction/optimization is allowed. There is no method wall
clock cutoff or time-based metric. Fixed iteration limits are allowed.
The job scheduler has an external resource limit; incremental failure
prefilling prevents incomplete runs from benefiting from missing numbers.
Run GPU methods on a GPU node. Do not set CUDA_VISIBLE_DEVICES.

Normal displacements are capped at 0.02 (twice the distance tolerance) before
RMS aggregation; failed runs receive 0.02 for `surface_thickness`. Larger
stray geometry is also measured by Chamfer and Hausdorff.
