# Experiment Overview

## procedural_reconstruction

This experiment tests whether a 3D reconstruction system can recover clean
surface geometry from sparse and noisy point observations. It includes smooth,
high-genus, and disconnected surfaces so success requires both local fitting and
global coverage, not just returning the observed points. The metrics measure
average reconstruction error, dense-surface coverage, and worst-case geometric
misses.

## procedural_sparse_noisy_reconstruction

This experiment repeats the same reconstruction task with fewer observed points
and more measurement noise. It checks whether a reconstruction system still
recovers the underlying clean surfaces instead of merely preserving sparse noisy
samples. The metrics are identical to the core setting so improvements must
preserve both average accuracy and coverage behavior.
