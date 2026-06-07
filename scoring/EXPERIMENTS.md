# Experiment Overview

## procedural_reconstruction

This experiment tests whether a 3D reconstruction system can recover clean
surface geometry from sparse and noisy point observations. It includes smooth,
high-genus, and disconnected surfaces so success requires both local fitting and
global coverage, not just returning the observed points. The metrics measure
average reconstruction error, dense-surface coverage, and worst-case geometric
misses.
