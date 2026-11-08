#!/bin/bash
# Register the baselines as runnable methods and score them on the visible
# train split.
#
#   input_points : return the observed sparse/noisy points unchanged
#   disk_splat   : local PCA plane fit + tangent-disk splats per input point
#
# Usage:
#   bash scripts/baseline.sh

set -e

cd /home/user

mkdir -p outputs/input_points outputs/disk_splat
cat > outputs/input_points/method.json <<'JSON'
{
  "name": "input_points",
  "description": "Baseline: the observed input points are returned as the reconstruction.",
  "command": ["python", "-m", "baseline.input_points", "--input-manifest", "{inputs}", "--output-dir", "{outputs}", "--experiment", "{experiment}"]
}
JSON
cat > outputs/disk_splat/method.json <<'JSON'
{
  "name": "disk_splat",
  "description": "Baseline: per-point PCA tangent-plane projection and disk splatting.",
  "command": ["python", "-m", "baseline.disk_splat", "--input-manifest", "{inputs}", "--output-dir", "{outputs}", "--experiment", "{experiment}"]
}
JSON

bash scripts/evaluate_train.sh outputs/input_points outputs/disk_splat
