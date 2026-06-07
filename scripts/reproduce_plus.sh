#!/bin/bash
# Additional reduced-scale reconstruction setting for core_claim_plus.
#
# This uses the same MASH method and evaluator as the core benchmark, but
# makes the input point clouds sparser and noisier. By default it writes scores
# to tmp/scoring_plus so exploratory runs do not invalidate the official
# scoring/scores.json before the result is reviewed.

set -e

cd /home/user

PLUS_DATA_DIR="${MASH_PLUS_DATA_DIR:-data/generated/sparse_noisy}"
PLUS_BASELINE_OUT="${MASH_PLUS_BASELINE_OUT:-outputs/input_baseline_sparse_noisy}"
PLUS_METHOD_OUT="${MASH_PLUS_METHOD_OUT:-outputs/mash_sparse_noisy}"
PLUS_SCORING_DIR="${MASH_PLUS_SCORING_DIR:-tmp/scoring_plus}"
PLUS_EXPERIMENT="${MASH_PLUS_EXPERIMENT:-procedural_sparse_noisy_reconstruction}"

python -m data.procedural_shapes \
  --out-dir "$PLUS_DATA_DIR" \
  --shapes ${MASH_PLUS_SHAPES:-sphere torus double_sphere} \
  --n-input "${MASH_PLUS_N_INPUT:-256}" \
  --n-target "${MASH_PLUS_N_TARGET:-4096}" \
  --noise "${MASH_PLUS_NOISE:-0.03}" \
  --seed "${MASH_PLUS_SEED:-987}"

MANIFEST="$PLUS_DATA_DIR/manifest.json"

python -m baseline.input_points --manifest "$MANIFEST" --output-dir "$PLUS_BASELINE_OUT"

python -m method.mash \
  --manifest "$MANIFEST" \
  --output-dir "$PLUS_METHOD_OUT" \
  --anchors "${MASH_PLUS_ANCHORS:-72}" \
  --dirs "${MASH_PLUS_DIRS:-224}" \
  --sample-dirs "${MASH_PLUS_SAMPLE_DIRS:-1280}" \
  --sample-min-weight "${MASH_PLUS_SAMPLE_MIN_WEIGHT:-0.08}" \
  --steps "${MASH_PLUS_STEPS:-520}" \
  --lr "${MASH_PLUS_LR:-0.03}"

bash scripts/evaluate.sh "$PLUS_BASELINE_OUT" "$PLUS_METHOD_OUT" \
  --scoring-dir "$PLUS_SCORING_DIR" \
  --experiment "$PLUS_EXPERIMENT" \
  --fscore-threshold "${MASH_PLUS_FSCORE_THRESHOLD:-0.03}" \
  --chunk-size "${MASH_PLUS_EVAL_CHUNK:-512}"
