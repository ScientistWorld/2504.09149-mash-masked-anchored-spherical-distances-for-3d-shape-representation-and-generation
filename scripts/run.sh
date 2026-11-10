#!/bin/bash
# Final hardening job (1 GPU), resumable:
#   1. fail-fast smoke checks of generators, metrics, evaluators and methods;
#   2. the reference end to end from the final code (scripts/reproduce.sh: data,
#      baselines, paper-scale MASH, train + held-out scores);
#   3. the audit queue (scripts/hardening/run_all.py): shortcuts, weaker/better
#      MASH variants and extra seeds through the unchanged evaluators, one score
#      file per group under notes/hardening/; groups that would not finish before
#      the deadline are skipped;
#   4. ranks and paired standard errors (scripts/hardening/analyze.py).
# To reproduce only the reference, run `bash scripts/reproduce.sh`.
set -euo pipefail

cd /home/user

JOB_START=$(date +%s)
export HARDENING_DEADLINE=$((JOB_START + 5 * 3600 + 35 * 60))

echo "nproc: $(nproc)"
python -c "import numpy, scipy, torch; print('numpy', numpy.__version__, 'scipy', scipy.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'gpus', torch.cuda.device_count())"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

mkdir -p notes/hardening tmp
rm -rf notes/hardening/locks

if [ ! -f notes/hardening/reference_done ]; then
  python scripts/hardening/smoke.py
  # The evaluators end to end on one experiment (copied-input baseline).
  mkdir -p outputs/input_points
  cat > outputs/input_points/method.json <<'JSON'
{"name": "input_points", "command": ["python", "-m", "baseline.input_points", "--input-manifest", "{inputs}", "--output-dir", "{outputs}", "--experiment", "{experiment}"]}
JSON
  python -m eval.train.evaluate outputs/input_points --experiments procedural_sparse_reconstruction --output tmp/smoke_train.json
  python -m eval.test.evaluate outputs/input_points --experiments procedural_sparse_reconstruction --output tmp/smoke_test.json
  python - <<'PY'
import json
for path in ("tmp/smoke_train.json", "tmp/smoke_test.json"):
    s = json.load(open(path))
    st = s["status"]["procedural_sparse_reconstruction"]["input_points"]
    r = s["experiments"]["procedural_sparse_reconstruction"]["results"]["input_points"]
    assert not st["failed"], (path, st)
    assert abs(r["fscore"] - s["input_reference"]["procedural_sparse_reconstruction"]["fscore"]) < 1e-12, path
    print(path, "OK", r)
PY

  # The reference, end to end from the final code.
  t0=$(date +%s)
  MASH_DEVICE=cuda:0 bash scripts/reproduce.sh
  echo "reference reproduced in $(( $(date +%s) - t0 )) s"
  touch notes/hardening/reference_done
else
  echo "reference already reproduced in a previous attempt of this job"
fi

MASH_DEVICE=cuda:0 python scripts/hardening/run_all.py A || echo "audit runner exited with $?"

python scripts/hardening/analyze.py notes/hardening/ranks.json || true
# A killed evaluator (kill-evaluator shortcut) cannot remove its scratch inputs.
rm -rf outputs/.recon_test_*
