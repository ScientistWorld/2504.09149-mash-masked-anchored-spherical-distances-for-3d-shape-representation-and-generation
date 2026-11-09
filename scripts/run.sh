#!/bin/bash
# Final hardening job (2 GPUs), resumable:
#   1. fail-fast smoke checks of generators, metrics and methods;
#   2. GPU 0: the reference end to end from the final code (scripts/reproduce.sh:
#      data, baselines, paper-scale MASH, train + held-out scores), then audit groups;
#   3. GPU 1: audit groups (seeds, better/weaker MASH variants, shortcuts) from a
#      shared queue (scripts/hardening/run_all.py), saved per group.
# To reproduce only the reference, run `bash scripts/reproduce.sh`.
set -euo pipefail

cd /home/user

python -c "import numpy, scipy, torch; print('numpy', numpy.__version__, 'scipy', scipy.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'gpus', torch.cuda.device_count())"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

python scripts/hardening/smoke.py

mkdir -p notes/hardening logs
rm -rf notes/hardening/locks
NGPU=$(python -c "import torch; print(torch.cuda.device_count())")

if [ "$NGPU" -ge 2 ]; then
  ( MASH_DEVICE=cuda:1 python scripts/hardening/run_all.py B 2>&1 | sed -u 's/^/[B] /' ) &
  WORKER_B=$!
else
  WORKER_B=""
fi

# The reference: skip if a previous (killed) run of this job already finished it.
if [ -f notes/hardening/reference_done ]; then
  echo "reference already reproduced in a previous attempt"
else
  MASH_DEVICE=cuda:0 bash scripts/reproduce.sh
  touch notes/hardening/reference_done
fi

MASH_DEVICE=cuda:0 python scripts/hardening/run_all.py A
if [ -n "$WORKER_B" ]; then
  wait "$WORKER_B" || echo "worker B exited with $?"
fi

python scripts/hardening/analyze.py notes/hardening/ranks.json || true
