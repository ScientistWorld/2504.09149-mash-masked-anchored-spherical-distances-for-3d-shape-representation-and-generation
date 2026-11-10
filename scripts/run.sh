#!/bin/bash
# Reproduce the reference end to end (1 GPU, about 1 h 45 min on one A100):
# data, baselines, paper-scale MASH, train scores (scores.json, scores_train.json)
# and held-out test scores (scores_test.json).
#
# The hardening audit (shortcuts, MASH variants, extra seeds, ranks) that was run
# once on top of this is reproduced with:
#   MASH_DEVICE=cuda:0 python scripts/hardening/run_all.py A
#   python scripts/hardening/analyze.py notes/hardening/ranks.json
set -euo pipefail

cd /home/user

python -c "import numpy, scipy, torch; print('numpy', numpy.__version__, 'scipy', scipy.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"
python scripts/hardening/smoke.py
bash scripts/reproduce.sh
