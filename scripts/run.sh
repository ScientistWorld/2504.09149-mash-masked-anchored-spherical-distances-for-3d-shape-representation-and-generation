#!/bin/bash
# Calibration job (temporary; restored to the end-to-end reproduction afterwards).
set -euo pipefail

cd /home/user

python -c "import numpy, scipy, torch; print('numpy', numpy.__version__, 'scipy', scipy.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
nproc || true
python scripts/hardening/smoke.py
python scripts/hardening/calibrate.py
