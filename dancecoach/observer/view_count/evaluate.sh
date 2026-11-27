#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
capture=$(realpath "${1:?supply the verified held-out capture directory}")
cd "$here"
uv run --offline --with numpy --with pillow python pack.py "$capture" held-out.npz
uv run --offline --with numpy python - <<'PY'
import numpy as np
with np.load("held-out.npz") as test:
    rgb = test["rgb"]
    np.savez_compressed("held-out-rgb.npz", rgb=rgb, group=test["group"], layout=rgb.shape[:3])
PY
rsync -a fit.py held-out-rgb.npz llm-60:dancecoach-motion/view-count/
ssh llm-60 'cd dancecoach-motion/view-count && ../legacy/bin/python fit.py predict held-out-rgb.npz weights'
rsync -a llm-60:dancecoach-motion/view-count/weights/ weights/
uv run --offline --with numpy python score.py .
