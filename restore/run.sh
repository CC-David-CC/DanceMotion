#!/usr/bin/env bash
set -euo pipefail
source_dir=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
cd "$work"
archive=llm-49:dancecoach-motion/release-audits/coverage-v1-world-joints/raise-pair-observer/release-motion-ridge
for f in weights.npz b-predicted.npy; do scp "$archive/$f" .; done
scp llm-60:dancecoach-planted-capture/dancecoach/dataset/planted-capture/held-out-raise-left/training.npz .
cp "$source_dir/verify.py" .
sha256sum -c "$source_dir/SHA256SUMS"
echo '10543e3a768bd726d888e2422ffbadbd2f6df3af7a37e5e9cb03dd6ee4cf9229  training.npz' | sha256sum -c -
uv venv --python 3.14 env
uv pip install --python env/bin/python numpy==2.5.5
env/bin/python verify.py training.npz
