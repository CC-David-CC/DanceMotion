#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p predictions
pyenv=$HOME/dancecoach-motion/legacy
runtime=$(dirname "$(dirname "$(realpath "$pyenv/bin/python")")")
bwrap --unshare-all --die-with-parent --new-session --clearenv \
  --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 \
  --ro-bind /etc/ld.so.cache /etc/ld.so.cache --proc /proc --dev /dev --tmpfs /tmp \
  --dev-bind /dev/nvidia0 /dev/nvidia0 --dev-bind /dev/nvidiactl /dev/nvidiactl \
  --dev-bind /dev/nvidia-uvm /dev/nvidia-uvm --ro-bind /sys /sys \
  --ro-bind "$runtime" /runtime --ro-bind "$pyenv/lib/python3.12/site-packages" /packages \
  --ro-bind refine.py /refine.py --ro-bind development.npz /input/development.npz \
  --ro-bind native.pt /input/native.pt --ro-bind low.pt /input/low.pt --bind predictions /out \
  --setenv PYTHONPATH /packages --setenv HOME /tmp --setenv OMP_NUM_THREADS 2 \
  /runtime/bin/python /refine.py infer /input /out
(cd predictions && sha256sum *.npy > SHA256SUMS)
