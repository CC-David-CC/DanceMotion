#!/bin/bash
# From the experiment directory, pass an RGB+calibration archive and a fresh output directory.
set -eu
input=$(realpath "$1")
mkdir -p "$2"
dst=$(realpath "$2")
pyenv=$HOME/dancecoach-motion/legacy
runtime=$(dirname "$(dirname "$(realpath "$pyenv/bin/python")")")
bwrap --unshare-all --die-with-parent --new-session --clearenv \
  --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 \
  --ro-bind /etc/ld.so.cache /etc/ld.so.cache --proc /proc --dev /dev --tmpfs /tmp \
  --dev-bind /dev/nvidia0 /dev/nvidia0 --dev-bind /dev/nvidiactl /dev/nvidiactl \
  --dev-bind /dev/nvidia-uvm /dev/nvidia-uvm --ro-bind /sys /sys \
  --ro-bind "$runtime" /runtime --ro-bind "$pyenv/lib/python3.12/site-packages" /packages \
  --ro-bind ../fit.py /code/fit.py --ro-bind ../heatmap.py /code/heatmap.py \
  --ro-bind ../score.py /code/score.py --ro-bind arm_fusion.py /code/runner/arm_fusion.py \
  --ro-bind recover_capture.py /code/runner/recover_capture.py --ro-bind "$input" /input.npz \
  --ro-bind "${3:-weights}" /weights --bind "$dst" /out --setenv PYTHONPATH /packages --setenv HOME /tmp \
  --setenv OPENBLAS_NUM_THREADS 1 --setenv OMP_NUM_THREADS 4 \
  /runtime/bin/python /code/runner/recover_capture.py /input.npz /weights /out/recovered.npz
(cd "$dst" && sha256sum recovered.npz > SHA256SUMS)
