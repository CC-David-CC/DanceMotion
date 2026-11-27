#!/bin/bash
# Run on llm-60 from the prepared experiment directory.
set -eu
pyenv=$HOME/dancecoach-motion/legacy
runtime=$(realpath "$pyenv/bin/python")
runtime=$(dirname "$(dirname "$runtime")")
mkdir -p heatmaps
for file in blind/*.npz; do
    group=$(basename "$file" .npz)
    dst="$PWD/heatmaps/$group"
    mkdir -p "$dst"
    bwrap --unshare-all --die-with-parent --new-session --clearenv \
      --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 \
      --ro-bind /etc/ld.so.cache /etc/ld.so.cache --proc /proc --dev /dev --dev-bind /dev/nvidia0 /dev/nvidia0 --dev-bind /dev/nvidiactl /dev/nvidiactl --dev-bind /dev/nvidia-uvm /dev/nvidia-uvm --ro-bind /sys /sys --tmpfs /tmp \
      --ro-bind "$runtime" /runtime --ro-bind "$pyenv/lib/python3.12/site-packages" /packages \
      --ro-bind "$PWD/../heatmap.py" /heatmap.py --ro-bind "$PWD/$file" /rgb.npz \
      --ro-bind "$PWD/weights" /weights --bind "$dst" /out \
      --setenv PYTHONPATH /packages --setenv HOME /tmp --setenv OMP_NUM_THREADS 4 \
      /runtime/bin/python /heatmap.py infer /weights/heatmap.pt /rgb.npz /out/pixels.npy
done
sha256sum heatmaps/*/*.npy > heatmaps/SHA256SUMS
