#!/bin/bash
# Run on llm-60 from the prepared experiment directory.
set -eu
pyenv=$HOME/dancecoach-motion/legacy
runtime=$(realpath "$pyenv/bin/python")
runtime=$(dirname "$(dirname "$runtime")")
mkdir -p frozen
for file in blind/*.npz; do
    group=$(basename "$file" .npz)
    dst="$PWD/frozen/$group"
    mkdir -p "$dst"
    ln -snf /weights/model-2.pt "$dst/model-2.pt"
    ln -snf /weights/model-4.pt "$dst/model-4.pt"
    bwrap --unshare-all --die-with-parent --new-session --clearenv \
      --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 \
      --ro-bind /etc/ld.so.cache /etc/ld.so.cache --proc /proc --dev /dev --tmpfs /tmp \
      --ro-bind "$runtime" /runtime --ro-bind "$pyenv/lib/python3.12/site-packages" /packages \
      --ro-bind "$PWD/../fit.py" /fit.py --ro-bind "$PWD/$file" /rgb.npz \
      --ro-bind "$PWD/weights" /weights --bind "$dst" /out \
      --setenv PYTHONPATH /packages --setenv HOME /tmp --setenv OMP_NUM_THREADS 4 \
      /runtime/bin/python /fit.py predict /rgb.npz /out
done
sha256sum frozen/*/*.npy > frozen/SHA256SUMS
