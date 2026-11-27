#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
scale=${1:?supply 0.9 or 1.1}
trial=$(realpath "$here"/../../../motiongpt/standing-set/overhead-transfer/head-relative-"$scale"/standing-controller-*)
for camera in front low-side; do
    mkdir "$stage/$camera"
    cp "$trial/blender-views/$camera/"*.png "$stage/$camera/"
done
jq '.views|with_entries(.value |= {projection,world_to_camera,resolution})' "$trial/blender-views/calibration-and-joints.json" >"$stage/cameras.json"
dest="$here/stereo-$scale"
mkdir -p "$dest"
bwrap --unshare-all --die-with-parent --clearenv --setenv OPENBLAS_NUM_THREADS 1 --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 --ro-bind /etc/ld.so.cache /etc/ld.so.cache --ro-bind /etc/alternatives /etc/alternatives --dev /dev --proc /proc --tmpfs /tmp --ro-bind "$here/localize.py" /localize.py --ro-bind "$here/stereo_peaks.py" /stereo_peaks.py --ro-bind "$here/local-patches.npz" /weights.npz --ro-bind "$stage" /inputs /usr/bin/python3 -B /stereo_peaks.py /inputs /weights.npz >"$dest/predictions.tmp"
mv "$dest/predictions.tmp" "$dest/predictions.npy"
cp "$stage/cameras.json" "$dest"
(cd "$dest" && sha256sum predictions.npy cameras.json ../stereo_peaks.py ../localize.py ../local-patches.npz > frozen.sha256)
