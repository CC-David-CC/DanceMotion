#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
trial=$(realpath "$here"/../../../motiongpt/standing-set/overhead-transfer/head-relative-0.9/standing-controller-*)
destination=$here
if [[ ${2:-} == --larger ]]; then
    trial=$(realpath "$here"/../../../motiongpt/standing-set/overhead-transfer/head-relative-1.1/standing-controller-*)
    destination="$here/larger"
    mkdir -p "$destination"
fi
if [[ ${2:-} == --bank-one ]]; then
    trial=$(realpath "$here"/../../../motiongpt/standing-set/overhead-transfer/archive/a346d6*/0.9/adjusted/standing-controller-*)
    destination="$here/bank-one"
    mkdir -p "$destination"
fi
if [[ ${2:-} == --right-control ]]; then
    trial=$(realpath "$here"/../../../motiongpt/standing-set/overhead-transfer/archive/0798fc*/1.1/adjusted/standing-controller-*)
    destination="$here/right-control"
    mkdir -p "$destination"
fi
staging=$(mktemp -d)
trap 'rm -rf "$staging"' EXIT
modes=(baseline added-low)
script=predict.py
manifest=frozen.sha256
if [[ ${1:-} == --local ]]; then
    modes=(local-patches)
    script=localize.py
    manifest=local-frozen.sha256
fi
if [[ ${1:-} == --elbow ]]; then
    modes=(elbow-patches elbow-rotated)
    script=localize.py
    manifest=elbow-frozen.sha256
fi
extra_mounts=()
files=()
if [[ ${1:-} == --chain ]]; then
    modes=(arm-chain)
    script=arm_chain.py
    manifest=chain-frozen.sha256
    extra_mounts=(--ro-bind "$here/localize.py" /localize.py)
    files+=(localize.py)
    if [[ $destination != "$here" ]]; then ln -sf ../localize.py "$destination/localize.py"; fi
fi
for view in front low-side; do
    mkdir "$staging/$view"
    cp "$trial/blender-views/$view/"*.png "$staging/$view/"
    for mode in "${modes[@]}"; do
        files+=("$mode-$view.npy")
        bwrap --unshare-all --die-with-parent --clearenv --setenv OPENBLAS_NUM_THREADS 1 --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 --ro-bind /etc/ld.so.cache /etc/ld.so.cache --ro-bind /etc/alternatives /etc/alternatives --dev /dev --proc /proc --tmpfs /tmp "${extra_mounts[@]}" --ro-bind "$here/$script" /predict.py --ro-bind "$here/$mode.npz" /weights.npz --ro-bind "$staging/$view" /rgb /usr/bin/python3 -B /predict.py /weights.npz /rgb >"$staging/$mode-$view.npy"
    done
done
mv "$staging"/*.npy "$destination/"
if [[ $destination != "$here" ]]; then
    for mode in "${modes[@]}"; do ln -sf "../$mode.npz" "$destination/$mode.npz"; done
    ln -sf "../$script" "$destination/$script"
fi
for mode in "${modes[@]}"; do files+=("$mode.npz"); done
(cd "$destination" && sha256sum "${files[@]}" "$script" > "$manifest")
