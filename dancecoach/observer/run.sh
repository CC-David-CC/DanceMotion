#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
exec bwrap --unshare-all --die-with-parent --clearenv --setenv PATH /usr/bin --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 --ro-bind /etc/alternatives /etc/alternatives --ro-bind /etc/ld.so.cache /etc/ld.so.cache --dev /dev --proc /proc --tmpfs /tmp --ro-bind "$here/observe.py" /observe.py --ro-bind "$(realpath "$1")" /input.mp4 /usr/bin/python3 -B /observe.py
