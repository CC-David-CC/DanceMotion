#!/usr/bin/env bash
# Run from the native Blender capture checkout after the studio renders.
set -eu
base="$PWD/dancecoach/dataset/coverage-v1/supplement-groups"
for name in amber fern lake; do
    scene="$base/timing-$name"
    test -s "$scene/studio/scene.json"
    prefix="$scene/studio/rgb"
    filter="hstack,pad=iw:ih+28:0:28,drawtext=text='View 1':x=8:y=4:fontsize=16:fontcolor=white,drawtext=text='View 2':x=392:y=4:fontsize=16:fontcolor=white,drawtext=text='%{pts\\:hms}':x=w-tw-8:y=4:fontsize=16:fontcolor=white"
    ffmpeg -v error -y -framerate 50 -i "$prefix/WallLow/%04d.png" -framerate 50 -i "$prefix/MobileB/%04d.png" \
        -filter_complex "$filter" -an -map_metadata -1 -c:v libx264 -crf 18 -pix_fmt yuv420p -movflags +faststart "$scene/review.mp4"
done
