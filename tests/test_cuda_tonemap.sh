#!/usr/bin/env bash
# SPDX-License-Identifier: LGPL-2.1-or-later
# Compare two Silo FFmpeg builds on the same NVIDIA device.
set -euo pipefail
reference=${1:?supply the reference FFmpeg executable}
candidate=${2:?supply the candidate FFmpeg executable}
device=${3:-0}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

render() {
    local ffmpeg=$1 quality=$2 height=$3
    local tags="setparams=range=tv:color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc"
    local map="silo_tonemap_cuda=tonemap=bt2390:format=nv12:p=bt709:t=bt709:m=bt709:r=tv"
    "$ffmpeg" -nostdin -v error -xerror -init_hw_device "cuda=cu:$device" -filter_hw_device cu \
        -filter_threads 1 -f lavfi -i testsrc2=size=3840x2160:rate=24 \
        -vf "format=p010le,$tags,hwupload,$map:w=-2:h=$height:quality=$quality,hwdownload,format=nv12" \
        -frames:v 2 -threads:v 1 -f rawvideo -
}

# At each quality the first three sizes use 8, 12 and 16 luma taps.
# The fourth reduction needs the generic scaler.
for spec in high:1080 high:900 high:720 high:480 balanced:720 balanced:480 balanced:288 balanced:240; do
    height=${spec#*:}
    # FFmpeg rounds the half width before multiplying by two.
    half_width=$(( (height * 8 + 4) / 9 ))
    width=$((2 * half_width))
    echo "Checking $spec"
    render "$reference" "${spec%:*}" "$height" >"$tmp/reference"
    render "$candidate" "${spec%:*}" "$height" >"$tmp/candidate"
    test "$(wc -c <"$tmp/candidate")" -eq $((width * height * 3))
    cmp "$tmp/reference" "$tmp/candidate"
done
