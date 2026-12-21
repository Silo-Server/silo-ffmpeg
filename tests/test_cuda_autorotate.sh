#!/usr/bin/env bash
# SPDX-License-Identifier: LGPL-2.1-or-later
# Run on a CUDA device that decodes AVC High 10.
set -euo pipefail
ffmpeg=${1:?supply the FFmpeg executable}
device=${2:-0}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

# One synthetic 256x144 High 10 IDR with asymmetric color blocks.
# The first 43 bytes hold the SPS and PPS. Insert display orientation
# SEI between these headers and the picture on successive IDRs.
base64 -d >"$tmp/idr" <<'DATA'
AAAAAWduAAymzZQQE7AWoEBAKAAAAwAIAAADAYB4oUywAAAAAWjr48siwAAAAWWIhAA7//73Tr8C
m0WXagOSVwr2yqJO0jr8frU3t+fJ6fF6Tsz4tVDFvHFJoCIEc9LGca5hFuEl8wru2LKJgBB2U8CS
xdfy4Ad1AnwKmp7OcJE7kEBS9g1CqpnD1qDcYB7Os//H9vVfOofdKRN6oFKICER0o4UUBDKPezcv
aHtXifSotRxuHFvyoS/fBFlnzGSlro3HnHg6aWCqQxNMKnflNQwGAJePJvah
DATA
head -c 43 "$tmp/idr" >"$tmp/headers"
tail -c +44 "$tmp/idr" >"$tmp/picture"
{
    cat "$tmp/idr"
    # Rotate by 90, 270 and 180 degrees, mirror each axis, combine
    # each quarter turn with a mirror, then rotate by 45 degrees.
    for flags in 08 18 10 40 20 48 58 04; do
        cat "$tmp/headers"
        printf '\x00\x00\x00\x01\x06\x2f\x03%b\x00\x09\x80' "\\x$flags"
        cat "$tmp/picture"
    done
    # A missing message keeps the preceding rotation. Cancellation
    # on the next picture must restore the original orientation.
    cat "$tmp/idr" "$tmp/headers"
    printf '\x00\x00\x00\x01\x06\x2f\x01\xc0\x80'
    cat "$tmp/picture" "$tmp/idr"
} >"$tmp/changes.h264"

# One synthetic 320x240 8 bit IDR with a 90 degree display orientation.
base64 -d >"$tmp/eight.h264" <<'DATA'
AAAAAWdkAA2s2UFB+w5qBAQCgAAAAwCAAAAZB4oUywAAAAFo6+PLIsAAAAABBi8DCAAJgAAAAAFl
iIQAT/7x3PApmaI2gW/qcVOOscS4Aax/hgAdDPriQK+wj1BdWeo23Qm0DoFVBSeV6fcYsKSXASbq
IlNPik+e9vvfTOrVJQ6aAndsFb8I6KcGmcsiOTwtmmGkRpPPQsvPIX4pxN59qkTuKooQYIylAErP
IEzW+Jvh40f4Ls99FEBntWlQcl7w1RRmNopd6r4w3c69KqB+E0Xyxglfk1gVSMHRfo/q0DmR5BTF
9EZgn7uAiFiYMstHvBc9rDPn6j14FHG/CedPL60HapAoS+1/zMf/udTszTMAFLKeMnGOw3+0HLuI
iJJBEFGw0+tKMSl+hH69dpBTPMJ3QxqmODZrvgfy9Hq0RIcZn8NhKFJ2W3cGkOhfezv/ZkQfhx6T
AI8xhQUYxYblcWAd3rybhLzEv1wizhL/Ys6BxZSG9jUaNBT8MJrfwucLfsE=
DATA
cat "$tmp/changes.h264" "$tmp/eight.h264" >"$tmp/switched.h264"

scale=silo_scale_cuda=w=128:h=96:algo=lanczos:format=nv12,hwdownload,format=nv12
decode() {
    local input=$1 vf=$2
    shift 2
    "$ffmpeg" -v error -nostdin -xerror -init_hw_device "cuda=cu:$device" -filter_hw_device cu \
        "$@" -threads 1 -f h264 -i "$input" -vf "$vf" \
        -noautoscale -fps_mode passthrough -threads 1 -f rawvideo -
}
cuda=(-hwaccel cuda -hwaccel_device cu -hwaccel_output_format cuda)
decode "$tmp/changes.h264" "format=p010le,hwupload,$scale" >"$tmp/cpu"
decode "$tmp/eight.h264" "format=nv12,hwupload,$scale" >>"$tmp/cpu"
decode "$tmp/switched.h264" "$scale" "${cuda[@]}" -silo_autorotate_cuda >"$tmp/gpu"
decode "$tmp/switched.h264" "$scale" "${cuda[@]}" >"$tmp/default"
decode "$tmp/switched.h264" "$scale" "${cuda[@]}" -silo_autorotate_cuda -noautorotate >"$tmp/disabled"
frame_size=$((128 * 96 * 3 / 2))
test "$(wc -c < "$tmp/cpu")" -eq $((13 * frame_size))
cmp "$tmp/cpu" "$tmp/gpu"
cmp "$tmp/default" "$tmp/disabled"

# Check the reset independently. Matching software and hardware
# output alone cannot detect a cancellation ignored by both decoders.
frame() {
    dd if="$tmp/gpu" bs="$frame_size" skip="$1" count=1 status=none
}
cmp <(frame 8) <(frame 9)
cmp <(frame 0) <(frame 10)
cmp <(frame 0) <(frame 11)
if cmp -s <(frame 0) <(frame 8); then
    echo 'The source orientation did not affect the reference' >&2
    exit 1
fi
