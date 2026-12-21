#!/usr/bin/env bash
# SPDX-License-Identifier: LGPL-2.1-or-later
# Run on an NVIDIA host with a build that loads CUDA filters from PTX.
set -euo pipefail
ffmpeg=${1:?supply the FFmpeg executable}
device=${2:-0}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

frame() {
    "$ffmpeg" -nostdin -v error -xerror -init_hw_device "cuda=cu:$device" -filter_hw_device cu \
        -f lavfi -i testsrc2=size=192x108 \
        -vf "format=nv12,hwupload$1,hwdownload,format=nv12" \
        -frames:v 1 -threads 1 -f rawvideo -
}

# A size pin must work even if the driver cannot compile a CUDA kernel.
frame "" >"$tmp/reference"
test "$(wc -c < "$tmp/reference")" -eq $((192 * 108 * 3 / 2))
CUDA_DISABLE_PTX_JIT=1 CUDA_CACHE_DISABLE=1 frame ",scale_cuda=w=192:h=108" >"$tmp/pinned"
cmp "$tmp/reference" "$tmp/pinned"

# Changing size still requires the scaler.
frame ",scale_cuda=w=96:h=54" >"$tmp/resized"
test "$(wc -c < "$tmp/resized")" -eq $((96 * 54 * 3 / 2))

# Bitmap overlays convert NV12 to planar video and back.
frame ",scale_cuda=format=yuv420p,scale_cuda=format=nv12" >"$tmp/overlay"
cmp "$tmp/reference" "$tmp/overlay"

# Force copies through both modules at the same size.
frame ",scale_cuda=interp_algo=bilinear:passthrough=0,scale_cuda=interp_algo=nearest:passthrough=0" >"$tmp/copied"
cmp "$tmp/reference" "$tmp/copied"
