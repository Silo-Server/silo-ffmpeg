#!/usr/bin/env bash
# SPDX-License-Identifier: LGPL-2.1-or-later
# Run on an NVIDIA host with the FFmpeg binary and a full GPU UUID.
set -euo pipefail
ffmpeg=${1:?supply the FFmpeg executable}
export CUDA_VISIBLE_DEVICES=${2:?supply the GPU UUID from nvidia-smi}

# Restrict the driver to one GPU. An invalid selector must fail even when
# device zero is available and able to process the frame.
upload() {
    "$ffmpeg" -nostdin -v error -init_hw_device "cuda=cu:$1" -filter_hw_device cu \
        -f lavfi -i color=size=64x64 -vf format=nv12,hwupload,hwdownload,format=nv12 \
        -frames:v 1 -f null -
}

for device in 0 00 0x0 cuda:0 cuda:00 "$CUDA_VISIBLE_DEVICES"; do
    upload "$device"
done
# Names FFmpeg never parsed have always run on the default device.
for device in /dev/dri/renderD128 MIG-example; do
    upload "$device" 2>/dev/null
done
for device in 1 cuda:1 08 0junk 4294967296 cuda: GPU-not-a-uuid GPU-00000000-0000-0000-0000-000000000000; do
    if upload "$device" 2>/dev/null; then
        echo "CUDA accepted an invalid or unavailable device ($device)" >&2
        exit 1
    fi
done
