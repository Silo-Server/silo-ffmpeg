#!/usr/bin/env bash
# SPDX-License-Identifier: LGPL-2.1-or-later
# Compare the visible rectangle with software decode on an NVDEC host.
set -euo pipefail
ffmpeg=${1:?supply the FFmpeg executable}
device=${2:-0}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

for codec in h264 hevc; do
    if [[ $codec == hevc ]]; then
        encode=(-c:v libx265 -pix_fmt yuv420p10le -x265-params pools=none:frame-threads=1:log-level=error)
        fmt=p010le
    else
        encode=(-c:v libx264 -pix_fmt yuv420p)
        fmt=nv12
    fi
    input=$tmp/window.$codec
    "$ffmpeg" -nostdin -v error -f lavfi -i testsrc2=size=640x384:rate=4:duration=1 \
        "${encode[@]}" -threads 1 -bsf:v "${codec}_metadata=crop_left=10:crop_right=6:crop_top=32:crop_bottom=32" "$input"

    for crop in all none; do
        read_args=(-apply_cropping "$crop" -i "$input" -threads 1 -fps_mode passthrough -f rawvideo)
        "$ffmpeg" -nostdin -v error -xerror "${read_args[@]}" -pix_fmt "$fmt" "$tmp/sw-$codec-$crop"
        "$ffmpeg" -nostdin -v error -xerror -hwaccel cuda -hwaccel_device "$device" -hwaccel_output_format cuda \
            "${read_args[@]}" -vf "hwdownload,format=$fmt" "$tmp/hw-$codec-$crop"
        cmp "$tmp/sw-$codec-$crop" "$tmp/hw-$codec-$crop"
    done
    # Four 4:2:0 frames, one or two bytes per sample.
    bytes=1
    if [[ $codec == hevc ]]; then bytes=2; fi
    test "$(wc -c < "$tmp/sw-$codec-all")" -eq $((624 * 320 * 6 * bytes))
    test "$(wc -c < "$tmp/sw-$codec-none")" -eq $((640 * 384 * 6 * bytes))
done

# A 32 x 32 picture triggers software fallback on NVDEC devices that
# require a larger surface. Delayed frames must retain the unaligned
# left crop even after hardware decoding resumes. Keep the changing
# pixel formats out of the encoder.
"$ffmpeg" -nostdin -v error -f lavfi -i testsrc2=size=32x32:rate=4:duration=1 \
    -c:v libx264 -threads 1 -bf 2 -bsf:v h264_metadata=crop_left=10:crop_right=6:crop_top=2:crop_bottom=4 "$tmp/tiny.h264"
cat "$tmp/window.h264" "$tmp/tiny.h264" "$tmp/window.h264" >"$tmp/switch.h264"
"$ffmpeg" -nostdin -hide_banner -v info -threads 1 -hwaccel cuda -hwaccel_device "$device" -hwaccel_output_format cuda \
    -i "$tmp/switch.h264" -threads 1 -i "$tmp/window.h264" \
    -filter_complex '[0:v]showinfo=checksum=0,nullsink;[1:v]null[out]' -map '[out]' -f null - 2>"$tmp/dimensions"
test "$(grep -c ' s:624x320 ' "$tmp/dimensions")" = 8
test "$(grep -c ' s:16x26 ' "$tmp/dimensions")" = 4
