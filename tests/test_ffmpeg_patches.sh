#!/usr/bin/env bash
# SPDX-License-Identifier: LGPL-2.1-or-later
# Run against the built tools, using a matching libavcodec for the decoder checks.
set -euo pipefail
ffmpeg="$1"
ffprobe="$2"
decoder_test="$3"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

# Test a partial SIMD block and compare the visible pixels with scalar C.
"$ffmpeg" -v error -f lavfi -i 'testsrc2=size=132x72,format=yuv420p10le' \
    -frames:v 1 -f rawvideo "$tmp/input.yuv"
for fmt in nv12 nv21; do
    args=(-v error -filter_threads 1 -f rawvideo -s 132x72 -pix_fmt yuv420p10le
          -i "$tmp/input.yuv" -vf scale=66:36:flags=bilinear+bitexact
          -pix_fmt "$fmt" -f rawvideo)
    "$ffmpeg" -cpuflags 0 "${args[@]}" "$tmp/$fmt.c"
    "$ffmpeg" "${args[@]}" "$tmp/$fmt.simd"
    test -s "$tmp/$fmt.c"
    cmp "$tmp/$fmt.c" "$tmp/$fmt.simd"
done

# A five second offset in Matroska must survive probing and relative seeks.
"$ffmpeg" -v error -f lavfi -i testsrc2=size=320x180:rate=10:duration=4 \
    -c:v libx264 -g 10 -bf 0 -pix_fmt yuv420p -colorspace bt709 "$tmp/source.mp4"
"$ffmpeg" -v error -itsoffset 5 -i "$tmp/source.mp4" -copyts -c copy "$tmp/offset.mkv"
probe() {
    "$ffprobe" -v error -show_entries "$1" -of default=nw=1:nk=1 "$2"
}
test "$(probe stream=pix_fmt "$tmp/source.mp4")" = yuv420p
test "$(probe stream=color_space "$tmp/source.mp4")" = bt709
test "$(probe format=start_time "$tmp/offset.mkv")" = 5.000000
for ext in mp4 mkv; do
    input="$tmp/source.mp4"
    if [[ $ext == mkv ]]; then input="$tmp/offset.mkv"; fi
    "$ffmpeg" -v error -ss 2.3 -i "$input" -frames:v 1 -f rawvideo "$tmp/$ext.raw"
done
test -s "$tmp/mp4.raw"
cmp "$tmp/mp4.raw" "$tmp/mkv.raw"

# Probing through a late audio start must preserve the first video dimensions.
for size in 320x180 640x360; do
    "$ffmpeg" -v error -f lavfi -i "testsrc2=size=$size:rate=24:duration=1" \
        -c:v libx264 -g 12 -bf 0 -x264-params repeat-headers=1 -f h264 "$tmp/$size.264"
done
cat "$tmp/320x180.264" "$tmp/640x360.264" > "$tmp/change.264"
"$ffmpeg" -v error -framerate 24 -i "$tmp/change.264" -itsoffset 1.5 \
    -f lavfi -i sine=duration=1 -c:a aac -c:v copy -tag:v avc3 "$tmp/change.mp4"
test "$(probe stream=width "$tmp/change.mp4")" = 320

"$ffmpeg" -v error -f lavfi -i testsrc2=size=128x96:rate=24:duration=1 \
    -c:v libx265 -x265-params 'log-level=error:pools=none:frame-threads=1:bframes=4:b-adapt=0' "$tmp/bframes.mp4"
"$decoder_test" "$tmp/source.mp4" "$tmp/bframes.mp4"

# Changing SPS must recreate the software tables in every frame worker.
# Decode each segment separately to obtain the expected sequence of pixels.
for size in 320x192 448x256; do
    "$ffmpeg" -v error -f lavfi -i "testsrc2=size=$size:rate=24:duration=1" \
        -c:v libx265 -x265-params 'log-level=error:pools=none:frame-threads=1' \
        -f hevc "$tmp/$size.hevc"
done
hash_frames() {
    "$ffmpeg" -v error -xerror -threads "$1" -i "$2" -vf scale=320:192 \
        -fps_mode passthrough -threads:v 1 -f framemd5 - | awk -F', ' '/^0,/ {print $NF}'
}
hash_frames 1 "$tmp/320x192.hevc" > "$tmp/small"
hash_frames 1 "$tmp/448x256.hevc" > "$tmp/large"
cat "$tmp/small" "$tmp/large" "$tmp/small" > "$tmp/expected"
cat "$tmp/320x192.hevc" "$tmp/448x256.hevc" "$tmp/320x192.hevc" > "$tmp/resize.hevc"
hash_frames 4 "$tmp/resize.hevc" > "$tmp/actual"
test "$(wc -l < "$tmp/actual")" -eq 72
cmp "$tmp/expected" "$tmp/actual"
