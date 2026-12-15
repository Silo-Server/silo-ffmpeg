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

"$ffmpeg" -v error -f lavfi -i testsrc2=size=128x96:rate=24:duration=1 \
    -c:v libx265 -x265-params 'log-level=error:pools=none:frame-threads=1:bframes=4:b-adapt=0' "$tmp/bframes.mp4"
"$decoder_test" "$tmp/source.mp4" "$tmp/bframes.mp4"
