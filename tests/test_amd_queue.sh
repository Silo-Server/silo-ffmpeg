#!/usr/bin/env bash
# SPDX-License-Identifier: LGPL-2.1-or-later
# Exercise the Vulkan queue while a Main 10 HEVC input switches PQ to HLG and back.
set -euo pipefail
ffmpeg=$(realpath "${1:?supply the FFmpeg executable}")
device=${2:?supply the VAAPI render node}
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cd "$work"

# Independent sequences at the same dimensions make the decoder replace its
# VAAPI frames context. Remux once so timestamps stay continuous at the cut.
for part in 0 1 2; do
    transfer=16
    if [[ $part == 1 ]]; then transfer=18; fi
    "$ffmpeg" -v error -nostdin -filter_threads 2 -f lavfi -i testsrc2=s=640x360:r=10:d=2.4 \
        -vf "trim=start_frame=$((part * 8)),setpts=PTS-STARTPTS,format=yuv420p10le" -frames:v 8 \
        -c:v libx265 -preset ultrafast -x265-params 'bframes=0:repeat-headers=1:pools=2:frame-threads=1:log-level=error' \
        -bsf:v "hevc_metadata=colour_primaries=9:transfer_characteristics=$transfer:matrix_coefficients=9:video_full_range_flag=0" \
        -f hevc "$part.hevc"
done
cat 0.hevc 1.hevc 2.hevc > changed.hevc
"$ffmpeg" -v error -nostdin -fflags +genpts -r 10 -i changed.hevc -c:v copy -muxdelay 0 -f mpegts changed.ts
# Render each section separately with the original timestamps. Normal EOF
# gives the unqueued renderer all eight frames of each section.
"$ffmpeg" -v error -nostdin -i changed.ts -c:v copy -muxdelay 0 -f segment -segment_time 0.8 \
    -segment_format mpegts -segment_format_options mpegts_copyts=1 part%d.ts

render_changed() {
    local label=$1 enabled=$2
    local filter='libplacebo=1:iw:ih:format=nv12'
    if [[ $enabled == 1 ]]; then filter+=':silo_amd_queue=1'; fi
    local graph='scale_vaapi=format=p010,hwmap=derive_device=drm,format=drm_prime'
    graph+=",$filter:colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv:peak_detect=0:dithering=none"
    graph+=',format=vulkan,hwmap=derive_device=vaapi,format=vaapi,hwdownload,format=nv12'
    "$ffmpeg" -nostdin -hide_banner -v verbose -filter_threads 1 -init_hw_device "drm=dr:$device" \
        -init_hw_device vaapi=hw@dr -init_hw_device vulkan=vk@dr -filter_hw_device vk \
        -threads:v 1 -hwaccel vaapi -hwaccel_output_format vaapi -copyts -i "${3:-changed.ts}" \
        -map 0:v:0 -an -sn -dn -vf "$graph" -fps_mode passthrough -enc_time_base:v filter \
        -threads:v 1 -c:v rawvideo -f framehash "$label.hash" 2>"$label.log" || { cat "$label.log" >&2; exit 1; }
}

# Exclude the first encode from the comparison on a cold driver.
render_changed warmup 0
for part in 0 1 2; do
    render_changed "part$part" 0 "part$part.ts"
    grep '^0,' "part$part.hash" >> expected
done
render_changed queued 1
test "$(grep -c 'AMD DRM render queue depth 1' queued.log)" -eq 1
test "$(grep -c 'Keeping queued VAAPI graph at pts' queued.log)" -eq 2
grep -q '^#tb 0: 1/90000$' queued.hash
grep '^0,' queued.hash > actual
awk -F, '$2 != (NR-1)*9000 || $3 != $2 || $4 != 9000 { exit 1 } END { if (NR != 24) exit 1 }' actual
cmp expected actual
echo 'All 24 queued frames match the separate renders across both transfer changes.'

# A repeated or reset timestamp cannot share libplacebo's output queue.
# Preserve the normal graph change when the new pool restarts the clock.
for offset in 0 0.7; do
    "$ffmpeg" -v error -nostdin -i part1.ts -map 0:v -c:v copy -muxdelay 0 \
        -output_ts_offset "$offset" -f mpegts "again$offset.ts"
    cat part0.ts "again$offset.ts" > "cut$offset.ts"
    render_changed "reset$offset" 1 "cut$offset.ts"
    grep -q 'Reconfiguring filter graph' "reset$offset.log"
    if grep -q 'Keeping queued VAAPI graph' "reset$offset.log"; then exit 1; fi
done
