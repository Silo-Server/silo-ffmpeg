#!/usr/bin/env bash
# SPDX-License-Identifier: LGPL-2.1-or-later
# Compare the writable VAAPI mapping with the stock CPU blend on Intel.
set -euo pipefail
ffmpeg=$(realpath "${1:?supply the FFmpeg executable}")
device=${2:?supply the VAAPI render node}
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cd "$work"
cat > cue.ass <<'ASS'
[Script Info]
ScriptType: v4.00+
PlayResX: 854
PlayResY: 480
YCbCr Matrix: TV.709
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,DejaVu Sans,44,&H0012AAFF,&H0000FFFF,&H00000000,&H60000000,0,0,0,0,100,100,0,0,1,2,1,7,0,0,0,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:00.25,0:00:02.00,Default,,0,0,0,,{\move(-11,3,815,461)\p1}m 0 0 l 85 0 85 51 0 51
Dialogue: 1,0:00:00.75,0:00:01.75,Default,,0,0,0,,{\pos(307,155)\kf80}Caption
Dialogue: 0,0:00:02.00,0:00:02.50,Default,,0,0,0,,{\pos(0,0)\1a&H80&\p1}m 0 0 l 854 0 854 480 0 480
ASS
input="format=p010le,hwupload,setparams=range=tv:color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc,hwmap=derive_device=opencl:mode=read,silo_tonemap_opencl=tonemap=bt2390:format=nv12:p=bt709:t=bt709:m=bt709:r=tv:apply_dovi=0:w=854:h=480"
download="reverse=1:extra_hw_frames=16,format=vaapi,hwdownload,format=nv12"
render_cues() {
    "$ffmpeg" -nostdin -v error -init_hw_device "vaapi=va:$device" \
        -init_hw_device opencl=ocl@va -filter_hw_device va \
        -f lavfi -i testsrc2=s=1280x720:r=24:d=3 -vf "$input,$1" \
        -c:v rawvideo -pix_fmt nv12 -threads:v 1 -f rawvideo "$2"
}
render_cues "hwmap=derive_device=vaapi:mode=write:$download,subtitles=cue.ass" reference.nv12
render_cues "silo_subtitles_opencl=cue.ass,hwmap=derive_device=vaapi:mode=read+write:$download" actual.nv12
test "$(wc -c < reference.nv12)" -eq $((854 * 480 * 3 * 72 / 2))
cmp reference.nv12 actual.nv12

# A new map descriptor can be writable even when its VAAPI input is shared.
# Reject an arbitrary mapped source before it can change the original.
input="format=nv12,hwupload,hwmap=derive_device=opencl:mode=read+write"
if render_cues "silo_subtitles_opencl=cue.ass,hwdownload,format=nv12" invalid.nv12 2>invalid.log; then
    echo "The compositor accepted a mapped input without a fresh tone map." >&2
    exit 1
fi
grep -q 'Expected fresh silo_tonemap_opencl output' invalid.log
