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

# Compare scalar, AVX2 (where available) and automatic dispatch. Include
# odd phases, partial blocks and 24, 32 and 40 tap rows.
for width in 88 66 58 44 38 32 22; do
    args=(-v error -filter_threads 2 -f rawvideo -s 132x72 -pix_fmt yuv420p10le
          -i "$tmp/input.yuv")
    vf="silo_scale=w=$width:h=-2:algo=lanczos:format=yuv420p"
    "$ffmpeg" "${args[@]}" -vf "$vf:simd=0" -f rawvideo "$tmp/$width.scalar"
    test -s "$tmp/$width.scalar"
    for simd in 1 -1; do
        "$ffmpeg" "${args[@]}" -vf "$vf:simd=$simd" -f rawvideo "$tmp/$width.$simd"
        cmp "$tmp/$width.scalar" "$tmp/$width.$simd"
    done
done

# At 38 pixels wide the nearest even height is 20, not 22.
test "$(wc -c < "$tmp/38.scalar")" -eq $((38 * 20 * 3 / 2))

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

test "$("$ffprobe" -v error -show_entries program_version=silo_metadata_first -of default=nk=1:nw=1)" = 1
if "$ffprobe" -v error -show_program_version -of json | grep -q silo_metadata_first; then exit 1; fi

test "$("$ffprobe" -v error -show_entries program_version=silo_tail_packet -of default=nk=1:nw=1)" = 1

# An AC3 parser can change its bitrate on a seek. Keep the opening
# stream facts and match every packet from the separate interval probe.
for rate in 192 384; do
    "$ffmpeg" -v error -f lavfi -i sine=sample_rate=48000:duration=6 \
        -ac 2 -c:a ac3 -b:a "${rate}k" "$tmp/$rate.ac3"
done
cat "$tmp/192.ac3" "$tmp/384.ac3" > "$tmp/rates.ac3"
"$ffmpeg" -v error -i "$tmp/rates.ac3" -c copy "$tmp/rates.mkv"
stream=(-show_streams -show_format -show_chapters)
tail=(-read_intervals 7%8 -show_entries "packet=stream_index,pts_time,dts_time,duration_time")
"$ffprobe" -v error -of json "${stream[@]}" "$tmp/rates.mkv" > "$tmp/open.json"
"$ffprobe" -v error -of json "${tail[@]}" "$tmp/rates.mkv" > "$tmp/tail.json"
"$ffprobe" -v error -of json -silo_metadata_first "${tail[@]}" "${stream[@]}" "$tmp/rates.mkv" > "$tmp/both.json"
"$ffprobe" -v error -of json -silo_metadata_first -silo_tail_packet "${tail[@]}" "${stream[@]}" \
    "$tmp/rates.mkv" > "$tmp/sample.json"
python3 - "$tmp" <<'PY'
import json, pathlib, sys
opening, tail, both = (json.loads((pathlib.Path(sys.argv[1]) / (name + '.json')).read_bytes())
                       for name in ('open', 'tail', 'both'))
assert opening['streams'][0]['bit_rate'] == '192000'
assert tail['packets'] and both == {**opening, **tail}
sample = json.loads((pathlib.Path(sys.argv[1]) / 'sample.json').read_bytes())
packets = [p for p in tail['packets'] if 7 <= float(p['pts_time']) < 8]
assert len(packets) > 1 and sample == {**opening, 'packets': packets[:1]}
PY

# A delayed audio track needs more packets after the AVC probe. The IDR
# supplied parameters only, so the following P frames have no reference.
"$ffmpeg" -v error -i "$tmp/source.mp4" -itsoffset 1.28 -f lavfi \
    -i sine=sample_rate=48000:duration=1.5 -c:v copy -c:a aac "$tmp/late.mp4"
"$ffprobe" -v error -show_streams "$tmp/late.mp4" >/dev/null 2>"$tmp/late.log"
if test -s "$tmp/late.log"; then
    cat "$tmp/late.log" >&2
    exit 1
fi

# Opening ordinary AAC LC should not build the 960 sample transforms.
"$ffprobe" -v trace -show_entries stream=codec_name "$tmp/late.mp4" > /dev/null 2> "$tmp/aac.log"
grep -q 'For transform of length 1024, inverse, mdct_float' "$tmp/aac.log"
if grep -q 'For transform of length 960, inverse, mdct_float' "$tmp/aac.log"; then
    echo "AAC LC initialized an unused 960 sample transform" >&2
    exit 1
fi

# FLV can change the AAC config between packets. Keep one decoder open
# through 1024, 960 and SBR frames, then return to the original config.
python3 - "$tmp" <<'PY'
import pathlib, struct, sys

def flv(name, groups):
    out = bytearray(b'FLV\x01\x04\x00\x00\x00\x09\0\0\0\0')
    def tag(time, payload):
        out.extend(b'\x08' + len(payload).to_bytes(3, 'big') + time.to_bytes(3, 'big'))
        out.extend(b'\0\0\0\0' + payload + struct.pack('>I', 11 + len(payload)))
    time = 0
    for config, frames in groups:
        tag(time, b'\xaf\x00' + bytes.fromhex(config))
        for frame in frames:
            tag(time, b'\xaf\x01' + frame)
            time += 23 if config in ('1188', '1190', '1194') else 43
    (pathlib.Path(sys.argv[1]) / name).write_bytes(out)

silent = bytes.fromhex('2110 0460 8c1c')
he = '2b118800'
flv('switch.flv', [(cfg, [silent] * 3) for cfg in ('1190', '1194', '1190', he, '1190')])

# A single nonzero spectral coefficient on the left, silence on the right.
tone = bytes.fromhex('2100 45a0 8420 c801 1c')
# Stereo USAC with SBR and one independent frame.
usac = ('f9460362040b20', [bytes.fromhex('800000000001') + bytes(11)])
flv('continuous.flv', [(he, [tone]), (he, [tone] * 3)])
flv('interrupted.flv', [(he, [tone]), usac, (he, [tone] * 3)])

# Supply the same two tones as separate SCEs and as a CPE. The
# second SCE drops out and returns silent. An extra SCE after a
# complete CPE must not replace either output channel.
both = bytes.fromhex('0168 0084 2100 3580 0842 10e0')
left = bytes.fromhex('0168 0084 210e')
quiet_right = bytes.fromhex('0168 0084 2100 2c80 0070')
pair = bytes.fromhex('20b4 0042 1085 6002 1084 38')
extra = bytes.fromhex('20b4 0042 1085 6002 1084 00d1 8021 0843 80')
blocks = (both, left, quiet_right, pair, extra, quiet_right, silent)
frames = [packet for packet in blocks for _ in range(4)]
flv('missing-sce.flv', [(cfg, frames) for cfg in ('1190', '1194', he)])

# Explicit stereo and mono declarations alternate. Each stream returns
# with encoded silence, so neither should replay its earlier tone.
silent_mono = bytes.fromhex('00c8 0007')
flv('declared.flv', [('1190', [pair] * 4), ('1188', [left] * 4),
                     ('1190', [silent] * 4), ('1188', [silent_mono] * 4)])

# Silent 24 kHz cores with independent SBR envelopes. The loud pair
# gets its signal from the noise floor. Smoothing resumes immediately
# after the first gap and one frame later after the second.
he_pair, he_mono = '131056e59d4800', '130856e59d4800'
noise = bytes.fromhex('20640001 90000de0 3bf6037d 40000000 c0001800 0102001c')
quiet_pair = bytes.fromhex('20640001 90000de0 3bf6037d 40000000 00000000 078f001c')
quiet_mono = bytes.fromhex('00c80006 adfb01be a0000000 07800e')
unsmoothed = bytes.fromhex('20640001 90000ddb f6027800 00000000 000001e3 c01c')
# Sixteen pair frames bring the noise sequence back to its first phase.
flv('smooth.flv', [(he_pair, [noise]), (he_mono, [quiet_mono]),
                   (he_pair, [quiet_pair, noise]), (he_mono, [quiet_mono]),
                   (he_pair, [unsmoothed] + [quiet_pair] * 12),
                   (he_mono, [quiet_mono]), (he_pair, [noise])])

# Identical payloads switch LC to HE and back. Only the declarations
# change. Both returning frames carry silence.
he_tone = bytes.fromhex('20b40042 10856002 10843780 efd80df5 00000000 00000000 1e3c0070')
for name, up, down in [('explicit', he_pair, '131056e500'), ('implicit', '1310', '1310')]:
    flv(name + '.flv', [('1310', [pair]), ('1308', [silent_mono]),
                        (up, [quiet_pair, he_tone]), (he_mono, [quiet_mono]),
                        (down, [silent])])
PY
for decoder in aac aac_fixed; do
    "$ffmpeg" -v error -xerror -c:a "$decoder" -i "$tmp/switch.flv" -f s16le "$tmp/$decoder.pcm"
    "$ffmpeg" -v error -xerror -c:a "$decoder" -i "$tmp/missing-sce.flv" -f s16le "$tmp/$decoder-sce.pcm"
    "$ffmpeg" -v error -xerror -c:a "$decoder" -i "$tmp/declared.flv" -ac 2 -f s16le "$tmp/$decoder-declared.pcm"
    python3 - "$tmp/$decoder.pcm" "$tmp/$decoder-sce.pcm" "$tmp/$decoder-declared.pcm" <<'PY'
import pathlib, sys
samples = 3 * (1024 + 960 + 1024 + 2048 + 1024)
assert pathlib.Path(sys.argv[1]).read_bytes() == bytes(samples * 2 * 2)

pcm = memoryview(pathlib.Path(sys.argv[2]).read_bytes()).cast('h')
for width in (1024, 960, 2048):
    # Each block holds four stereo frames. After two frames the
    # overlap and SBR synthesis have settled into the repeated tone.
    block = 4 * width * 2
    half = block // 2
    both, lone, quiet, pair, extra, again, silent = [
        pcm[i:i + block] for i in range(0, 7 * block, block)]
    assert len(silent) == block and any(both[::2]) and any(both[1::2])
    assert lone[:half:2] == lone[half::2] == both[half::2] and lone[::2] == quiet[::2]
    assert not any(lone[1::2]) and not any(quiet[1::2]), "stale right SCE"
    assert pair == both, "stereo pair did not resume"
    assert extra[:half] == extra[half:] == pair[half:], "extra SCE changed the pair"
    assert again[::2] == both[::2] and not any(again[1::2]), "stale SCE after pair"
    assert not any(silent), "stale stereo pair after SCEs"
    pcm = pcm[7 * block:]
assert not pcm

pcm = pathlib.Path(sys.argv[3]).read_bytes()
block = 4 * 1024 * 2 * 2
assert len(pcm) == 4 * block and any(pcm[:block]) and any(pcm[block:2*block])
assert not any(pcm[2*block:]), "old audio after a declared channel change"
PY
    # Round the quiet SBR noise before interleaving. The AArch64 stereo
    # float converter takes the high bits, turning tiny negatives into -1.
    "$ffmpeg" -v error -xerror -c:a "$decoder" -i "$tmp/smooth.flv" \
        -af aformat=sample_fmts=s16p -ac 2 -ar 48000 -f s16le "$tmp/$decoder-smooth.pcm"
    for clip in explicit implicit; do
        "$ffmpeg" -v error -xerror -c:a "$decoder" -i "$tmp/$clip.flv" -ac 2 -ar 48000 \
            -f s16le "$tmp/$decoder-$clip.pcm"
    done
    python3 - "$tmp/$decoder-smooth.pcm" "$tmp/$decoder-explicit.pcm" "$tmp/$decoder-implicit.pcm" <<'PY'
import pathlib, sys
smooth, explicit, implicit = [pathlib.Path(path).read_bytes() for path in sys.argv[1:]]
frame = 2048 * 2 * 2
assert len(smooth) == 20 * frame and any(smooth[:frame]) and any(smooth[3*frame:4*frame])
assert not any(smooth[frame:3*frame]), "old SBR envelope after a gap"
assert not any(smooth[4*frame:-frame]), "old SBR envelope when smoothing resumes"
assert smooth[-frame:] == smooth[:frame], "wrong SBR gain on the returning signal"
assert explicit == implicit and any(explicit), "SBR signalling changed the samples"
assert not any(explicit[-frame:]), "old audio when returning to AAC LC"
PY
done

# The fixed decoder rejects USAC. Keep the SBR filter history intact
# so the following HE-AAC samples match uninterrupted playback.
for clip in continuous interrupted; do
    "$ffmpeg" -v warning -c:a aac_fixed -i "$tmp/$clip.flv" -f s32le "$tmp/$clip.pcm" 2>"$tmp/$clip.log"
done
grep -q 'AAC USAC fixed-point' "$tmp/interrupted.log"
test "$(wc -c < "$tmp/interrupted.pcm")" -eq $((4 * 2048 * 2 * 4))
cmp "$tmp/continuous.pcm" "$tmp/interrupted.pcm"

# The active SPS declares the reorder depth. Probing the headers must still
# preserve the stream offset and the decoded frame at a relative seek.
"$ffmpeg" -v error -f lavfi -i testsrc2=size=320x180:rate=10:duration=4 \
    -c:v libx264 -g 10 -bf 3 -x264-params b-adapt=0 -pix_fmt yuv420p "$tmp/reorder.mp4"
"$ffmpeg" -v error -itsoffset 5 -i "$tmp/reorder.mp4" -copyts -c copy "$tmp/reorder.mkv"
test "$(probe stream=has_b_frames "$tmp/reorder.mkv")" -gt 0
test "$(probe stream=start_time "$tmp/reorder.mkv")" = 5.000000
for ext in mp4 mkv; do
    "$ffmpeg" -v error -ss 2.3 -i "$tmp/reorder.$ext" -frames:v 1 -f rawvideo "$tmp/seek.$ext"
done
test -s "$tmp/seek.mp4"
cmp "$tmp/seek.mp4" "$tmp/seek.mkv"

# Some virtual Mac runners list VideoToolbox but cannot start a session.
if [[ $(uname -s) == Darwin ]] && "$ffmpeg" -hide_banner -hwaccels | grep -qx videotoolbox; then
    vt=(-threads 8 -hwaccel videotoolbox -hwaccel_output_format videotoolbox_vld)
    if "$ffmpeg" -v verbose "${vt[@]}" -i "$tmp/reorder.mp4" -frames:v 1 \
        -vf hwdownload,format=nv12 -f null - 2>"$tmp/vt.log"; then
        # Each callback must fill its own picture: reordered hardware output
        # has to match software decoding, delayed last pictures included.
        for hw in software hardware; do
            args=()
            [[ $hw == hardware ]] && args=("${vt[@]}")
            "$ffmpeg" -v error ${args[@]+"${args[@]}"} -i "$tmp/reorder.mp4" \
                -vf "$([[ $hw == hardware ]] && echo hwdownload,)format=nv12" \
                -fps_mode passthrough -f framemd5 "$tmp/$hw.md5"
        done
        cmp "$tmp/software.md5" "$tmp/hardware.md5"

        # Damage the packet immediately before a non-IDR recovery picture.
        # A late restart used to discard the next GOP's reference frame.
        "$ffmpeg" -v error -f lavfi -i testsrc2=size=1920x1080:rate=30:duration=5 \
            -c:v libx264 -preset veryfast -threads 4 -g 30 -bf 3 \
            -x264-params open-gop=1:b-adapt=0:scenecut=0 "$tmp/open.mp4"
        "$ffprobe" -v error -show_packets -show_entries packet=pos,size,flags \
            -of json "$tmp/open.mp4" > "$tmp/packets.json"
        python3 - "$tmp" <<'PYVT'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
packets = json.loads((root / "packets.json").read_text())["packets"]
keys = [i for i, packet in enumerate(packets) if "K" in packet["flags"]]
packet = packets[keys[2] - 1]
pos, size = int(packet["pos"]), int(packet["size"])
assert size > 40
data = bytearray((root / "open.mp4").read_bytes())
data[pos + 40:pos + size] = bytes(size - 40)
(root / "broken.mp4").write_bytes(data)
PYVT
        # Download only the recovered GOP. Hashing earlier frames can slow
        # packet submission enough to hide the late callback.
        for clip in open broken; do
            "$ffmpeg" -v error "${vt[@]}" -i "$tmp/$clip.mp4" \
                -vf "select='gte(t,2.2)*lt(t,3)',hwdownload,format=nv12" \
                -fps_mode passthrough -f framemd5 "$tmp/$clip.md5" 2>"$tmp/$clip.log"
        done
        test "$(grep -c '^0,' "$tmp/open.md5")" -eq 24
        cmp "$tmp/open.md5" "$tmp/broken.md5"
    else
        grep -Eq 'Failed setup for format videotoolbox|No device available for decoder|VideoToolbox session not available' "$tmp/vt.log" ||
            { cat "$tmp/vt.log" >&2; exit 1; }
        echo "VideoToolbox decode tests skipped: no usable hardware decoder"
    fi
fi

# A second track may lack a sync sample at the first seek. The MOV
# demuxer can report success without moving that track's cursor.
"$ffmpeg" -v error -i "$tmp/reorder.mp4" -ss 0.3 -i "$tmp/reorder.mp4" \
    -map 0:v -map 1:v -c copy -copyinkf "$tmp/two-tracks.mp4"
{
    printf 'ffconcat version 1.0\n#silo-reuse-input\n'
    for sample in 0 1; do
        printf "file 'file:%s'\ninpoint %d.1\noutpoint %d.6\n" "$tmp/two-tracks.mp4" "$sample" "$sample"
    done
} > "$tmp/list"
"$ffprobe" -v debug -f concat -safe 0 -show_packets "$tmp/list" > /dev/null 2> "$tmp/log"
test "$(grep -Fc "Opening 'file:$tmp/two-tracks.mp4' for reading" "$tmp/log")" = 2

# Compare samples with a backward seek. A fixed MP4 sample table can be
# reused, but a Matroska index can change or shrink while reading.
for ext in mp4 mkv; do
    offset=0
    if [[ $ext == mkv ]]; then offset=5; fi
    for sample in 0 2 1; do
        printf "file 'file:%s'\nfile_packet_meta sample %d\n" "$tmp/reorder.$ext" "$sample"
        if [[ $ext == mkv ]]; then printf 'option indexmem 96\n'; fi
        printf 'inpoint %d\noutpoint %d.5\n' "$((offset+sample))" "$((offset+sample))"
    done > "$tmp/ranges"
    for reuse in 0 1; do
        {
            printf 'ffconcat version 1.0\n'
            if ((reuse)); then printf '#silo-reuse-input\n'; fi
            cat "$tmp/ranges"
        } > "$tmp/list"
        "$ffprobe" -v debug -f concat -safe 0 -show_packets -show_data_hash sha256 \
            -of compact "$tmp/list" > "$tmp/packets.$reuse" 2> "$tmp/log.$reuse"
    done
    test -s "$tmp/packets.0"
    cmp "$tmp/packets.0" "$tmp/packets.1"
    opened="Opening 'file:$tmp/reorder.$ext' for reading"
    test "$(grep -Fc "$opened" "$tmp/log.0")" = 3
    expected=3
    if [[ $ext == mp4 ]]; then expected=1; fi
    test "$(grep -Fc "$opened" "$tmp/log.1")" = "$expected"

    # A stricter whitelist on the last entry must prevent reuse.
    if [[ $ext == mp4 ]]; then
        printf 'option format_whitelist matroska\n' >> "$tmp/list"
        "$ffprobe" -v quiet -f concat -safe 0 -show_packets -show_data_hash sha256 \
            -of compact "$tmp/list" > "$tmp/blocked"
        test -s "$tmp/blocked"
        test "$(wc -l < "$tmp/blocked")" -lt "$(wc -l < "$tmp/packets.0")"
    fi

    # Two nearby ranges seek inside the same input buffer. An interrupt
    # after the first packet must still stop the second range.
    {
        printf 'ffconcat version 1.0\n#silo-reuse-input\n'
        for start in 10 11; do
            printf "file 'file:%s'\ninpoint %d.%d\noutpoint %d.2\n" "$tmp/reorder.$ext" "$offset" "$start" "$offset"
        done
    } > "$tmp/list"
    "$decoder_test" interrupt "$tmp/list"
done

# A forward seek may reuse a Matroska input whose video index still
# matches its Cues. The last, backward seek must reopen it.
for reuse in 0 1; do
    {
        printf 'ffconcat version 1.0\n'
        if ((reuse)); then printf '#silo-reuse-input\n'; fi
        for sample in 5 6 7 5; do
            printf "file 'file:%s'\nfile_packet_meta sample %d\n" "$tmp/reorder.mkv" "$sample"
            printf 'inpoint %d.1\noutpoint %d.6\n' "$sample" "$sample"
        done
    } > "$tmp/list"
    "$ffprobe" -v debug -f concat -safe 0 -show_packets -show_data_hash sha256 \
        -of compact "$tmp/list" > "$tmp/packets.$reuse" 2> "$tmp/log.$reuse"
done
test -s "$tmp/packets.0"
cmp "$tmp/packets.0" "$tmp/packets.1"
opened="Opening 'file:$tmp/reorder.mkv' for reading"
test "$(grep -Fc "$opened" "$tmp/log.0")" = 4
test "$(grep -Fc "$opened" "$tmp/log.1")" = 2

# Seek on the audio track across a gap at the second range boundary.
"$ffmpeg" -v error -i "$tmp/source.mp4" -f lavfi -i sine=sample_rate=32000:duration=4 \
    -af "aselect='not(between(t,1.85,2.2))'" -c:v copy -c:a aac "$tmp/gap.mkv"
for reuse in 0 1; do
    {
        printf 'ffconcat version 1.0\n'
        if ((reuse)); then printf '#silo-reuse-input\n'; fi
        for sample in 1 2; do
            printf "file 'file:%s'\ninpoint %d\noutpoint %d.5\n" "$tmp/gap.mkv" "$sample" "$sample"
        done
    } > "$tmp/list"
    "$decoder_test" audio-seek "$tmp/list" > "$tmp/audio.$reuse"
done
cmp "$tmp/audio.0" "$tmp/audio.1"

# Probing through a late audio start must preserve the first video dimensions.
for size in 320x180 640x360; do
    "$ffmpeg" -v error -f lavfi -i "testsrc2=size=$size:rate=24:duration=1" \
        -c:v libx264 -g 12 -bf 0 -flags:v +global_header -bsf:v dump_extra=freq=all -f h264 "$tmp/$size.264"
done
cat "$tmp/320x180.264" "$tmp/640x360.264" > "$tmp/change.264"
"$ffmpeg" -v error -framerate 24 -i "$tmp/change.264" -itsoffset 1.5 \
    -f lavfi -i sine=duration=1 -c:a aac -c:v copy -tag:v avc3 "$tmp/change.mp4"
test "$(probe stream=width "$tmp/change.mp4")" = 320

"$ffmpeg" -v error -f lavfi -i testsrc2=size=128x96:rate=24:duration=1 \
    -c:v libx265 -x265-params 'log-level=error:pools=none:frame-threads=1:bframes=4:b-adapt=0' "$tmp/bframes.mp4"
# Keep the complete key packet for a direct reference-slot and pixel check.
for size in 1920x1080 320x180; do
    "$ffmpeg" -v error -f lavfi -i "testsrc2=size=$size:rate=3:duration=1" \
        -c:v libvpx-vp9 -deadline realtime -cpu-used 8 -lag-in-frames 0 -threads 1 \
        -row-mt 0 -tile-columns 2 -b:v 2500k -pix_fmt yuv420p "$tmp/$size.ivf"
done
"$decoder_test" "$tmp/source.mp4" "$tmp/bframes.mp4" "$tmp/1920x1080.ivf"

# A truncated hidden keyframe must stop superframe decoding before the
# following picture can replace its dimensions during discovery.
python3 - "$tmp" <<'PY'
from pathlib import Path
import struct, sys
root = Path(sys.argv[1])
def first(name):
    data = (root / name).read_bytes()
    return data[44:44 + struct.unpack_from('<I', data, 32)[0]]
key = first('1920x1080.ivf')
small = first('320x180.ivf')
assert key[0] == 0x82
hidden = bytes([key[0] & ~2]) + key[1:]
for name, frame in [('intact', hidden), ('short', hidden[:len(hidden) * 9 // 10])]:
    index = b'\xd1' + len(frame).to_bytes(3, 'little') + len(small).to_bytes(3, 'little') + b'\xd1'
    payload = frame + small + index
    header = struct.pack('<4sHH4sHHIIII', b'DKIF', 0, 32, b'VP90', 1920, 1080, 3, 1, 1, 0)
    (root / (name + '.ivf')).write_bytes(header + struct.pack('<IQ', len(payload), 0) + payload)
PY
for name in intact short; do
    "$ffmpeg" -v error -i "$tmp/$name.ivf" -c copy "$tmp/$name.webm"
done
test "$(probe stream=width "$tmp/intact.webm")" = 320
test "$("$ffprobe" -cpucount 8 -v error -show_entries stream=width -of default=nw=1:nk=1 "$tmp/short.webm")" = 1920

# A worker creation failure must not close the codec and lose container data.
"$ffmpeg" -v error -display_rotation:v 90 -i "$tmp/1920x1080.ivf" -c copy "$tmp/rotation.mp4"
"$ffmpeg" -v error -i "$tmp/1920x1080.ivf" -c copy -metadata:s:v:0 stereo_mode=left_right "$tmp/stereo.webm"
# The Linux builder runs as root, which is exempt from RLIMIT_NPROC.
# Inject EAGAIN only into the child probing the tiled VP9 picture.
if [[ $(uname -s) == Linux ]]; then
    cc -std=c11 -fPIC -shared -o "$tmp/no-threads.so" -x c - <<'C'
#include <errno.h>
#include <pthread.h>
#include <stdio.h>

int pthread_create(pthread_t *thread, const pthread_attr_t *attr,
                   void *(*start)(void *), void *arg)
{
    fputs("VP9 test refused pthread_create\n", stderr);
    return EAGAIN;
}
C
fi
python3 - "$ffprobe" "$tmp" <<'PY'
import json, os, pathlib, subprocess, sys
for name, expected in [('rotation.mp4', 'Display Matrix'), ('stereo.webm', 'Stereo 3D')]:
    cmd = [sys.argv[1], '-v', 'error', '-cpucount', '8', '-show_streams', '-show_frames',
           '-read_intervals', '%+#2', '-of', 'json', pathlib.Path(sys.argv[2]) / name]
    normal = subprocess.check_output(cmd)
    data = json.loads(normal)
    assert expected in {s['side_data_type'] for s in data['streams'][0]['side_data_list']}
    assert len(data['frames']) == 2 and all(f.get('side_data_list') for f in data['frames'])
    if sys.platform.startswith('linux'):
        env = dict(os.environ, LD_PRELOAD=str(pathlib.Path(sys.argv[2], 'no-threads.so').resolve()))
        restricted = subprocess.run(cmd, env=env, capture_output=True, check=True)
        assert b'VP9 test refused pthread_create' in restricted.stderr, restricted.stderr
        assert restricted.stdout == normal
PY

# A sample entry with an empty hvcC carries its parameter sets in-band.
# Keep the box layout intact so the sample offsets do not change.
"$ffmpeg" -v error -f lavfi -i testsrc2=size=160x96:rate=24:duration=1 \
    -c:v libx265 -tag:v hev1 -pix_fmt yuv420p10le -color_trc smpte2084 \
    -x265-params 'log-level=error:pools=none:frame-threads=1:keyint=12:min-keyint=12:scenecut=0:repeat-headers=1:bframes=3:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc' "$tmp/sets.mp4"
python3 - "$tmp/sets.mp4" "$tmp/inband.mp4" <<'PY'
from pathlib import Path
import sys

data = bytearray(Path(sys.argv[1]).read_bytes())
start = data.index(b'hvcC') - 4
size = int.from_bytes(data[start:start + 4], 'big')
assert size >= 39 and data[start + 8] == 1
data[start:start + 4] = (31).to_bytes(4, 'big')
data[start + 30] = 0
data[start + 31:start + size] = (size - 31).to_bytes(4, 'big') + b'free' + bytes(size - 39)
Path(sys.argv[2]).write_bytes(data)
PY
"$ffprobe" -v debug -show_entries stream=pix_fmt,color_transfer,has_b_frames,width,height \
    -of compact "$tmp/inband.mp4" > "$tmp/inband.txt" 2> "$tmp/probe.log"
"$ffprobe" -v error -show_entries stream=pix_fmt,color_transfer,has_b_frames,width,height \
    -of compact "$tmp/sets.mp4" > "$tmp/sets.txt"
grep -q 'pix_fmt=yuv420p10le' "$tmp/sets.txt"
grep -q 'color_transfer=smpte2084' "$tmp/sets.txt"
cmp "$tmp/sets.txt" "$tmp/inband.txt"
if grep -q 'Decoded frame with POC' "$tmp/probe.log"; then
    echo "HEVC probe reconstructed the in-band keyframe" >&2
    exit 1
fi
for clip in sets inband; do
    "$ffmpeg" -v error -xerror -i "$tmp/$clip.mp4" -threads:v 1 -f framemd5 "$tmp/$clip.md5"
done
cmp "$tmp/sets.md5" "$tmp/inband.md5"

# The opening HEVC frame must come from the original packet, not the
# later seek. Keep the stream metadata and every tail timestamp intact.
"$ffmpeg" -v error -i "$tmp/sets.mp4" -c copy "$tmp/pq.mkv"
test "$("$ffprobe" -v error -show_entries program_version=silo_pq_frame -of default=nw=1:nk=1)" = 1
frame_fields=frame=media_type,stream_index,color_range,pkt_pos:frame_side_data=side_data_type
for clip in pq.mkv sets.mp4 inband.mp4; do
    "$ffprobe" -v error -of json -show_streams -show_format -show_chapters "$tmp/$clip" > "$tmp/opening.json"
    "$ffprobe" -v error -of json -read_intervals '%+#1' -select_streams 0 -show_entries "$frame_fields" \
        "$tmp/$clip" > "$tmp/frame.json"
    "$ffprobe" -v error -of json -read_intervals '0.5%0.8' -show_entries packet=stream_index,pts_time,pos \
        "$tmp/$clip" > "$tmp/seek.json"
    "$ffprobe" -v error -of json -read_intervals '0.5%0.8' -silo_metadata_first -silo_pq_frame \
        -show_entries "packet=stream_index,pts_time,pos:$frame_fields" -show_streams -show_format -show_chapters \
        "$tmp/$clip" > "$tmp/joint.json"
    python3 - "$tmp" <<'PY'
import json, pathlib, sys
opening, frame, tail, joint = (json.loads((pathlib.Path(sys.argv[1]) / (name + '.json')).read_bytes())
                               for name in ('opening', 'frame', 'seek', 'joint'))
assert len(frame['frames']) == 1 and frame['frames'][0]['color_range'] == 'tv'
assert int(frame['frames'][0]['pkt_pos']) < int(tail['packets'][0]['pos'])
assert joint == {**opening, **frame, **tail}
PY
done

# One sample containing two pictures must use the first picture's SPS.
"$ffmpeg" -v error -f lavfi -i testsrc2=size=128x96:rate=24:duration=1 \
    -frames:v 1 -c:v libx265 -tag:v hev1 -pix_fmt yuv420p \
    -x265-params 'log-level=error:pools=none:frame-threads=1:repeat-headers=1' "$tmp/extra.mp4"
python3 - "$tmp" <<'PY'
from pathlib import Path
from struct import pack_into, unpack_from
import sys

root = Path(sys.argv[1])

# These video-only fixtures have a single chunk followed by moov.
def first_packet(data):
    stco = data.index(b'stco')
    stsz = data.index(b'stsz')
    assert unpack_from('>I', data, stco + 8)[0] == 1
    start = unpack_from('>I', data, stco + 12)[0]
    size = unpack_from('>I', data, stsz + 8)[0] or unpack_from('>I', data, stsz + 16)[0]
    return start, size

data = bytearray((root / 'inband.mp4').read_bytes())
extra = (root / 'extra.mp4').read_bytes()
pos, size = first_packet(extra)
start, length = first_packet(data)
mdat = data.index(b'mdat') - 4
assert mdat < start < data.index(b'stsz')
pack_into('>I', data, mdat, unpack_from('>I', data, mdat)[0] + size)
pack_into('>I', data, data.index(b'stsz') + 16, length + size)
data[start+length:start+length] = extra[pos:pos+size]
(root / 'two-pictures.mp4').write_bytes(data)

# A seek past a shortened timing table can retain the old sample cursor.
data = bytearray((root / 'reorder.mp4').read_bytes())
pack_into('>I', data, data.index(b'stts') + 12, 10)
pack_into('>I', data, data.index(b'ctts') + 8, 5)
(root / 'short.mp4').write_bytes(data)
PY
test "$(probe stream=width "$tmp/two-pictures.mp4")" = 160
test "$(probe stream=color_transfer "$tmp/two-pictures.mp4")" = smpte2084
{
    printf 'ffconcat version 1.0\n#silo-reuse-input\n'
    for sample in 0 2; do
        printf "file 'file:%s'\ninpoint %d.1\noutpoint %d.6\n" "$tmp/short.mp4" "$sample" "$sample"
    done
} > "$tmp/list"
"$ffprobe" -v debug -f concat -safe 0 -show_packets "$tmp/list" > /dev/null 2> "$tmp/short.log"
test "$(grep -Fc "Opening 'file:$tmp/short.mp4' for reading" "$tmp/short.log")" = 2

# Each 16 × 16 coding tree block needs one pointer to the slice lists.
# The largest plane fits in 2.75 MiB. Storing 8192 full tables exceeds 3 MiB
# even with 32 bit pointers.
"$ffmpeg" -v error -f lavfi -i color=size=2048x1024:rate=1:duration=1 \
    -c:v libx265 -x265-params 'ctu=16:log-level=error:pools=none:frame-threads=1' "$tmp/ctu16.mkv"
"$ffmpeg" -v error -xerror -abort_on empty_output -max_alloc 2883584 \
    -threads 1 -i "$tmp/ctu16.mkv" -f null -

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

# A restricted x264 build needs automatic conversion for both RGB and
# high bit depth input. Requesting a pixel format here would mask the bug.
for fmt in rgb24 yuv420p10le; do
    "$ffmpeg" -v error -f lavfi -i "testsrc=size=128x96,format=$fmt" \
        -frames:v 1 -c:v libx264 "$tmp/$fmt.mp4"
    test "$(probe stream=codec_name "$tmp/$fmt.mp4")" = h264
done

# A failed worker must not publish a partial fragment before its replacement
# starts. End the input with a short raw frame to fail before or after a cut.
check_hls_tail() {
    local dir="$tmp/hls-$1" frames=$2 extra=$3
    shift 3
    mkdir -p "$dir"
    head -c "$((frames * 160 * 96 * 3 / 2 + extra))" /dev/zero > "$dir/in.yuv"
    if "$ffmpeg" -nostdin -hide_banner -v error -xerror "$@" \
        -f rawvideo -framerate 10 -video_size 160x96 -pix_fmt yuv420p -threads 1 -i "$dir/in.yuv" \
        -c:v libx264 -threads:v 1 -bf 0 -tune zerolatency -g 20 -f hls -hls_segment_type fmp4 \
        -hls_time 2 -hls_flags independent_segments+temp_file -hls_segment_filename "$dir/%d.m4s" \
        "$dir/out.m3u8" 2>"$dir/errors"; then
        test "$extra" = 0
    else
        test "$extra" != 0
        grep -q 'corrupt input packet' "$dir/errors"
    fi
}
check_hls_tail original 26 34
test -s "$tmp/hls-original/1.m4s"
check_hls_tail late 26 34 -abort_on partial_hls
cmp "$tmp/hls-original/0.m4s" "$tmp/hls-late/0.m4s"
test ! -e "$tmp/hls-late/1.m4s"
grep -qx '0.m4s' "$tmp/hls-late/out.m3u8"
if grep -Eq '1\.m4s|ENDLIST' "$tmp/hls-late/out.m3u8"; then exit 1; fi
check_hls_tail early 7 34 -abort_on partial_hls
test ! -e "$tmp/hls-early/0.m4s"
test ! -e "$tmp/hls-early/out.m3u8"
check_hls_tail short 7 0 -abort_on partial_hls
test -s "$tmp/hls-short/0.m4s"
grep -q '#EXT-X-ENDLIST' "$tmp/hls-short/out.m3u8"

# A failed replacement may use names from an existing stream. Even its init
# segment must remain usable until the first cut.
test -s "$tmp/hls-short/init.mp4"
cp "$tmp/hls-short/init.mp4" "$tmp/prior.mp4"
cp "$tmp/hls-short/out.m3u8" "$tmp/prior.m3u8"
cp "$tmp/hls-short/0.m4s" "$tmp/prior.m4s"
check_hls_tail short 7 34 -y -abort_on partial_hls
cmp "$tmp/prior.mp4" "$tmp/hls-short/init.mp4"
cmp "$tmp/prior.m3u8" "$tmp/hls-short/out.m3u8"
cmp "$tmp/prior.m4s" "$tmp/hls-short/0.m4s"

# A decoder can finish without producing a picture. Audio packets alone
# must not cause a video playlist with a zero duration to appear.
if "$ffmpeg" -v error -nostdin -abort_on partial_hls \
    -f lavfi -i 'testsrc2=size=160x96:rate=10:duration=0.5' \
    -f lavfi -i 'sine=duration=0.5' -vf 'select=0' -c:v libx264 -c:a aac \
    -f hls -hls_flags temp_file "$tmp/empty.m3u8" 2>"$tmp/empty.log"; then
    exit 1
fi
grep -q 'Empty output stream' "$tmp/empty.log"
test ! -e "$tmp/empty.m3u8"
test ! -e "$tmp/empty0.ts"

# Queue audio at longer intervals than the HLS target. FFmpeg must not
# flush a second video segment with truncated audio during error cleanup.
interleaved() {
    local out="$tmp/$1" filter=$2
    mkdir "$out"
    "$ffmpeg" -nostdin -v error -filter_complex_threads 1 -abort_on partial_hls \
        -f lavfi -i 'testsrc2=size=160x96:rate=10:duration=5.2[out0];sine=sample_rate=48000:duration=5.2[out1]' \
        -filter_complex "[0:v]${filter}[video];[0:a]asetnsamples=n=120000:p=0[audio]" \
        -map '[video]' -map '[audio]' -c:v libx264 -threads:v 1 -g 20 -bf 0 -tune zerolatency \
        -c:a aac -threads:a 1 -f hls -hls_segment_type fmp4 -hls_time 2 -hls_flags temp_file \
        -hls_segment_filename "$out/%d.m4s" "$out/out.m3u8" 2>"$out/errors"
}
interleaved complete null
if interleaved interrupted "scale=w='if(gte(n,46),NAN,iw)':h=ih:eval=frame"; then exit 1; fi
grep -q 'Error when evaluating' "$tmp/interrupted/errors"
cmp "$tmp/complete/0.m4s" "$tmp/interrupted/0.m4s"
grep -Fxq '0.m4s' "$tmp/interrupted/out.m3u8"
# Scheduling can let the entire second segment finish before the error.
if test -e "$tmp/interrupted/1.m4s"; then
    cmp "$tmp/complete/1.m4s" "$tmp/interrupted/1.m4s"
fi
if grep -q ENDLIST "$tmp/interrupted/out.m3u8"; then exit 1; fi

# Reject a new playlist after its first cut. The prior stream must still
# decode with the original init and first segment.
mkdir "$tmp/hls-short/out.m3u8.tmp"
if "$ffmpeg" -nostdin -y -v error -abort_on partial_hls \
    -f lavfi -i 'testsrc2=size=128x72:rate=10:duration=2.6' \
    -c:v libx264 -threads:v 1 -g 20 -bf 0 -tune zerolatency -f hls -hls_segment_type fmp4 \
    -hls_time 2 -hls_flags temp_file -hls_segment_filename "$tmp/hls-short/%d.m4s" \
    "$tmp/hls-short/out.m3u8" 2>"$tmp/blocked.log"; then exit 1; fi
grep -q 'Error muxing a packet' "$tmp/blocked.log"
cmp "$tmp/prior.mp4" "$tmp/hls-short/init.mp4"
cmp "$tmp/prior.m3u8" "$tmp/hls-short/out.m3u8"
cmp "$tmp/prior.m4s" "$tmp/hls-short/0.m4s"

# File names can be near NAME_MAX or begin with a protocol name. A
# failed playlist replacement must restore both the init and the media.
(
    if [[ "$ffmpeg" == */* && "$ffmpeg" != /* ]]; then ffmpeg="$PWD/$ffmpeg"; fi
    cd "$tmp"
    mkdir 'cache:one'
    prefix=$(printf '%0240d' 0)
    relative_hls() {
        "$ffmpeg" -nostdin -y -v error -abort_on partial_hls \
            -f lavfi -i "testsrc2=size=$1:rate=10:duration=2.6" \
            -c:v libx264 -threads:v 1 -g 20 -bf 0 -tune zerolatency \
            -f hls -hls_segment_type fmp4 -hls_time 2 -hls_flags temp_file \
            -hls_segment_filename "file:cache:one/$prefix%d.m4s" file:cache:one/out.m3u8
    }
    check_replacement() {
        relative_hls 160x96
        cp cache:one/init.mp4 saved.mp4
        cp cache:one/out.m3u8 saved.m3u8
        cp "cache:one/${prefix}0.m4s" saved.m4s
        mkdir cache:one/out.m3u8.tmp
        if relative_hls 128x72 2>blocked-relative.log; then exit 1; fi
        cmp saved.mp4 cache:one/init.mp4
        cmp saved.m3u8 cache:one/out.m3u8
        cmp saved.m4s "cache:one/${prefix}0.m4s"
        rmdir cache:one/out.m3u8.tmp
        relative_hls 128x72
        if cmp -s saved.mp4 cache:one/init.mp4; then exit 1; fi
        if cmp -s saved.m4s "cache:one/${prefix}0.m4s"; then exit 1; fi
        leftovers=$(find cache:one -name '*.tmp' -print)
        test -z "$leftovers"
    }
    check_replacement

    # Some mounts allow renames but reject hard links. Exercise the same
    # failed playlist commit and successful retry on the Linux builder.
    if [[ $(uname -s) == Linux ]]; then
        cc -shared -fPIC -x c -o no-links.so - <<'EOF'
#include <errno.h>
#include <stdio.h>
int link(const char *src, const char *dst)
{
    fputs("simulated link failure\n", stderr);
    errno = EPERM;
    return -1;
}
EOF
        LD_PRELOAD=./no-links.so check_replacement 2>denied.log
        grep -q 'simulated link failure' denied.log
    fi
)
