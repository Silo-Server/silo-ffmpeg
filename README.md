# silo-ffmpeg

High-performance FFmpeg distribution for [Silo](https://siloserver.org), structured as a clean overlay and first-party filter suite on top of pinned `jellyfin-ffmpeg` (`v8.1.3-2`).

## Architecture

- **Clean overlay on `jellyfin-ffmpeg`:** Upstream `jellyfin-ffmpeg` is fetched at the pinned tag in [`UPSTREAM.env`](UPSTREAM.env), its Debian patch series is applied, and [`scripts/apply-overlay.sh`](scripts/apply-overlay.sh) overlays Silo's filters, registers them in `configure`, `libavfilter/Makefile`, and `libavfilter/allfilters.c`, and idempotently applies the FFmpeg patches in [`patches/`](patches/).
- **Pure-SDR scaling & 10-bit→8-bit dithering ([`src/libavfilter/silo_scale_common.h`](src/libavfilter/silo_scale_common.h)):** Anti-aliased separable polyphase scalers (`lanczos`, `mitchell`, `catmull`, `spline36`, `bicubic`, `bilinear`) with exact 4:2:0 chroma siting preservation (`AVCHROMA_LOC_LEFT`/`TOPLEFT`/`CENTER`), active-crop clamping for 16px-padded hardware decoder surfaces, ordered Bayer dithering on 10-bit→8-bit downconversion, and zero-copy 1:1 passthrough across CPU SIMD, CUDA, OpenCL, and Apple Metal VideoToolbox.
- **Static PGO+LTO `libx264` (Linux release builds):** Built from pinned upstream `x264` (8-bit 4:2:0, `-fno-stack-protector`, `-mpreferred-stack-boundary=4` on x86_64 for safe GCC 14 LTO alignment on 16-byte pthreads), profile-guided on streaming ladders and LTO-linked directly into `ffmpeg` (+3.3% to +7.2% 1080p encoding throughput with zero external `libx264.so` runtime dependency).
- **Probing and decoding:** The H.264 probe reads stream parameters from headers in indexed MOV or MP4 with a known start time, frame count and AVC configuration. It can also skip picture reconstruction in Matroska when the first keyframe has a presentation timestamp and its progressive sequence header declares a positive reorder depth. For Matroska AVC at least 3840 pixels wide, the FFmpeg CLI keeps the ordinary decode when Silo downloads full VAAPI frames for software filtering before a QSV encode. This guard applies to a single video track with a single simple filter graph. Skipping the decode slowed concurrent downloads on an Arc A310. The shortcut still applies when VAAPI or OpenCL resizes the picture on the GPU. Other H.264 streams keep the normal probe so relative seeks honor the stream start time. For HEVC in indexed MP4, an empty hvcC record can put the parameter sets in the first key sample. The probe reads that sample’s slice header and color information without decoding the picture. The HEVC decoder discards delayed pictures when flushed. During hardware decoding it keeps the reference lists required by the hardware and allocates motion vectors and reconstruction tables only if software decoding is selected. Each coding tree block needs one pointer into the slice’s reference list table. The decoder allocates only that pointer for the mapping. On Macs, VideoToolbox decodes up to three pictures while FFmpeg keeps reading packets. Before a key or intra picture, the decoder finishes earlier pictures so a damaged picture cannot cost the next group of pictures, and ProRes also waits for earlier pictures.
- **Media sampling:** Put `#silo-reuse-input` after the ffconcat version line when all samples read one immutable file. Silo FFmpeg checks the URL and input restrictions before each seek. It can reuse an MP4 with a fixed sample table and one AVC or HEVC video track. It can also reuse a local Matroska file with one AVC video track and up to one AAC or AC3 track on forward seeks. The Matroska index must still match the original Cues. Otherwise each range opens separately. Other FFmpeg builds ignore the comment.
- **AVX2 color conversion:** The NV12 and NV21 paths in libswscale use the same chroma dither order as scalar C, including the final partial SIMD block.
- **Targeted hardware encoder patches ([`patches/`](patches/)):**
  - `0001-videotoolboxenc-vbr-vbv-lookahead-drl-guard.patch`: Exposes Apple VideoToolbox hardware `VariableBitRate` + VBV (`-vbr`, `-vbv_buf_dur`, `-vbv_init_delay`), `-lookahead` (`LookAheadFrames`), `-cq` (`ConstantQualityFactor`), `ExpectedFrameRate`, bufsize-aware `DataRateLimits`, and an automatic ABR+LookAhead `-17691` guard across macOS 13–27.
  - `0002-nvenc-soft-capability-downgrade.patch`: Softly warns and downgrades/clears newer-generation NVENC parameters (`-tf_level`, `-tune uhq`, `-lookahead_level`, `-split_encode_mode`) when the active GPU or driver reports them unsupported instead of failing encoder initialization, while preserving full behavior on Blackwell and capable devices.
- **Single-source HDR color science ([`src/libavfilter/silo_color.h`](src/libavfilter/silo_color.h), [`src/libavfilter/silo_color.c`](src/libavfilter/silo_color.c)):**
  - ITU-R BT.2408 (203-nit SDR reference white, 1000:1 SDR contrast, BT.1886 black-scaled output)
  - ITU-R BT.2100 PQ EOTF and HLG OOTF (with display-adaptive system gamma and black-level lift)
  - Perceptual IPT tone mapping with gamut-volume saturation preservation and perceptual gamut mapping
  - Dolby Vision Profile 5 & single-layer Profile 8 RPU reshaping (piecewise polynomial + 2nd/3rd-order MMR) and dynamic L1 CIE Y luminance
  - Profile 8.1 RPUs that leave the BT.2020 PQ base layer unchanged skip pixel reshaping while keeping dynamic L1 luminance; RPUs that alter the picture still apply it in full
  - HDR10+ (SMPTE ST 2094-40) dynamic scene-max/avg and Bezier OOTF tone mapping
  - All 12 tone-mapping curves: `bt2390`, `spline`, `bt2446a`, `st2094-40`, `st2094-10`, `hable`, `mobius`, `reinhard`, `gamma`, `linear`, `clip`, `none`
- **Unified FFmpeg bridge ([`src/libavfilter/silo_ff_common.h`](src/libavfilter/silo_ff_common.h)):** Consistent options across all tone-mapping filters (`tonemap`, `gamut_mode`, `quality=fast|balanced|high|ultra`, `lut_size`, `w`/`h` optional fused scaling, `t`/`m`/`p`/`r`, `apply_dovi`, `apply_hdr10p`, `dither`, `peak`, `param`).
- **Quality presets for the fused resize (`w`/`h`):** `high` (default) and `ultra` resize with a separable Mitchell-Netravali filter and, for Dolby Vision, apply the RPU reshaping at source resolution before resizing. `balanced` resizes with an anti-aliased triangle filter, tone-maps through the 3D LUT, and resizes Dolby Vision before reshaping: less work per frame at lower accuracy (on `silo_tonemap_vt`, and on `silo_tonemap_cuda` for reductions beyond 8:1, it behaves like `high`). `fast` uses a smaller LUT and skips the Mitchell resize.

## Filters

| Filter | Backend | Highlights |
|---|---|---|
| `silo_tonemap_cuda` | NVIDIA CUDA (Clang `--enable-cuda-llvm`, GPL-redistributable) | On-GPU 65³ 3D LUT generation + 16-slot LRU cache, 32-bit linear-residual luma + algebraically companded chroma `RGBA8` LUT (`high`/`fast`) or 64-bit `RGBA16F` (`ultra`), zero per-frame `cuTexObjectCreate`, coalesced 4×2 block kernels, fused optional downscale (`w`/`h`). |
| `silo_tonemap` | CPU SIMD (runtime-dispatched AVX-512, AVX2, ARM64 NEON, scalar) | Slice-threaded ITU-R legal-aligned Q15 3D LUT (`65³` `high`, `39³` `fast`) + 16-slot LRU cache, pure-integer tetrahedral interpolation, fused optional downscale (`w`/`h`). |
| `silo_tonemap_vt` | Apple Silicon Metal + VideoToolbox | Zero-copy `IOSurface` (`P010` → 8-bit `NV12`), on-GPU `RGB10A2Unorm` 3D LUT + 16-slot LRU cache, 4-slot pipelined command ring, 6-sample UV-reuse 4×2 compute kernel, fused optional downscale (`w`/`h`) using per-size weight tables and half-float intermediates. |
| `silo_tonemap_opencl` | OpenCL 1.2+ (Intel Arc / VAAPI / QSV, AMD, NVIDIA) | Portable on-GPU 3D LUT generation via `clEnqueueCopyBufferToImage` (no `cl_khr_3d_image_writes` required), 16-slot LRU cache, explicit queue sync for VAAPI/QSV interop, fused optional downscale (`w`/`h`) with Intel media block-IO kernels (`cl_intel_media_block_io`, `block_io=1` default) where the device and resize ratio allow, sampler kernels otherwise. |
| `silo_subtitles_cuda` | CUDA + `libavformat`/`libavcodec`/`libass` | Drop-in `subtitles=` replacement for CUDA `NV12`/`P010`/`YUV420P` frames (`.mks` staged tracks, `.mkv`/`.mp4` with `si=N`, embedded font attachments, `.ass`/`.ssa`/`.srt`/`.vtt`, `fontsdir`, `charenc`, `force_style`). Zero GPU work when no subtitle is visible; zero CPU re-pack/PCIe upload when `detect_change == 0`; 32×32 tile-binned compositing. |
| `silo_subtitles_opencl` | OpenCL + `libass` | Renders text on fresh NV12 output directly from `silo_tonemap_opencl`. The standard FFmpeg subtitle loader and blender handle each cue. Only the rectangle covering active captions moves to the CPU. Verify on Intel with `tests/test_opencl_subtitles.sh /path/to/ffmpeg /dev/dri/renderD128`. |
| `silo_subtitles_vt` | Apple Metal + `libavformat`/`libavcodec`/`libass` | Drop-in `subtitles=` replacement for VideoToolbox `NV12`/`P010` `IOSurface` frames with 16×16 tile-binned dirty-rect Metal compositing and zero full-frame CPU roundtrips. |
| `silo_scale` | CPU SIMD (runtime-dispatched AVX-512, AVX2, ARM64 NEON, scalar) | Slice-threaded L1-resident sliding-ring separable Q14 SDR scaler (`lanczos`, `mitchell`, `catmull`, `spline36`, `bicubic`, `bilinear`), native `yuv420p`/`nv12`/`yuv420p10le`/`p010le`, fused 10→8-bit 4×4 Bayer dither, zero-copy 1:1 passthrough. Bit-exact across scalar, AVX2, AVX-512, and NEON. |
| `silo_scale_cuda` | NVIDIA CUDA (Clang `--enable-cuda-llvm`) | Anti-aliased 2-launch combined Y+UV separable FP16 pipeline with cached 1D GPU tap tables, zero per-frame `cuTexObjectCreate`/`Destroy`, exact 4:2:0 chroma siting, 1-launch 4×2 `P010`→`NV12` 8×8 Bayer dither, and zero-copy 1:1 passthrough. |
| `silo_scale_opencl` | OpenCL 1.2+ (Intel Arc / VAAPI / QSV, AMD, NVIDIA) | Hardware-bilinear tap-pair folding (2× fewer texture fetches), 2D-tiled `CL_HALF_FLOAT` intermediates, strict active-rectangle clamping for padded VAAPI surfaces (e.g. 1920×1088), exact `P010`→`NV12` UNORM scaling (`65535/65280`) + 8×8 Bayer dither. |
| `silo_scale_vt` | Apple Silicon Metal + VideoToolbox | Zero-copy `IOSurface` (`NV12`/`P010`) separable 2-pass Metal polyphase scaler (`lanczos3`, `lanczos2`, `spline36`, `catrom`, `mitchell`, `bicubic`, `bilinear`) with independent chroma kernel (`c_kernel=mitchell` default), optional anti-ringing, 4-slot pipelined command ring, and 8×8 Bayer dither. |

## Measured Performance & Quality

All PSNR / SSIM metrics are measured against `libplacebo` (`v7.360.1`) reference renders on 4K UHD HLG, HDR10, HDR10+ (ST 2094-40), and Dolby Vision Profile 5 clips.

### NVIDIA RTX 5080 (CUDA & OpenCL)
- **`silo_tonemap_cuda` (`quality=high`, default):**
  - Isolated 4K throughput: **46,136 fps** (HLG), **46,902 fps** (HDR10), **47,029 fps** (HDR10+), **40,287 fps** (DV P5 8-state); **23,330 fps** on >200 MB L2-busting streaming; **48,391–48,777 fps** (`quality=fast`).
  - Quality vs `libplacebo`: **56.15 dB** (HLG), **54.19 dB** (HDR10), **56.05 dB** (HDR10+ ST 2094-40), **54.44 dB** (DV P5); SSIM **0.9980–0.9987**.
  - Fused 4K→720p (`w=-2:h=720`) + `silo_subtitles_cuda` (`h264_nvenc`): **605.2 fps** (no subs), **602.6 fps** (sparse SRT), **601.4 fps** (4-layer dense animated ASS) — <0.7% subtitle overhead at **74.56 dB** (SRT) / **62.80 dB** (dense ASS) parity with CPU `libass`.
- **`silo_tonemap_opencl`:** **57.70 dB** (HLG), **52.23 dB** (HDR10), **60.80 dB** (HDR10+ ST 2094-40), **56.29 dB** (DV P5); **6,431 fps** 4K HDR10 (**2.47×** faster than upstream `tonemap_opencl`) and **12,085 fps** fused 4K→720p.

### AMD Ryzen 9 9950X (CPU AVX-512)
- **`silo_tonemap` (`quality=high`, 65³):** **1,324 fps** (HLG), **1,438 fps** (HDR10), **1,564 fps** (HDR10+), **1,336 fps** (DV P5 8-state) at **52.66–54.58 dB** PSNR (SSIM **0.9975–0.9978**).
- **`silo_tonemap` (`quality=fast`, 39³):** **1,639 fps** (HLG), **1,727 fps** (HDR10), **1,744 fps** (HDR10+), **1,557 fps** (DV P5) at **49.58–52.98 dB** PSNR.

### Apple M4 Max (Metal VideoToolbox)
- **`silo_tonemap_vt` (`quality=high`, 65³):**
  - Isolated 4K throughput: **11,594 fps** (HLG), **12,795 fps** (HDR10), **11,137 fps** (HDR10+), **11,489 fps** (DV P5).
  - Quality vs `libplacebo`: **53.74 dB** (HLG), **53.14 dB** (HDR10), **55.08 dB** (HDR10+ ST 2094-40), **52.31 dB** (DV P5).
  - Zero-copy 4K→720p fused transcode: **214–314 fps** (`h264_videotoolbox`) and **248–314 fps** (`hevc_videotoolbox`).
- **`silo_subtitles_vt`:** Spec-compliant separate blit + tile-binned Metal compositor (passes Apple Metal API Validation on both `NV12` and `P010`): **75.88 dB / SSIM 0.999998** (SRT) and **61.74 dB** (dense animated ASS) parity with CPU `libass`, with **0.0%** throughput overhead under 4× concurrent 4K→720p transcodes (**693.7–697.9 agg fps**).

### Pure-SDR Scaling & Encoder Highlights
- **`silo_scale` (CPU SIMD):** **100% bit-exact** (`scalar == AVX2 == AVX-512 == NEON`) and **67.3–67.6 dB PSNR** parity vs `zscale` (`lanczos`/`spline36`) at 1080p→720p while handling `yuv420p`, `nv12`, `yuv420p10le`, and `p010le` natively without alignment copies.
- **Static PGO+LTO `libx264` (Ryzen 9 9950X, 1080p 4 Mbps):** **+3.3% to +7.2%** higher encoding throughput (`superfast` **+7.2%**, `faster` **+7.1%**, `fast` **+4.9%**, `veryfast` **+3.3%**) and **-11 to -53 ms** faster time-to-first-segment vs stock shared `libx264-164`.
- **`silo_scale_cuda` (RTX 5080):** Replaces `scale_cuda`'s non-widened 4×4 stencil and per-frame texture creation for **-1.4 to -1.6% additional BD-Rate** at 720p and **+0.8 to +1.0 VMAF** at 480p at equal or higher throughput (**701–709 fps** 720p H.264).
- **`silo_scale_vt` + VideoToolbox VBR/LookAhead (Apple M4 Max):** Zero-copy Metal `silo_scale_vt` improves quality by **+4.72 VMAF** at 720p (**80.03 vs 75.30**) and **+12.78 VMAF** at 480p (**66.41 vs 53.63**) over `scale_vt` at identical encoder settings while reducing CPU usage; paired with `-vbr 1 -lookahead 16 -bf 2`, delivers **-32.2% (1080p) / -46.0% (720p)** BD-Rate vs stock VideoToolbox ABR.

## Building & Verification

Linux builds use NVIDIA Video Codec SDK 13.0 headers so that NVENC works
with [drivers from the 570 series](https://github.com/FFmpeg/nv-codec-headers/blob/n13.0.19.1/README)
and later. The 13.1 headers require driver 610 or later.

Patch 0009 accepts a decimal `cuda:N` selector or a full `GPU-…` UUID
from `nvidia-smi` for CUDA devices. It only matches visible GPUs.
Bare numbers keep FFmpeg's base detection, including octal for a leading
zero. Use a plain decimal index without leading zeros for compatibility
with other FFmpeg builds. To check selection on an NVIDIA host, run
`tests/test_cuda_devices.sh /path/to/ffmpeg "$GPU_UUID"` with a visible GPU.

Patch 0012 adds `-abort_on partial_hls` for local HLS with separate media
segments and `-hls_flags temp_file`. An encoder error, a stop signal
or an empty video stream leaves the playlist at the last completed cut.
A successful run still publishes a short final segment. Silo uses this
when it may retry the same input with a different decoder or compositor.

On Linux and macOS the muxer can roll back a replaced init file or
segment if publication of the live playlist fails. It saves the prior
file with a hard link. If the filesystem rejects hard links, it copies
the contents of the prior regular file in chunks. This requires read
access and enough space for the backup. A restored copy has a new
inode. If the backup fails, the muxer stops before replacing that file.
Each file is renamed separately. Readers can observe a change between
renames. This option does not make a set of files atomic or recover
from a killed process.

Patch 0013 adds the input switch `-silo_autorotate_cuda`. It applies
display orientation to CUDA P010 inputs that feed `silo_scale_cuda`
directly and keeps applying it if an input switches to NV12. Quarter
turns and reflections use `transpose_cuda`. Other angles
use the software `rotate` filter and return the frames to the same device.
The switch defaults to off. `-noautorotate` disables it.

The AVC decoder also distinguishes an explicit orientation reset from
a missing message. This applies to both software and hardware decode.
On a GPU that decodes AVC High 10, run
`tests/test_cuda_autorotate.sh /path/to/ffmpeg 0`
to compare changing orientation against software decoding.

Patch 0014 adds `-silo_metadata_first` to FFprobe. When a scanner asks
for JSON metadata and a packet interval, this option reports the initial
stream properties before seeking. That preserves the opening audio
bitrate on files where it changes later. The option requires packet
output. It does not support counts or normal frame reports.

To check that indexed media reaches a timestamp, add `-silo_tail_packet`
with a single absolute interval such as `-read_intervals 7%8`. FFprobe
still reads through that interval and reports at most one audio or video
packet with a presentation timestamp in range. It excludes cover art.
An empty packet list alone cannot establish whether a file is damaged.

For indexed Matroska or MP4, add `-silo_pq_frame` to request one HEVC
PQ picture from the opening packet buffer. Include stream and frame fields in
the JSON request and leave the streams unfiltered. When the first video
packet cannot establish the frame, run the normal frame probe. Check for
each option individually by requesting the corresponding version fields.
A value of 1 means the option is available.

```bash
ffprobe -v error -show_entries program_version=silo_metadata_first,silo_pq_frame,silo_tail_packet -of json
```

Patch 0015 adds `silo_amd_queue=1` to `libplacebo`. On a compatible
integrated Radeon using Mesa RADV, FFmpeg can render the next frame
while exporting the previous one to VAAPI. The filter keeps one extra
input and output alive. It requires DRM PRIME input, NV12 Vulkan output
and a linear `-vf` chain with a single renderer. It stays off for complex
graphs, frame mixing, frame rate conversion and deinterlacing.

Test the path on a Radeon 780M with
`tests/test_amd_queue.sh /path/to/ffmpeg /dev/dri/renderD128`.
The test switches a Main 10 stream from PQ to HLG and back. It compares
all 24 frames and timestamps with three separate renders. When only the
VAAPI decoder pool changes, a compatible P010 export can keep the
encoder display and the buffered picture. A repeated or earlier timestamp,
a change of size, a new pixel format or a different device still replaces
the graph.

Patch 0016 lets the native VP9 decoder inspect the first visible key
picture in Matroska or MP4 without reconstructing pixels. It still reads
the encoded blocks and coefficients. Large tiled pictures can use up to
four threads during discovery. Superframes, hardware decode and packets
with extra side data keep the usual path.

Patch 0017 counts spectral bits when the AAC encoder compares codebooks
and chooses the coarse steps of the fast quantizer. The final step still
evaluates distortion. Each encoder caches the cube roots of possible
escape values in 32 KiB.

Patch 0018 defers unused transforms on AAC LC tracks with 1,024 samples
per frame. It also initializes the filter banks for spectral band replication
when a stream first needs them. This reduces the work of opening a file
with multiple AAC tracks.

For AAC channel configuration 2, patch 0019 silences the right channel
when a frame carries only a single channel element. A complete pair
keeps both channels even if another element follows. For AAC LC, HE-AAC, Main and LTP,
the decoder discards saved audio when an element returns after a gap
in this mapping. It also handles declared switches between mono and
stereo when the core object type, sample rate and frame length match.
It clears old gain and noise values before SBR smoothing resumes.
A change to parametric stereo alone leaves the mono element active.
The separate error resilient decoder keeps its original behavior.

Patch 0020 lets `scale_cuda` forward a matching frame without loading
a CUDA kernel. Silo can request an output size that tone mapping
already produced. Run `tests/test_cuda_passthrough.sh /path/to/ffmpeg 0`
on an NVIDIA host to verify both passthrough and resizing.

Patch 0021 groups the CUDA kernels for bitmap subtitles, deinterlace
checks and thumbnails in a smaller module. The driver can compile
these conversions without compiling every other format and resize
algorithm on the first run.

The CUDA tone mapper shares the vertical resize kernel across table
widths. Run `tests/test_cuda_tonemap.sh /path/to/reference /path/to/ffmpeg 0`
on the same NVIDIA device to compare pixels at each supported table
width and on the generic path. Both executables need Silo CUDA filters.

Patch 0022 copies the visible picture from an AVC or HEVC NVDEC surface
when the codec crops rows at the top or columns on the left. It handles
chroma aligned NV12 and P010 windows during the existing CUDA copy.
Direct decoder surfaces and `-apply_cropping none` keep their previous
behavior. Run `tests/test_cuda_crop.sh /path/to/ffmpeg 0` to compare
with software decoding on an NVIDIA device.

On Linux amd64, Quick Sync on Gen8 through Gen11 uses the bundled Intel
Media SDK 22.5.4. [Intel has discontinued this runtime](https://github.com/Intel-Media-SDK/MediaSDK/blob/master/README.rst)
and no longer provides security fixes. Newer supported GPUs use the Intel
VPL runtime from Debian.

```bash
# Linux (Debian Trixie release tarball via Docker; dynamically links Trixie media libs, statically links libplacebo and PGO+LTO libx264)
./scripts/build-linux.sh

# Verify clean Debian Trixie runtime dependencies, filter registration, codec regressions, and FFmpeg-linked unit tests
source UPSTREAM.env
docker build --file docker/Dockerfile.release-trixie --target runtime-test \
  --build-arg JELLYFIN_FFMPEG_TAG="$JELLYFIN_FFMPEG_TAG" \
  --build-arg SILO_FFMPEG_VERSION="$SILO_FFMPEG_VERSION" .

# macOS Apple Silicon (arm64 + Metal; requires Xcode with its Metal toolchain, which the
# Command Line Tools alone lack, and the Homebrew formulas
# `./scripts/build-macos.sh --print-brew-deps` lists). Produces a self-contained tarball
# that bundles those libraries and runs without Homebrew.
brew install $(./scripts/build-macos.sh --print-brew-deps)
./scripts/build-macos.sh
```

## Credits

- **Emby ([Emby Compared](https://emby.media/compared/)):** Inspired the unified 3D-LUT HDR tone-mapping and GPU subtitle burn-in approach in this repository, along with the benchmark methodology and the four public 4K HDR test clips used for our measurements. All filter code in `silo-ffmpeg` is an independent implementation.
- **[Deckard FFmpeg](https://github.com/timsoret/deckard-ffmpeg/tree/deckard-9.1-p3):** timsoret's AVX2 chroma correction and H.264 probing work informed patches 0004 and 0005. Patch 0006 adapts the HEVC memory optimization. [NOTICE](NOTICE) records the sources and adaptations.
- **[FFmpeg](https://github.com/FFmpeg/FFmpeg/commit/2df6dab38614c2895367d0ad682edf71bbd64dbe):** Ronald S. Bultje's HEVC flush fix is backported in patch 0003.
- **[jellyfin-ffmpeg](https://github.com/jellyfin/jellyfin-ffmpeg) and [FFmpeg](https://ffmpeg.org):** Base FFmpeg distribution, patch series, and `vf_subtitles.c` subtitle loading.
- **[libplacebo](https://code.videolan.org/videolan/libplacebo):** Reference renderer and LGPL-2.1-or-later HDR color science and tone-mapping math adapted in `src/libavfilter/silo_color.c`.

## License

silo-ffmpeg is licensed the same way as FFmpeg and `jellyfin-ffmpeg`:

- **Source files** in this repository are LGPL-2.1-or-later ([`COPYING.LGPLv2.1`](COPYING.LGPLv2.1)). The HDR color and tone-mapping code is adapted from [libplacebo](https://code.videolan.org/videolan/libplacebo) and the subtitle loading from FFmpeg's `vf_subtitles.c`, both LGPL-2.1-or-later; [`NOTICE`](NOTICE) credits them.
- **Release binaries** are GPL-3.0-or-later ([`COPYING.GPLv3`](COPYING.GPLv3)), because they are built with `--enable-gpl --enable-version3` and link GPL libraries such as libx264 and libx265. Each release tarball includes the license texts of all bundled components and a `SOURCE` file with the exact upstream commits under `share/licenses/silo-ffmpeg/`.

See [`LICENSE.md`](LICENSE.md) for details.
