# silo-ffmpeg

High-performance FFmpeg distribution for [Silo](https://siloserver.org), structured as a clean overlay and first-party filter suite on top of pinned `jellyfin-ffmpeg` (`v8.1.3-2`).

## Architecture

- **Clean overlay on `jellyfin-ffmpeg`:** Upstream `jellyfin-ffmpeg` is fetched at the pinned tag in [`UPSTREAM.env`](UPSTREAM.env), its Debian patch series is applied, and [`scripts/apply-overlay.sh`](scripts/apply-overlay.sh) overlays Silo's filters and registers them in `configure`, `libavfilter/Makefile`, and `libavfilter/allfilters.c`.
- **Single-source HDR color science ([`src/libavfilter/silo_color.h`](src/libavfilter/silo_color.h), [`src/libavfilter/silo_color.c`](src/libavfilter/silo_color.c)):**
  - ITU-R BT.2408 (203-nit SDR reference white, 1000:1 SDR contrast, BT.1886 black-scaled output)
  - ITU-R BT.2100 PQ EOTF and HLG OOTF (with display-adaptive system gamma and black-level lift)
  - Perceptual IPT tone mapping with gamut-volume saturation preservation and perceptual gamut mapping
  - Dolby Vision Profile 5 & single-layer Profile 8 RPU reshaping (piecewise polynomial + 2nd/3rd-order MMR) and dynamic L1 CIE Y luminance
  - HDR10+ (SMPTE ST 2094-40) dynamic scene-max/avg and Bezier OOTF tone mapping
  - All 12 tone-mapping curves: `bt2390`, `spline`, `bt2446a`, `st2094-40`, `st2094-10`, `hable`, `mobius`, `reinhard`, `gamma`, `linear`, `clip`, `none`
- **Unified FFmpeg bridge ([`src/libavfilter/silo_ff_common.h`](src/libavfilter/silo_ff_common.h)):** Consistent options across all tone-mapping filters (`tonemap`, `gamut_mode`, `quality=fast|balanced|high|ultra`, `lut_size`, `w`/`h` optional fused scaling, `t`/`m`/`p`/`r`, `apply_dovi`, `apply_hdr10p`, `dither`, `peak`, `param`).
- **Quality presets for the fused resize (`w`/`h`):** `high` (default) and `ultra` resize with a separable Mitchell-Netravali filter and, for Dolby Vision, apply the RPU reshaping at source resolution before resizing. `balanced` resizes with an anti-aliased triangle filter, tone-maps through the 3D LUT, and resizes Dolby Vision before reshaping: less work per frame at lower accuracy (on `silo_tonemap_vt`, and on `silo_tonemap_cuda` for reductions beyond 8:1, it behaves like `high`). `fast` uses a smaller LUT and skips the Mitchell resize.

## Filters

| Filter | Backend | Highlights |
|---|---|---|
| `silo_tonemap_cuda` | NVIDIA CUDA (Clang `--enable-cuda-llvm`, GPL-redistributable) | On-GPU 65³ 3D LUT generation + 16-slot LRU cache, 32-bit linear-residual luma + algebraically companded chroma `RGBA8` LUT (`high`/`fast`) or 64-bit `RGBA16F` (`ultra`), zero per-frame `cuTexObjectCreate`, coalesced 4×2 block kernels, fused optional downscale (`w`/`h`). |
| `silo_tonemap` | CPU SIMD (runtime-dispatched AVX-512, AVX2, ARM64 NEON, scalar) | Slice-threaded ITU-R legal-aligned Q15 3D LUT (`65³` `high`, `39³` `fast`) + 16-slot LRU cache, pure-integer tetrahedral interpolation, fused optional downscale (`w`/`h`). |
| `silo_tonemap_vt` | Apple Silicon Metal + VideoToolbox | Zero-copy `IOSurface` (`P010` → 8-bit `NV12`), on-GPU `RGB10A2Unorm` 3D LUT + 16-slot LRU cache, 4-slot pipelined command ring, 6-sample UV-reuse 4×2 compute kernel, fused optional downscale (`w`/`h`). |
| `silo_tonemap_opencl` | OpenCL 1.2+ (Intel Arc / VAAPI / QSV, AMD, NVIDIA) | Portable on-GPU 3D LUT generation via `clEnqueueCopyBufferToImage` (no `cl_khr_3d_image_writes` required), 16-slot LRU cache, explicit queue sync for VAAPI/QSV interop, fused optional downscale (`w`/`h`) with Intel media block-IO kernels (`cl_intel_media_block_io`, `block_io=1` default) where the device and resize ratio allow, sampler kernels otherwise. |
| `silo_subtitles_cuda` | CUDA + `libavformat`/`libavcodec`/`libass` | Drop-in `subtitles=` replacement for CUDA `NV12`/`P010`/`YUV420P` frames (`.mks` staged tracks, `.mkv`/`.mp4` with `si=N`, embedded font attachments, `.ass`/`.ssa`/`.srt`/`.vtt`, `fontsdir`, `charenc`, `force_style`). Zero GPU work when no subtitle is visible; zero CPU re-pack/PCIe upload when `detect_change == 0`; 32×32 tile-binned compositing. |
| `silo_subtitles_vt` | Apple Metal + `libavformat`/`libavcodec`/`libass` | Drop-in `subtitles=` replacement for VideoToolbox `NV12`/`P010` `IOSurface` frames with 16×16 tile-binned dirty-rect Metal compositing and zero full-frame CPU roundtrips. |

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

## Building & Verification

```bash
# Linux (Debian Trixie release tarball via Docker; dynamically links Trixie media libs, statically links libplacebo)
./scripts/build-linux.sh

# Verify clean Debian Trixie runtime dependencies, filter registration, and FFmpeg-linked unit tests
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
- **[jellyfin-ffmpeg](https://github.com/jellyfin/jellyfin-ffmpeg) and [FFmpeg](https://ffmpeg.org):** Base FFmpeg distribution, patch series, and `vf_subtitles.c` subtitle loading.
- **[libplacebo](https://code.videolan.org/videolan/libplacebo):** Reference renderer and LGPL-2.1-or-later HDR color science and tone-mapping math adapted in `src/libavfilter/silo_color.c`.

## License

silo-ffmpeg is licensed the same way as FFmpeg and `jellyfin-ffmpeg`:

- **Source files** in this repository are LGPL-2.1-or-later ([`COPYING.LGPLv2.1`](COPYING.LGPLv2.1)). The HDR color and tone-mapping code is adapted from [libplacebo](https://code.videolan.org/videolan/libplacebo) and the subtitle loading from FFmpeg's `vf_subtitles.c`, both LGPL-2.1-or-later; [`NOTICE`](NOTICE) credits them.
- **Release binaries** are GPL-3.0-or-later ([`COPYING.GPLv3`](COPYING.GPLv3)), because they are built with `--enable-gpl --enable-version3` and link GPL libraries such as libx264 and libx265. Each release tarball includes the license texts of all bundled components and a `SOURCE` file with the exact upstream commits under `share/licenses/silo-ffmpeg/`.

See [`LICENSE.md`](LICENSE.md) for details.
