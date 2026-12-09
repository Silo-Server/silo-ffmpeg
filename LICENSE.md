# License

silo-ffmpeg follows the licensing of FFmpeg and
[jellyfin-ffmpeg](https://github.com/jellyfin/jellyfin-ffmpeg).

## Source files

The source files and patches in this repository (`src/`, `patches/`, `tests/`) are
licensed under the GNU Lesser General Public License version 2.1 or later (LGPL v2.1+),
the same license FFmpeg and the jellyfin-ffmpeg patches use. Read the file
`COPYING.LGPLv2.1` for details. Each file states its license with an
`SPDX-License-Identifier` line.

Some of these files are adapted from other LGPL v2.1+ projects and keep their
notices:

- The HDR color, tone-mapping, and gamut-mapping code (`silo_color.c`,
  `silo_color.h`, `vf_silo_tonemap.c`, `cuda/silo_tonemap.cu`,
  `metal/vf_silo_tonemap_vt.metal`, `opencl/silo_tonemap.cl`) is adapted from
  [libplacebo](https://code.videolan.org/videolan/libplacebo).
- The libass and libavformat subtitle loading (`silo_sub_lavf.h`,
  `vf_silo_subtitles_cuda.c`, `vf_silo_subtitles_vt.m`) is adapted from
  FFmpeg's `libavfilter/vf_subtitles.c`.

[NOTICE](NOTICE) lists these sources and their copyright holders.

## Release binaries

The release builds configure FFmpeg with `--enable-gpl --enable-version3` and
link GPL libraries such as libx264 and libx265, so the `ffmpeg` and `ffprobe`
binaries in each release are licensed under the GNU General Public License
version 3 or later (GPL v3+). Read the file `COPYING.GPLv3` for details.

Each release tarball carries these license texts, the notices of the bundled
third-party components, and a `SOURCE` file that names the exact commits it was
built from, under `share/licenses/silo-ffmpeg/`.
