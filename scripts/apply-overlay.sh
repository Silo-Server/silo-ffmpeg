#!/usr/bin/env bash
# Idempotently apply the Silo FFmpeg filter overlay and codec patches onto a
# patched jellyfin-ffmpeg tree.
# Usage: scripts/apply-overlay.sh <ffmpeg-src-dir>
set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "Usage: $0 <ffmpeg-src-dir>" >&2
    exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FF_SRC="$1"

if [[ ! -f "$FF_SRC/configure" || ! -f "$FF_SRC/libavfilter/Makefile" ]]; then
    echo "Error: $FF_SRC does not look like an FFmpeg source tree" >&2
    exit 1
fi

# 1. Copy all overlay source files into libavfilter/
mkdir -p "$FF_SRC/libavfilter/cuda" "$FF_SRC/libavfilter/opencl" "$FF_SRC/libavfilter/metal"
cp -a "$REPO_ROOT/src/libavfilter/." "$FF_SRC/libavfilter/"

# 2. Idempotently patch configure, libavfilter/Makefile, and libavfilter/allfilters.c
python3 - "$FF_SRC" <<'PY'
import sys, pathlib

ff = pathlib.Path(sys.argv[1])
lavf = ff / "libavfilter"

has_cpu      = (lavf / "vf_silo_tonemap.c").exists()
has_cuda     = (lavf / "vf_silo_tonemap_cuda.c").exists()
has_opencl   = (lavf / "vf_silo_tonemap_opencl.c").exists()
has_vt       = (lavf / "vf_silo_tonemap_vt.m").exists()
has_sub_cu   = (lavf / "vf_silo_subtitles_cuda.c").exists()
has_sub_vt   = (lavf / "vf_silo_subtitles_vt.m").exists()
has_sc_cpu   = (lavf / "vf_silo_scale.c").exists()
has_sc_cuda  = (lavf / "vf_silo_scale_cuda.c").exists()
has_sc_ocl   = (lavf / "vf_silo_scale_opencl.c").exists()
has_sc_vt    = (lavf / "vf_silo_scale_vt.m").exists()

def replace_marked_block(path: pathlib.Path, anchor: str, marker: str, lines: list[str]):
    text = path.read_text()
    start_tag = f"# BEGIN {marker}" if path.name != "allfilters.c" else f"/* BEGIN {marker} */"
    end_tag   = f"# END {marker}"   if path.name != "allfilters.c" else f"/* END {marker} */"
    block = ""
    if lines:
        block = f"{start_tag}\n" + "\n".join(lines) + f"\n{end_tag}\n"
    if start_tag in text:
        pre, rest = text.split(start_tag, 1)
        _, post = rest.split(end_tag + "\n", 1)
        new_text = pre + block + post
    else:
        idx = text.find(anchor)
        if idx < 0:
            raise RuntimeError(f"Anchor {anchor!r} not found in {path}")
        line_end = text.index("\n", idx) + 1
        new_text = text[:line_end] + block + text[line_end:]
    if new_text != text:
        path.write_text(new_text)

# --- configure ---
cfg_deps = []
if has_cpu:
    cfg_deps.append('silo_tonemap_filter_deps="const_nan"')
if has_cuda:
    cfg_deps.append('silo_tonemap_cuda_filter_deps="ffnvcodec const_nan"')
    cfg_deps.append('silo_tonemap_cuda_filter_deps_any="cuda_nvcc cuda_llvm"')
if has_opencl:
    cfg_deps.append('silo_tonemap_opencl_filter_deps="opencl const_nan"')
if has_vt:
    cfg_deps.append('silo_tonemap_vt_filter_deps="metal corevideo videotoolbox const_nan"')
if has_sub_cu:
    cfg_deps.append('silo_subtitles_cuda_filter_deps="ffnvcodec avformat avcodec libass"')
    cfg_deps.append('silo_subtitles_cuda_filter_deps_any="cuda_nvcc cuda_llvm"')
if has_sub_vt:
    cfg_deps.append('silo_subtitles_vt_filter_deps="metal corevideo videotoolbox avformat avcodec libass"')
if has_sc_cpu:
    cfg_deps.append('silo_scale_filter_deps=""')
if has_sc_cuda:
    cfg_deps.append('silo_scale_cuda_filter_deps="ffnvcodec"')
    cfg_deps.append('silo_scale_cuda_filter_deps_any="cuda_nvcc cuda_llvm"')
if has_sc_ocl:
    cfg_deps.append('silo_scale_opencl_filter_deps="opencl"')
if has_sc_vt:
    cfg_deps.append('silo_scale_vt_filter_deps="metal corevideo videotoolbox"')

replace_marked_block(ff / "configure", 'tonemap_opencl_filter_deps=', "SILO_FILTERS_DEPS", cfg_deps)

# --- libavfilter/Makefile ---
mk_lines = []
if has_cpu:
    mk_lines.append("OBJS-$(CONFIG_SILO_TONEMAP_FILTER)           += vf_silo_tonemap.o silo_color.o")
if has_cuda:
    mk_lines.append("OBJS-$(CONFIG_SILO_TONEMAP_CUDA_FILTER)      += vf_silo_tonemap_cuda.o silo_color.o cuda/silo_tonemap.ptx.o cuda/load_helper.o")
if has_opencl:
    mk_lines.append("OBJS-$(CONFIG_SILO_TONEMAP_OPENCL_FILTER)    += vf_silo_tonemap_opencl.o silo_color.o opencl.o opencl/silo_tonemap.o")
if has_vt:
    mk_lines.append("OBJS-$(CONFIG_SILO_TONEMAP_VT_FILTER)        += vf_silo_tonemap_vt.o silo_color.o metal/vf_silo_tonemap_vt.metallib.o metal/utils.o")
if has_sub_cu:
    mk_lines.append("OBJS-$(CONFIG_SILO_SUBTITLES_CUDA_FILTER)    += vf_silo_subtitles_cuda.o cuda/silo_subtitles.ptx.o cuda/load_helper.o")
if has_sub_vt:
    mk_lines.append("OBJS-$(CONFIG_SILO_SUBTITLES_VT_FILTER)      += vf_silo_subtitles_vt.o metal/vf_silo_subtitles_vt.metallib.o metal/utils.o")
if has_sc_cpu:
    mk_lines.append("OBJS-$(CONFIG_SILO_SCALE_FILTER)             += vf_silo_scale.o")
if has_sc_cuda:
    mk_lines.append("OBJS-$(CONFIG_SILO_SCALE_CUDA_FILTER)        += vf_silo_scale_cuda.o cuda/silo_scale.ptx.o cuda/load_helper.o")
if has_sc_ocl:
    mk_lines.append("OBJS-$(CONFIG_SILO_SCALE_OPENCL_FILTER)      += vf_silo_scale_opencl.o opencl.o opencl/silo_scale.o")
if has_sc_vt:
    mk_lines.append("OBJS-$(CONFIG_SILO_SCALE_VT_FILTER)          += vf_silo_scale_vt.o scale_eval.o metal/vf_silo_scale_vt.metallib.o metal/utils.o")

replace_marked_block(lavf / "Makefile", "OBJS-$(CONFIG_TONEMAPX_FILTER)", "SILO_FILTERS_OBJS", mk_lines)

# --- libavfilter/allfilters.c ---
af_lines = []
if has_cpu:
    af_lines.append("extern const FFFilter ff_vf_silo_tonemap;")
if has_cuda:
    af_lines.append("extern const FFFilter ff_vf_silo_tonemap_cuda;")
if has_opencl:
    af_lines.append("extern const FFFilter ff_vf_silo_tonemap_opencl;")
if has_vt:
    af_lines.append("extern const FFFilter ff_vf_silo_tonemap_vt;")
if has_sub_cu:
    af_lines.append("extern const FFFilter ff_vf_silo_subtitles_cuda;")
if has_sub_vt:
    af_lines.append("extern const FFFilter ff_vf_silo_subtitles_vt;")
if has_sc_cpu:
    af_lines.append("extern const FFFilter ff_vf_silo_scale;")
if has_sc_cuda:
    af_lines.append("extern const FFFilter ff_vf_silo_scale_cuda;")
if has_sc_ocl:
    af_lines.append("extern const FFFilter ff_vf_silo_scale_opencl;")
if has_sc_vt:
    af_lines.append("extern const FFFilter ff_vf_silo_scale_vt;")

replace_marked_block(lavf / "allfilters.c", "extern const FFFilter ff_vf_tonemapx;", "SILO_FILTERS_DECL", af_lines)

print(
    f"Overlay applied to {ff}: "
    f"cpu={has_cpu} cuda={has_cuda} opencl={has_opencl} vt={has_vt} "
    f"sub_cu={has_sub_cu} sub_vt={has_sub_vt} "
    f"sc_cpu={has_sc_cpu} sc_cuda={has_sc_cuda} sc_ocl={has_sc_ocl} sc_vt={has_sc_vt}"
)
PY

# 3. Idempotently apply upstream codec/core patches in deterministic sorted order
if [[ -d "$REPO_ROOT/patches" ]]; then
    while IFS= read -r patch_file; do
        [[ -z "$patch_file" ]] && continue
        patch_name="$(basename "$patch_file")"
        if patch -d "$FF_SRC" -p1 --dry-run -R -s -f < "$patch_file" >/dev/null 2>&1; then
            echo "Patch already applied (skipping): $patch_name"
        else
            echo "Applying patch: $patch_name"
            patch -d "$FF_SRC" -p1 -t -N < "$patch_file"
        fi
    done < <(find "$REPO_ROOT/patches" -maxdepth 1 -type f -name '*.patch' | LC_ALL=C sort)
fi
