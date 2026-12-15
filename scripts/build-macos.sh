#!/usr/bin/env bash
# Release build for Silo FFmpeg on macOS Apple Silicon (arm64 + Metal).
# Requires Xcode with its Metal toolchain (xcrun metal / metallib; the Command Line
# Tools alone lack it) and the Homebrew media libraries listed in MACOS_BREW_DEPS below.
#
# FFmpeg's own libraries link statically. The Homebrew libraries it uses are copied
# into the tarball's lib/ directory and rewritten to load from there, so the tarball
# runs on a Mac without Homebrew and keeps working when Homebrew upgrades.
# Output: OUT_DIR/silo-ffmpeg-<version>-macos-arm64.tar.gz and its .sha256. The tarball
# holds one silo-ffmpeg/ directory with bin/, lib/ and share/licenses/silo-ffmpeg/.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$REPO_ROOT/UPSTREAM.env"

# Homebrew formulas the configure flags below need (CI installs these).
MACOS_BREW_DEPS="pkgconf x264 x265 libass freetype fribidi harfbuzz dav1d zimg opus lame libvorbis libvpx webp"
if [[ "${1:-}" == "--print-brew-deps" ]]; then
    echo "$MACOS_BREW_DEPS"
    exit 0
fi

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
    echo "Error: build-macos.sh runs on an Apple Silicon Mac" >&2
    exit 1
fi

WORK_DIR="${1:-$REPO_ROOT/build-macos}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/dist}"
# The oldest macOS our own code targets. Bundled Homebrew libraries can raise it;
# the packaging step records the highest minimum among all files in the tarball.
export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-14.0}"

# Commit recorded in the tarball's share/licenses/silo-ffmpeg/SOURCE manifest.
if [[ -z "${SILO_FFMPEG_COMMIT:-}" ]]; then
    SILO_FFMPEG_COMMIT="$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || true)"
    if [[ -n "$SILO_FFMPEG_COMMIT" && -n "$(git -C "$REPO_ROOT" status --porcelain 2>/dev/null)" ]]; then
        SILO_FFMPEG_COMMIT="${SILO_FFMPEG_COMMIT}-dirty"
    fi
fi

mkdir -p "$WORK_DIR" "$OUT_DIR"
# Absolute paths: the build changes directory before it writes the tarball.
WORK_DIR="$(cd "$WORK_DIR" && pwd)"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"
SRC_DIR="$WORK_DIR/src"
BUILD_DIR="$WORK_DIR/build"
PREFIX_DIR="$WORK_DIR/prefix"

if [[ ! -d "$SRC_DIR/.git" ]]; then
    echo "Cloning jellyfin-ffmpeg ${JELLYFIN_FFMPEG_TAG}..."
    git clone --depth 1 --branch "${JELLYFIN_FFMPEG_TAG}" \
        https://github.com/jellyfin/jellyfin-ffmpeg.git "$SRC_DIR"
    (
        cd "$SRC_DIR"
        if command -v quilt >/dev/null 2>&1; then
            QUILT_PATCHES=debian/patches quilt push -a
        else
            while IFS= read -r p; do
                [[ -z "$p" || "$p" == \#* ]] && continue
                # -E removes files a patch empties, as quilt does (a patch moves
                # vf_transpose_vt.c to vf_transpose_vt.m, for example).
                patch -p1 -E < "debian/patches/$p"
            done < debian/patches/series
        fi
    )
fi

"$REPO_ROOT/scripts/apply-overlay.sh" "$SRC_DIR"

mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

BREW_PREFIX="$(brew --prefix)"
export PKG_CONFIG_PATH="$BREW_PREFIX/lib/pkgconfig:$BREW_PREFIX/share/pkgconfig:${PKG_CONFIG_PATH:-}"

# TLS uses macOS Secure Transport and the system trust store rather than GnuTLS.
# libass renders with CoreText on macOS, so no fontconfig (which would look for its
# configuration under the Homebrew prefix).
"$SRC_DIR/configure" \
    --prefix="$PREFIX_DIR" \
    --extra-version="Silo-${SILO_FFMPEG_VERSION}" \
    --disable-doc \
    --disable-ffplay \
    --disable-debug \
    --enable-gpl \
    --enable-version3 \
    --enable-metal \
    --enable-videotoolbox \
    --enable-audiotoolbox \
    --enable-securetransport \
    --enable-opencl \
    --enable-libass \
    --enable-libfreetype \
    --enable-libfribidi \
    --enable-libharfbuzz \
    --enable-libdav1d \
    --enable-libzimg \
    --enable-libx264 \
    --enable-libx265 \
    --enable-libopus \
    --enable-libmp3lame \
    --enable-libvorbis \
    --enable-libvpx \
    --enable-libwebp \
    --disable-libxcb \
    --disable-xlib \
    --disable-sdl2 \
    --disable-lzma \
    --extra-cflags="-I$BREW_PREFIX/include -mmacosx-version-min=$MACOSX_DEPLOYMENT_TARGET" \
    --extra-ldflags="-L$BREW_PREFIX/lib -mmacosx-version-min=$MACOSX_DEPLOYMENT_TARGET -Wl,-headerpad_max_install_names"

NCPU="$(sysctl -n hw.ncpu)"
rm -rf "$PREFIX_DIR"
make -j"$NCPU" install

# --- Package a self-contained tarball -------------------------------------------------

STAGE_ROOT="$WORK_DIR/stage"
STAGE="$STAGE_ROOT/silo-ffmpeg"
LIC="$STAGE/share/licenses/silo-ffmpeg"
rm -rf "$STAGE_ROOT"
mkdir -p "$STAGE/bin" "$STAGE/lib" "$LIC"
cp "$PREFIX_DIR/bin/ffmpeg" "$PREFIX_DIR/bin/ffprobe" "$STAGE/bin/"
chmod 0755 "$STAGE/bin/ffmpeg" "$STAGE/bin/ffprobe"

# system_dep reports whether a load command names a library macOS provides.
system_dep() {
    [[ "$1" == /usr/lib/* || "$1" == /System/* ]]
}

# deps prints the libraries a Mach-O file loads, skipping its own install name.
deps() {
    otool -L "$1" | tail -n +2 | awk '{print $1}' | grep -vxF "$(otool -D "$1" | tail -n +2)" || true
}

# resolve_dep turns a load command from file $2 into a path on this Mac.
resolve_dep() {
    local dep="$1" from="$2"
    case "$dep" in
        @loader_path/*) echo "$(dirname "$(realpath "$from")")/${dep#@loader_path/}" ;;
        @rpath/*)
            local rpath
            while read -r rpath; do
                rpath="${rpath/@loader_path/$(dirname "$(realpath "$from")")}"
                if [[ -f "$rpath/${dep#@rpath/}" ]]; then
                    echo "$rpath/${dep#@rpath/}"
                    return
                fi
            done < <(otool -l "$from" | awk '/LC_RPATH/{getline; getline; print $2}')
            echo "Error: cannot resolve $dep from $from" >&2
            return 1
            ;;
        /*) echo "$dep" ;;
        *)
            echo "Error: unexpected load command $dep in $from" >&2
            return 1
            ;;
    esac
}

# Copy every non-system library the binaries load, transitively, into lib/ under the
# basename of the name it is loaded by, and point each load command at the copy.
# State lives in files because macOS ships bash 3.2, which has no associative arrays.
MAP="$WORK_DIR/bundle-map"   # MAP/<basename> holds the original path of a bundled copy
rm -rf "$MAP" && mkdir -p "$MAP"
QUEUE="$WORK_DIR/bundle-queue"
printf '%s\n' "$STAGE/bin/ffmpeg" "$STAGE/bin/ffprobe" > "$QUEUE"
while [[ -s "$QUEUE" ]]; do
    file="$(head -1 "$QUEUE")"
    tail -n +2 "$QUEUE" > "$QUEUE.next" && mv "$QUEUE.next" "$QUEUE"
    case "$file" in
        "$STAGE/bin/"*) prefix="@executable_path/../lib"; origin="$file" ;;
        *) prefix="@loader_path"; origin="$(cat "$MAP/$(basename "$file")")" ;;
    esac
    for dep in $(deps "$origin"); do
        system_dep "$dep" && continue
        real="$(realpath "$(resolve_dep "$dep" "$origin")")"
        base="$(basename "$dep")"
        if [[ ! -f "$MAP/$base" ]]; then
            echo "$real" > "$MAP/$base"
            cp "$real" "$STAGE/lib/$base"
            chmod 0644 "$STAGE/lib/$base"
            install_name_tool -id "@rpath/$base" "$STAGE/lib/$base" 2>/dev/null
            echo "$STAGE/lib/$base" >> "$QUEUE"
        elif [[ "$(cat "$MAP/$base")" != "$real" ]]; then
            echo "Error: two different libraries named $base: $(cat "$MAP/$base") and $real" >&2
            exit 1
        fi
        install_name_tool -change "$dep" "$prefix/$base" "$file" 2>/dev/null
    done
    # Drop Homebrew rpaths so nothing can load from the Homebrew prefix.
    for rpath in $(otool -l "$file" | awk '/LC_RPATH/{getline; getline; print $2}'); do
        install_name_tool -delete_rpath "$rpath" "$file" 2>/dev/null
    done
done

# The Homebrew kegs the bundled libraries came from (formula and version), for licenses.
KEGS="$(cat "$MAP"/* | sed -nE "s#^$BREW_PREFIX/Cellar/([^/]+)/([^/]+)/.*#\\1 \\2#p" | sort -u)"

# install_name_tool invalidates signatures, and arm64 macOS runs only signed code.
for f in "$STAGE"/lib/*.dylib "$STAGE"/bin/*; do
    codesign --force --sign - "$f"
done

# Every load command must now name the system or the tarball itself.
for f in "$STAGE"/lib/*.dylib "$STAGE"/bin/*; do
    if otool -L "$f" | tail -n +2 | awk '{print $1}' | grep -vE '^(/usr/lib/|/System/|@executable_path/\.\./lib/|@loader_path/|@rpath/)'; then
        echo "Error: $f still loads a library from outside the tarball" >&2
        exit 1
    fi
done

# The highest minimum macOS version among the binaries and bundled libraries.
MIN_MACOS="$(for f in "$STAGE"/lib/*.dylib "$STAGE"/bin/*; do
    otool -l "$f" | awk '/LC_BUILD_VERSION/{b=1} b&&/minos/{print $2; b=0}'
done | sort -t. -k1,1n -k2,2n -k3,3n | tail -1)"

# Run the bundled binary with Homebrew out of reach to prove it loads only its own copies.
FILTERS="$(env -i PATH=/usr/bin:/bin DYLD_FALLBACK_LIBRARY_PATH=/nonexistent "$STAGE/bin/ffmpeg" -hide_banner -filters)"
for f in silo_tonemap silo_tonemap_vt silo_subtitles_vt silo_tonemap_opencl silo_scale silo_scale_vt silo_scale_opencl subtitles zscale; do
    if ! grep -qE "^ [^ ]+ $f " <<<"$FILTERS"; then
        echo "Error: the packaged ffmpeg does not list the $f filter" >&2
        exit 1
    fi
done
VT_HELP="$(env -i PATH=/usr/bin:/bin DYLD_FALLBACK_LIBRARY_PATH=/nonexistent "$STAGE/bin/ffmpeg" -hide_banner -h encoder=h264_videotoolbox)"
for opt in -vbr -lookahead -vbv_buf_dur; do
    if ! grep -q -- "$opt" <<<"$VT_HELP"; then
        echo "Error: packaged h264_videotoolbox does not expose $opt" >&2
        exit 1
    fi
done
env -i PATH=/usr/bin:/bin "$STAGE/bin/ffprobe" -hide_banner -version >/dev/null

# Test the staged binaries before packaging, in both CI and tagged releases.
flags=$(PKG_CONFIG_PATH="$PREFIX_DIR/lib/pkgconfig:$PKG_CONFIG_PATH" \
    pkg-config --cflags --libs libavformat libavcodec libavutil)
read -r -a ffmpeg_flags <<< "$flags"
cc -std=c11 -Wall -Wextra -Werror "$REPO_ROOT/tests/test_decoders.c" "${ffmpeg_flags[@]}" \
    -L"$BREW_PREFIX/lib" -o "$BUILD_DIR/test_decoders"
bash "$REPO_ROOT/tests/test_ffmpeg_patches.sh" \
    "$STAGE/bin/ffmpeg" "$STAGE/bin/ffprobe" "$BUILD_DIR/test_decoders"

# Licenses: Silo FFmpeg's own, then each bundled Homebrew library's.
cp "$REPO_ROOT/LICENSE.md" "$REPO_ROOT/NOTICE" "$REPO_ROOT/COPYING.GPLv3" "$REPO_ROOT/COPYING.LGPLv2.1" "$LIC/"
while read -r keg version; do
    [[ -z "$keg" ]] && continue
    dest="$LIC/$keg"
    mkdir -p "$dest"
    found=0
    for lf in "$BREW_PREFIX/Cellar/$keg/$version"/{COPYING,COPYRIGHT,LICENSE,LICENCE,NOTICE,*GPL}*; do
        [[ -f "$lf" ]] || continue
        cp "$lf" "$dest/"
        found=1
    done
    if ((found == 0)); then
        echo "Error: no license file found in the $keg keg" >&2
        exit 1
    fi
done <<<"$KEGS"
{
    echo "silo-ffmpeg ${SILO_FFMPEG_VERSION} ${SILO_FFMPEG_COMMIT:-unknown}"
    echo "jellyfin-ffmpeg ${JELLYFIN_FFMPEG_TAG} $(git -C "$SRC_DIR" rev-parse HEAD)"
    echo "macos-minimum ${MIN_MACOS}"
    echo "built-on macOS $(sw_vers -productVersion), $(xcodebuild -version 2>/dev/null | head -1 || echo 'Command Line Tools')"
    echo "Bundled Homebrew libraries (formula version):"
    sed 's/^/  /' <<<"$KEGS"
} > "$LIC/SOURCE"

TARBALL="$OUT_DIR/silo-ffmpeg-${SILO_FFMPEG_VERSION}-macos-arm64.tar.gz"
COPYFILE_DISABLE=1 tar --uid 0 --gid 0 --no-xattrs -C "$STAGE_ROOT" -cf - silo-ffmpeg | gzip -n > "$TARBALL"
(cd "$OUT_DIR" && shasum -a 256 "$(basename "$TARBALL")" > "$(basename "$TARBALL").sha256")
echo "Packaged: $TARBALL (macOS ${MIN_MACOS} or later)"
cat "$LIC/SOURCE"
