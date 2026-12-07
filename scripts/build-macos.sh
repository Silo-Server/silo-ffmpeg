#!/usr/bin/env bash
# Reproducible macOS Apple Silicon (arm64 + Metal) build for Silo FFmpeg.
# Requires Xcode CLT / Xcode (for xcrun metal / metallib) and Homebrew media libraries.
# Output binaries install into PREFIX_DIR/bin and dynamically link against Homebrew dylibs.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$REPO_ROOT/UPSTREAM.env"

WORK_DIR="${1:-$REPO_ROOT/build-macos}"
SRC_DIR="$WORK_DIR/src"
BUILD_DIR="$WORK_DIR/build"
PREFIX_DIR="${PREFIX_DIR:-$WORK_DIR/dist}"

mkdir -p "$WORK_DIR"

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
                patch -p1 < "debian/patches/$p"
            done < debian/patches/series
        fi
    )
fi

"$REPO_ROOT/scripts/apply-overlay.sh" "$SRC_DIR"

mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

BREW_PREFIX="$(brew --prefix)"
export PKG_CONFIG_PATH="$BREW_PREFIX/lib/pkgconfig:$BREW_PREFIX/share/pkgconfig:${PKG_CONFIG_PATH:-}"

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
    --enable-opencl \
    --enable-libass \
    --enable-libfreetype \
    --enable-libfribidi \
    --enable-libfontconfig \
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
    --enable-gnutls \
    --extra-cflags="-I$BREW_PREFIX/include" \
    --extra-ldflags="-L$BREW_PREFIX/lib"

NCPU="$(sysctl -n hw.ncpu)"
make -j"$NCPU" install
echo "Installed: $PREFIX_DIR/bin/ffmpeg and $PREFIX_DIR/bin/ffprobe"
