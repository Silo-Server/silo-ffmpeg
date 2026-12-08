#!/usr/bin/env bash
# Reproducible Linux release build for Silo FFmpeg via Docker (Debian Trixie).
# The resulting tarball installs under /opt/silo-ffmpeg and dynamically links
# against Debian Trixie system media libraries (see docker/Dockerfile.release-trixie).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$REPO_ROOT/UPSTREAM.env"

ARCH="${TARGETARCH:-amd64}"
# Commit recorded in the tarball's share/licenses/silo-ffmpeg/SOURCE manifest.
if [[ -z "${SILO_FFMPEG_COMMIT:-}" ]]; then
    SILO_FFMPEG_COMMIT="$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || true)"
    if [[ -n "$SILO_FFMPEG_COMMIT" && -n "$(git -C "$REPO_ROOT" status --porcelain 2>/dev/null)" ]]; then
        SILO_FFMPEG_COMMIT="${SILO_FFMPEG_COMMIT}-dirty"
    fi
fi
OUT_DIR="${OUT_DIR:-$REPO_ROOT/dist}"
mkdir -p "$OUT_DIR"

DOCKER_BUILDKIT=1 docker build \
    --platform "linux/${ARCH}" \
    --file "$REPO_ROOT/docker/Dockerfile.release-trixie" \
    --build-arg "TARGETARCH=${ARCH}" \
    --build-arg "JELLYFIN_FFMPEG_TAG=${JELLYFIN_FFMPEG_TAG}" \
    --build-arg "SILO_FFMPEG_VERSION=${SILO_FFMPEG_VERSION}" \
    --build-arg "SILO_FFMPEG_COMMIT=${SILO_FFMPEG_COMMIT}" \
    --target artifact \
    --output "type=local,dest=${OUT_DIR}/stage-${ARCH}" \
    "$REPO_ROOT"

BIN="${OUT_DIR}/stage-${ARCH}/opt/silo-ffmpeg/bin/ffmpeg"
if [[ ! -x "$BIN" ]]; then
    echo "Error: expected built binary at $BIN" >&2
    exit 1
fi

if command -v file >/dev/null 2>&1; then
    BIN_INFO="$(file "$BIN")"
    case "$ARCH" in
        amd64) EXPECTED_ARCH="x86-64" ;;
        arm64) EXPECTED_ARCH="ARM aarch64" ;;
        *)     EXPECTED_ARCH="" ;;
    esac
    if [[ -n "$EXPECTED_ARCH" && "$BIN_INFO" != *"$EXPECTED_ARCH"* ]]; then
        echo "Error: binary arch mismatch for TARGETARCH=$ARCH: $BIN_INFO" >&2
        exit 1
    fi
fi

TARBALL="${OUT_DIR}/silo-ffmpeg-${SILO_FFMPEG_VERSION}-linux-${ARCH}.tar.gz"
tar --sort=name --mtime='UTC 2026-01-01' --owner=0 --group=0 --numeric-owner \
    -C "${OUT_DIR}/stage-${ARCH}/opt" -cf - silo-ffmpeg | gzip -n > "$TARBALL"
(cd "$OUT_DIR" && sha256sum "$(basename "$TARBALL")" > "$(basename "$TARBALL").sha256")
rm -rf "${OUT_DIR}/stage-${ARCH}"
echo "Packaged: $TARBALL"
