// SPDX-License-Identifier: LGPL-2.1-or-later
// Rawvideo omits row padding. Exercise the two chroma functions directly.
#include <stdio.h>
#include <string.h>
#include "libavutil/cpu.h"
#include "libswscale/swscale_internal.h"

static int check_row(enum AVPixelFormat format, int flags)
{
    const uint8_t dither[] = { 0, 64, 16, 80, 96, 32, 112, 48 };
    const int16_t filter[] = { 1024, 3072 };
    int16_t a[32], b[32];
    const int16_t *u[] = { a, b }, *v[] = { b, a };
    uint8_t expected[64], actual[64];
    SwsContext *sws = sws_alloc_context();
    if (!sws)
        return 1;
    sws->dst_format = format;
    if (sws_init_context(sws, NULL, NULL) < 0) {
        sws_freeContext(sws);
        return 1;
    }

    SwsInternal *c = sws_internal(sws);
    av_force_cpu_flags(0);
    ff_sws_init_scale(c);
    yuv2interleavedX_fn scalar = c->yuv2nv12cX;
    av_force_cpu_flags(flags & ~AV_CPU_FLAG_AVXSLOW);
    ff_sws_init_scale(c);
    yuv2interleavedX_fn avx2 = c->yuv2nv12cX;
    av_force_cpu_flags(flags);
    sws_freeContext(sws);
    if (!scalar || !avx2 || scalar == avx2) {
        fprintf(stderr, "Missing AVX2 chroma function for %s\n", av_get_pix_fmt_name(format));
        return 1;
    }

    for (int i = 0; i < 32; i++) {
        a[i] = 1000 + 37 * i;
        b[i] = 9000 - 53 * i;
    }
    // All partial blocks, including 31 samples (16 + 8 + 4 + 2 + 1).
    for (int width = 1; width <= 32; width++) {
        memset(expected, 0xa5, sizeof(expected));
        memset(actual, 0xa5, sizeof(actual));
        scalar(format, dither, filter, 2, u, v, expected, width);
        avx2(format, dither, filter, 2, u, v, actual, width);
        for (int i = 0; i < 64; i++) {
            if (actual[i] != (i < 2 * width ? expected[i] : 0xa5)) {
                fprintf(stderr, "%s width %d: %s differs at byte %d\n",
                        av_get_pix_fmt_name(format), width, i < 2 * width ? "pixel" : "padding", i);
                return 1;
            }
        }
    }
    return 0;
}

int main(void)
{
    int flags = av_get_cpu_flags();
    if (!(flags & AV_CPU_FLAG_AVX2)) {
        puts("Skipping AVX2 chroma test on a CPU without AVX2");
        return 0;
    }
    if (check_row(AV_PIX_FMT_NV12, flags) || check_row(AV_PIX_FMT_NV21, flags))
        return 1;
    puts("AVX2 NV12 and NV21 pixels and padding passed for widths 1 through 32");
    return 0;
}
