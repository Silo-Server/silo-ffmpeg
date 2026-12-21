// SPDX-License-Identifier: LGPL-2.1-or-later
// Compare AAC trial bit counts against the full rate and distortion path.
#include <stdio.h>
#include "libavutil/avassert.h"
#include "libavcodec/aacenc_quantization.h"

static int check_band(AACEncContext *s, int sf, int size)
{
    static const float values[] = {
        0, 1, -2, 0, 3, -4, 7, -8, 10, -16, 30, -39, 40, -41, 1024, -4096,
        165139.984375f, -165140, 165141, 0,
    };
    const float iq = ff_aac_pow2sf_tab[POW_SF2_ZERO + sf - SCALE_ONE_POS + SCALE_DIV_512];
    DECLARE_ALIGNED(32, float, in)[96];
    DECLARE_ALIGNED(32, float, scaled)[96];

    for (int i = 0; i < 96; i++)
        in[i] = values[(i + sf) % FF_ARRAY_ELEMS(values)] * iq;
    s->aacdsp.abs_pow34(scaled, in, 96);
    for (int cb = ZERO_BT; cb <= INTENSITY_BT; cb++) {
        int actual, expected = -1;
        if (cb == RESERVED_BT)
            continue;
        ff_quantize_and_encode_band_cost(s, NULL, in, NULL, scaled, size, sf,
                                         cb, 0.0f, INFINITY, &expected, NULL);
        actual = quantize_band_cost_bits(s, in, scaled, size, sf, cb);
        if (actual != expected) {
            fprintf(stderr, "AAC codebook %d scale %d size %d got %d bits, expected %d\n",
                    cb, sf, size, actual, expected);
            return 1;
        }
    }
    return 0;
}

int main(void)
{
    const AVCodec *codec = avcodec_find_encoder_by_name("aac");
    AVCodecContext *ctx = avcodec_alloc_context3(codec);
    int result = 1;

    if (!ctx || !codec)
        goto done;
    ctx->sample_fmt = AV_SAMPLE_FMT_FLTP;
    ctx->sample_rate = 48000;
    ctx->bit_rate = 192000;
    ctx->time_base = (AVRational){ 1, ctx->sample_rate };
    av_channel_layout_default(&ctx->ch_layout, 2);
    if (avcodec_open2(ctx, codec, NULL) < 0)
        goto done;
    // A wrong escape value changes distortion without changing its bit count.
    AACEncContext *s = ctx->priv_data;
    for (int c = 16; c < 1 << 13; c++) {
        if (s->escape_cbrt[c] != cbrtf(c)) {
            fprintf(stderr, "AAC escape cube root differs for %d\n", c);
            goto done;
        }
    }
    for (int sf = 60; sf <= 219; sf += 7)
        for (int size = 4; size <= 96; size += 4)
            if (check_band(s, sf, size))
                goto done;
    result = 0;
done:
    avcodec_free_context(&ctx);
    return result;
}
