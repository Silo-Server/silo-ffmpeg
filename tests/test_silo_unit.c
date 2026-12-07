/*
 * Unit tests for Silo FFmpeg core color science, ABI layout, scale dimension
 * resolution, option validation, and SRT->ASS conversion.
 *
 * Standalone build (color core + ABI):
 *   gcc -std=c11 -O2 -Wall -Wextra -Werror -Isrc/libavfilter \
 *       src/libavfilter/silo_color.c tests/test_silo_unit.c -lm -o test_silo_unit
 *
 * Full FFmpeg-header build (also tests silo_ff_common.h and silo_srt.h):
 *   gcc -std=c11 -O2 -Wall -Wextra -Werror -DSILO_UNIT_WITH_FFMPEG \
 *       -I<ffmpeg-root> -Isrc/libavfilter \
 *       src/libavfilter/silo_color.c tests/test_silo_unit.c \
 *       -L<ffmpeg-lib> -lavutil -lm -o test_silo_unit
 *
 * Copyright (c) 2026 Silo Contributors
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "silo_color.h"

#ifdef SILO_UNIT_WITH_FFMPEG
#include "silo_ff_common.h"
#include "silo_srt.h"
#endif

static int g_failures = 0;

#define EXPECT(cond, msg, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        g_failures++; \
    } \
} while (0)

static void test_abi_layout(void)
{
    EXPECT(sizeof(SiloDoviComp) == 856,
           "sizeof(SiloDoviComp)=%zu != 856", sizeof(SiloDoviComp));
    EXPECT(sizeof(SiloDoviParams) == 2688,
           "sizeof(SiloDoviParams)=%zu != 2688", sizeof(SiloDoviParams));
    EXPECT(sizeof(SiloColorResolved) == 5192,
           "sizeof(SiloColorResolved)=%zu != 5192", sizeof(SiloColorResolved));
    EXPECT(offsetof(SiloColorResolved, dovi) == 264,
           "offsetof(dovi)=%zu != 264", offsetof(SiloColorResolved, dovi));
    EXPECT(offsetof(SiloColorResolved, eetf_lut) == 3112,
           "offsetof(eetf_lut)=%zu != 3112", offsetof(SiloColorResolved, eetf_lut));
    EXPECT(offsetof(SiloColorResolved, hue_max_c) == 4164,
           "offsetof(hue_max_c)=%zu != 4164", offsetof(SiloColorResolved, hue_max_c));
}

static void test_color_rehash_and_eval(void)
{
    SiloColorState st;
    SiloFrameColorDesc desc;
    SiloColorResolved r1, r2;

    silo_color_state_init(&st);
    memset(&desc, 0, sizeof(desc));
    desc.src_trc       = SILO_TRC_PQ;
    desc.src_prim      = SILO_PRIM_BT2020;
    desc.src_matrix    = SILO_MAT_BT2020NC;
    desc.src_range     = SILO_RANGE_LIMITED;
    desc.src_bit_depth = 10;
    desc.dst_trc       = SILO_OUT_TRC_BT1886;
    desc.dst_prim      = SILO_PRIM_BT709;
    desc.dst_matrix    = SILO_MAT_BT709;
    desc.dst_range     = SILO_RANGE_LIMITED;
    desc.curve         = SILO_TM_BT2390;
    desc.gamut_mode    = SILO_GAMUT_PERCEPTUAL;
    desc.curve_param   = NAN;
    desc.mdcv_max_nits = 1000.0f;

    silo_color_resolve(&st, &desc, &r1);
    silo_color_resolve(&st, &desc, &r2);
    EXPECT(r1.hash != 0, "resolved hash must be non-zero");
    EXPECT(r1.hash == r2.hash, "identical descriptors must hash identically");
    EXPECT(r1._pad == 0, "tail padding must be zeroed");

    /* Mutating lut_min/lut_scale and calling silo_color_rehash must update hash */
    uint64_t orig_hash = r2.hash;
    r2.lut_min[0] = 64.0f / 1023.0f;
    r2.lut_max[0] = 940.0f / 1023.0f;
    r2.lut_scale[0] = 1.0f / (r2.lut_max[0] - r2.lut_min[0]);
    r2.lut_offset[0] = -r2.lut_min[0] * r2.lut_scale[0];
    uint64_t new_hash = silo_color_rehash(&r2);
    EXPECT(new_hash == r2.hash, "rehash return must match r2.hash");
    EXPECT(new_hash != orig_hash, "rehash must change hash when LUT domain changes");

    /* Neutral black sanity */
    float yo = 0.0f, cbo = 0.0f, cro = 0.0f;
    silo_color_eval_ycbcr(&r1, 64.0f / 1023.0f, 512.0f / 1023.0f, 512.0f / 1023.0f, &yo, &cbo, &cro);
    EXPECT(fabsf(yo - (16.0f / 255.0f)) < 0.01f,
           "PQ limited black Y=%.4f expected ~0.0627", yo);
    EXPECT(fabsf(cbo - (128.0f / 255.0f)) < 0.01f,
           "PQ limited black Cb=%.4f expected ~0.5020", cbo);
}

#ifdef SILO_UNIT_WITH_FFMPEG
static void test_scale_dims_and_options(void)
{
    int ow = 0, oh = 0;

    /* Valid cases */
    EXPECT(silo_ff_resolve_scale_dims(3840, 2160, 0, 0, &ow, &oh) == 0 && ow == 3840 && oh == 2160,
           "0x0 passthrough failed (%dx%d)", ow, oh);
    EXPECT(silo_ff_resolve_scale_dims(3840, 2160, -2, 720, &ow, &oh) == 0 && ow == 1280 && oh == 720,
           "-2x720 failed (%dx%d)", ow, oh);
    EXPECT(silo_ff_resolve_scale_dims(3840, 2160, 1280, -2, &ow, &oh) == 0 && ow == 1280 && oh == 720,
           "1280x-2 failed (%dx%d)", ow, oh);
    EXPECT(silo_ff_resolve_scale_dims(3840, 2160, 1920, 0, &ow, &oh) == 0 && ow == 1920 && oh == 2160,
           "1920x0 failed (%dx%d)", ow, oh);
    EXPECT(silo_ff_resolve_scale_dims(3840, 2160, 0, 1080, &ow, &oh) == 0 && ow == 3840 && oh == 1080,
           "0x1080 failed (%dx%d)", ow, oh);
    EXPECT(silo_ff_resolve_scale_dims(1919, 1081, 0, 0, &ow, &oh) == 0 && ow == 1918 && oh == 1080,
           "odd 1919x1081 even alignment failed (%dx%d)", ow, oh);

    /* Invalid cases (must return AVERROR(EINVAL)) */
    EXPECT(silo_ff_resolve_scale_dims(3840, 2160, -2, 0, &ow, &oh) < 0, "(-2,0) must fail");
    EXPECT(silo_ff_resolve_scale_dims(3840, 2160, 0, -2, &ow, &oh) < 0, "(0,-2) must fail");
    EXPECT(silo_ff_resolve_scale_dims(3840, 2160, -2, -2, &ow, &oh) < 0, "(-2,-2) must fail");
    EXPECT(silo_ff_resolve_scale_dims(3840, 2160, -1, -1, &ow, &oh) < 0, "(-1,-1) must fail");
    EXPECT(silo_ff_resolve_scale_dims(3840, 2160, -3, 720, &ow, &oh) < 0, "(-3,720) must fail");
    EXPECT(silo_ff_resolve_scale_dims(0, 2160, 0, 0, &ow, &oh) < 0, "zero input width must fail");

    /* Rational zero-denominator guard */
    EXPECT(silo_q2d_safe((AVRational){ 1000, 0 }) == 0.0, "den==0 must return 0.0");
    EXPECT(fabs(silo_q2d_safe((AVRational){ 1000, 10 }) - 100.0) < 1e-9, "1000/10 must return 100.0");

    /* Option validation */
    SiloTonemapOptions opt;
    memset(&opt, 0, sizeof(opt));
    opt.transfer  = AVCOL_TRC_BT709;
    opt.matrix    = AVCOL_SPC_BT709;
    opt.primaries = AVCOL_PRI_BT709;
    opt.range     = AVCOL_RANGE_MPEG;
    EXPECT(silo_ff_validate_options(NULL, &opt) == 0, "valid options failed");

    opt.lut_size = 5;
    EXPECT(silo_ff_validate_options(NULL, &opt) < 0, "lut_size=5 must fail");
    opt.lut_size = 0;

    opt.transfer = AVCOL_TRC_SMPTE2084;
    EXPECT(silo_ff_validate_options(NULL, &opt) < 0, "unsupported output transfer must fail");
    opt.transfer = -1;
    EXPECT(silo_ff_validate_options(NULL, &opt) == 0, "transfer=-1 default must pass");
}

static void test_srt_converter(void)
{
    /* UTF-8 BOM + CRLF + rounding + HTML tags + brace/backslash escaping */
    const char *srt =
        "\xEF\xBB\xBF"
        "1\r\n"
        "00:00:01,005 --> 00:00:03,996\r\n"
        "<i>Hello</i> <b>{world}</b> \\N<s>test</s><br><font color=\"#FF2010\">red</font>\r\n"
        "Second line with stray < angle\r\n"
        "\r\n"
        "2\r\n"
        "999999:00:00,000 --> 00:00:05,000\r\n"
        "Malformed overflow timestamp must be skipped\r\n";

    char *ass = NULL;
    size_t ass_len = 0;
    int ret = silo_srt_to_ass(srt, strlen(srt), 384, 288, &ass, &ass_len);
    EXPECT(ret == 0 && ass != NULL && ass_len > 0, "silo_srt_to_ass failed: %d", ret);
    if (ass) {
        EXPECT(strstr(ass, "YCbCr Matrix: None") != NULL, "missing YCbCr Matrix header");
        EXPECT(strstr(ass, "Dialogue: 0,0:00:01.01,0:00:04.00,Default,,0,0,0,,") != NULL,
               "timestamp rounding mismatch in:\n%s", ass);
        EXPECT(strstr(ass, "{\\i1}Hello{\\i0}") != NULL, "italic tag conversion failed");
        EXPECT(strstr(ass, "{\\b1}\\{world\\}{\\b0}") != NULL, "brace escaping failed");
        EXPECT(strstr(ass, "\\\xE2\x81\xA0N") != NULL, "backslash-N escaping failed");
        EXPECT(strstr(ass, "{\\s1}test{\\s0}\\N{\\c&H1020FF&}red{\\c}") != NULL,
               "strikethrough/br/font color conversion failed in:\n%s", ass);
        EXPECT(strstr(ass, "\\NSecond line with stray < angle") != NULL, "stray '<' handling failed");
        EXPECT(strstr(ass, "Malformed overflow") == NULL, "overflowing timestamp should be skipped");
        av_free(ass);
    }

    /* Empty SRT must still succeed with valid empty ASS document */
    ass = NULL;
    ass_len = 0;
    ret = silo_srt_to_ass("", 0, 384, 288, &ass, &ass_len);
    EXPECT(ret == 0 && ass != NULL && strstr(ass, "[Events]") != NULL,
           "empty SRT must produce valid ASS header");
    av_free(ass);

    /* Linear-time regression test: 64KB of repeated '<a' without closing '>' */
    size_t evil_len = 65536;
    char *evil = malloc(evil_len + 64);
    EXPECT(evil != NULL, "malloc failed");
    if (evil) {
        int hdr = snprintf(evil, 64, "1\n00:00:01,000 --> 00:00:02,000\n");
        for (size_t i = 0; i < evil_len; i += 2) {
            evil[hdr + i]     = '<';
            evil[hdr + i + 1] = 'a';
        }
        evil[hdr + evil_len] = '\0';

        clock_t t0 = clock();
        ass = NULL;
        ass_len = 0;
        ret = silo_srt_to_ass(evil, (size_t)hdr + evil_len, 384, 288, &ass, &ass_len);
        double elapsed_ms = 1000.0 * (double)(clock() - t0) / (double)CLOCKS_PER_SEC;
        EXPECT(ret == 0 && ass != NULL, "evil '<a' line conversion failed");
        EXPECT(elapsed_ms < 500.0, "SRT tag scan took %.1f ms (possible O(N^2))", elapsed_ms);
        av_free(ass);
        free(evil);
    }
}
#endif /* SILO_UNIT_WITH_FFMPEG */

int main(void)
{
    test_abi_layout();
    test_color_rehash_and_eval();
#ifdef SILO_UNIT_WITH_FFMPEG
    test_scale_dims_and_options();
    test_srt_converter();
#endif
    if (g_failures > 0) {
        fprintf(stderr, "test_silo_unit: %d failure(s)\n", g_failures);
        return 1;
    }
    printf("test_silo_unit: ALL PASSED\n");
    return 0;
}
