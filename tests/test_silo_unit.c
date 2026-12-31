/*
 * Unit tests for Silo FFmpeg core color science, ABI layout, scale dimension
 * resolution, and option validation.
 *
 * Standalone build (color core + ABI):
 *   gcc -std=c11 -O2 -Wall -Wextra -Werror -Isrc/libavfilter \
 *       src/libavfilter/silo_color.c tests/test_silo_unit.c -lm -o test_silo_unit
 *
 * Full FFmpeg-header build (also tests silo_ff_common.h):
 *   gcc -std=c11 -O2 -Wall -Wextra -Werror -DSILO_UNIT_WITH_FFMPEG \
 *       -I<ffmpeg-inc> -Isrc/libavfilter \
 *       src/libavfilter/silo_color.c tests/test_silo_unit.c \
 *       <libavutil libs> -o test_silo_unit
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

#include "silo_color.h"

#ifdef SILO_UNIT_WITH_FFMPEG
#include "silo_ff_common.h"
#include "silo_scale_common.h"
#else
#define SILO_SCALE_STANDALONE
#include "silo_scale_common.h"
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

    /* Neutral black sanity (limited vs full range equivalence) */
    float yo = 0.0f, cbo = 0.0f, cro = 0.0f;
    silo_color_eval_ycbcr(&r1, 64.0f / 1023.0f, 512.0f / 1023.0f, 512.0f / 1023.0f, &yo, &cbo, &cro);
    EXPECT(fabsf(yo - (16.0f / 255.0f)) < 0.01f,
           "PQ limited black Y=%.4f expected ~0.0627", yo);
    EXPECT(fabsf(cbo - (128.0f / 255.0f)) < 0.01f,
           "PQ limited black Cb=%.4f expected ~0.5020", cbo);

    SiloFrameColorDesc desc_full = desc;
    desc_full.src_range = SILO_RANGE_FULL;
    SiloColorResolved rf;
    silo_color_resolve(&st, &desc_full, &rf);
    float yof = 0.0f, cbof = 0.0f, crof = 0.0f;
    silo_color_eval_ycbcr(&rf, 0.0f, 512.0f / 1023.0f, 512.0f / 1023.0f, &yof, &cbof, &crof);
    EXPECT(fabsf(yof - yo) < 0.005f,
           "PQ full-range black Y=%.4f diverged from limited %.4f", yof, yo);
}

static void dovi_base_layer_rpu(SiloFrameColorDesc *desc)
{
    static const float ycc[9] = { 9574, 0, 13802, 9574, -1540, -5348, 9574, 17610, 0 };
    static const float lms[9] = { 7222, 8771, 390, 2654, 12430, 1300, 0, 422, 15962 };
    SiloDoviParams *dv = &desc->dovi;

    memset(desc, 0, sizeof(*desc));
    desc->src_trc       = SILO_TRC_PQ;
    desc->src_prim      = SILO_PRIM_BT2020;
    desc->src_matrix    = SILO_MAT_BT2020NC;
    desc->src_range     = SILO_RANGE_LIMITED;
    desc->src_bit_depth = 10;
    desc->dst_trc       = SILO_OUT_TRC_BT1886;
    desc->dst_prim      = SILO_PRIM_BT709;
    desc->dst_matrix    = SILO_MAT_BT709;
    desc->dst_range     = SILO_RANGE_LIMITED;
    desc->curve         = SILO_TM_BT2390;
    desc->gamut_mode    = SILO_GAMUT_PERCEPTUAL;
    desc->curve_param   = NAN;
    desc->mdcv_max_nits = 4000.0f;
    desc->apply_dovi    = 1;
    dv->active        = 1;
    dv->profile       = 1;
    dv->source_max_pq = 3696.0f / 4095.0f;
    dv->l1_max_pq     = 3079.0f / 4095.0f;
    dv->l1_avg_pq     = 1229.0f / 4095.0f;
    dv->ycc_to_rgb_offset[0] = 0.0625f;
    dv->ycc_to_rgb_offset[1] = dv->ycc_to_rgb_offset[2] = 0.5f;
    for (int i = 0; i < 9; i++) {
        dv->ycc_to_rgb[i / 3][i % 3] = ycc[i] / 8192.0f;
        dv->rgb_to_lms[i / 3][i % 3] = lms[i] / 16384.0f;
    }
    for (int c = 0; c < 3; c++) {
        dv->comp[c].num_pivots = 2;
        dv->comp[c].pivots[1] = 1.0f;
        dv->comp[c].poly_coeffs[0][1] = 1.0f;
    }
}

/* An RPU that leaves the BT.2020 PQ base layer alone may skip the reshape, but
 * only then, and the picture must stay the one the reshape makes. */
static void test_dovi_base_layer_rpu(void)
{
    SiloColorState st;
    SiloFrameColorDesc desc, other;
    SiloColorResolved plain, reshaped, r;

    silo_color_state_init(&st);
    dovi_base_layer_rpu(&desc);
    silo_color_resolve(&st, &desc, &plain);
    EXPECT(!plain.src_is_dovi_ipt, "a pass-through RPU must not take the reshape path");

    EXPECT(fabsf(plain.tm_input_max_pq - desc.dovi.l1_max_pq) < 1e-6f,
           "a pass-through RPU must tone-map from its scene peak, got %.6f", plain.tm_input_max_pq);

    other = desc;
    other.dovi.l1_max_pq = 2081.0f / 4095.0f;
    silo_color_resolve(&st, &other, &r);
    EXPECT(r.hash != plain.hash && memcmp(r.eetf_lut, plain.eetf_lut, sizeof(r.eetf_lut)) != 0,
           "a new scene peak must give a new curve and cache key");

    /* The same RPU nudged just past the tolerance goes through the reshape. */
    other = desc;
    other.dovi.comp[0].poly_coeffs[0][2] = 2e-6f;
    silo_color_resolve(&st, &other, &reshaped);
    EXPECT(reshaped.src_is_dovi_ipt, "a curve that changes the signal must be applied");
    float worst = 0.0f;
    for (int y = 64; y <= 940; y += 73)
        for (int cb = 64; cb <= 960; cb += 64)
            for (int cr = 64; cr <= 960; cr += 64) {
                float a[3], b[3];
                silo_color_eval_ycbcr(&plain, y / 1023.0f, cb / 1023.0f, cr / 1023.0f, &a[0], &a[1], &a[2]);
                silo_color_eval_ycbcr(&reshaped, y / 1023.0f, cb / 1023.0f, cr / 1023.0f, &b[0], &b[1], &b[2]);
                for (int i = 0; i < 3; i++)
                    worst = fmaxf(worst, fabsf(a[i] - b[i]));
            }
    EXPECT(worst < 1.0f / 255.0f, "pass-through and reshaped pictures differ by %.4f of 255", worst * 255.0f);

    other = desc;
    other.src_trc = SILO_TRC_HLG;
    silo_color_resolve(&st, &other, &r);
    EXPECT(r.src_is_dovi_ipt, "an RPU over an HLG base must be applied");
    other = desc;
    other.src_range = SILO_RANGE_FULL;
    silo_color_resolve(&st, &other, &r);
    EXPECT(r.src_is_dovi_ipt, "an RPU over a full-range base must be applied");
    other = desc;
    other.dovi.comp[1].method[0] = 1;
    silo_color_resolve(&st, &other, &r);
    EXPECT(r.src_is_dovi_ipt, "an MMR curve must be applied");
    /* One step of the RPU's own precision is already a different picture. */
    other = desc;
    other.dovi.ycc_to_rgb[0][2] += 1.0f / 8192.0f;
    silo_color_resolve(&st, &other, &r);
    EXPECT(r.src_is_dovi_ipt, "a different YCbCr matrix must be applied");
    other = desc;
    other.dovi.rgb_to_lms[0][0] -= 1.0f / 16384.0f;
    silo_color_resolve(&st, &other, &r);
    EXPECT(r.src_is_dovi_ipt, "a different LMS matrix must be applied");
}

static void test_scale_kernels(void)
{
    /* Exact support radii */
    EXPECT(silo_scale_kernel_radius(SILO_SCALE_LANCZOS)  == 3.0f, "lanczos radius != 3");
    EXPECT(silo_scale_kernel_radius(SILO_SCALE_SPLINE36) == 3.0f, "spline36 radius != 3");
    EXPECT(silo_scale_kernel_radius(SILO_SCALE_MITCHELL) == 2.0f, "mitchell radius != 2");
    EXPECT(silo_scale_kernel_radius(SILO_SCALE_CATMULL)  == 2.0f, "catmull radius != 2");
    EXPECT(silo_scale_kernel_radius(SILO_SCALE_BICUBIC)  == 2.0f, "bicubic radius != 2");
    EXPECT(silo_scale_kernel_radius(SILO_SCALE_BILINEAR) == 1.0f, "bilinear radius != 1");

    /* Exact center weights */
    EXPECT(fabs(silo_scale_kernel_weight(SILO_SCALE_LANCZOS,  0.0) - 1.0) < 1e-12, "lanczos(0) != 1");
    EXPECT(fabs(silo_scale_kernel_weight(SILO_SCALE_SPLINE36, 0.0) - 1.0) < 1e-12, "spline36(0) != 1");
    EXPECT(fabs(silo_scale_kernel_weight(SILO_SCALE_CATMULL,  0.0) - 1.0) < 1e-12, "catmull(0) != 1");
    EXPECT(fabs(silo_scale_kernel_weight(SILO_SCALE_BICUBIC,  0.0) - 1.0) < 1e-12, "bicubic(0) != 1");
    EXPECT(fabs(silo_scale_kernel_weight(SILO_SCALE_BILINEAR, 0.0) - 1.0) < 1e-12, "bilinear(0) != 1");
    EXPECT(fabs(silo_scale_kernel_weight(SILO_SCALE_MITCHELL, 0.0) - (16.0 / 18.0)) < 1e-12, "mitchell(0) != 16/18");

    /* Symmetry and compact support across all 6 kernels */
    for (int a = 0; a < SILO_SCALE_ALGO_COUNT; a++) {
        enum SiloScaleAlgo algo = (enum SiloScaleAlgo)a;
        double rad = (double)silo_scale_kernel_radius(algo);
        EXPECT(silo_scale_kernel_weight(algo, rad) == 0.0,
               "algo=%d weight at radius %.1f must be 0", a, rad);
        EXPECT(silo_scale_kernel_weight(algo, rad + 0.5) == 0.0,
               "algo=%d weight outside radius must be 0", a);
        for (int i = 1; i <= 10; i++) {
            double x = rad * (double)i / 11.0;
            double wp = silo_scale_kernel_weight(algo, x);
            double wn = silo_scale_kernel_weight(algo, -x);
            EXPECT(fabs(wp - wn) < 1e-15, "algo=%d asymmetric at x=%.4f", a, x);
        }
    }

    /* Partition of unity for all piecewise-polynomial kernels */
    const enum SiloScaleAlgo pou_algos[] = {
        SILO_SCALE_MITCHELL, SILO_SCALE_CATMULL, SILO_SCALE_SPLINE36,
        SILO_SCALE_BICUBIC,  SILO_SCALE_BILINEAR
    };
    for (size_t i = 0; i < sizeof(pou_algos) / sizeof(pou_algos[0]); i++) {
        enum SiloScaleAlgo algo = pou_algos[i];
        int r = (int)silo_scale_kernel_radius(algo);
        for (int step = 0; step < 16; step++) {
            double f = (double)step / 16.0;
            double sum = 0.0;
            for (int k = -r; k <= r; k++)
                sum += silo_scale_kernel_weight(algo, f + (double)k);
            EXPECT(fabs(sum - 1.0) < 1e-12,
                   "algo=%d partition of unity failed at f=%.4f: sum=%.15f", (int)algo, f, sum);
        }
    }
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
    /* A computed size of 1280.67 is closer to 1280 than to 1282. */
    EXPECT(silo_ff_resolve_scale_dims(3842, 2160, -2, 720, &ow, &oh) == 0 && ow == 1280 && oh == 720,
           "landscape scale exceeds 1280x720 (%dx%d)", ow, oh);
    EXPECT(silo_ff_resolve_scale_dims(2160, 3842, 720, -2, &ow, &oh) == 0 && ow == 720 && oh == 1280,
           "portrait scale exceeds 720x1280 (%dx%d)", ow, oh);
    EXPECT(silo_ff_resolve_scale_dims(3843, 2160, -2, 720, &ow, &oh) == 0 && ow == 1282,
           "nearest even tie should round up (%dx%d)", ow, oh);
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

    /* 4:2:0 chroma siting phase shift */
    double sx = 0.0, sy = 0.0;
    silo_scale_chroma_shifts_420(AVCHROMA_LOC_LEFT, 1.0, 1.0, &sx, &sy);
    EXPECT(fabs(sx) < 1e-12 && fabs(sy) < 1e-12, "1:1 LEFT chroma shift must be (0,0)");
    silo_scale_chroma_shifts_420(AVCHROMA_LOC_LEFT, 2.0, 2.0, &sx, &sy);
    EXPECT(fabs(sx + 0.25) < 1e-12 && fabs(sy) < 1e-12, "2x LEFT chroma shift must be (-0.25,0)");
    silo_scale_chroma_shifts_420(AVCHROMA_LOC_UNSPECIFIED, 2.0, 2.0, &sx, &sy);
    EXPECT(fabs(sx + 0.25) < 1e-12 && fabs(sy) < 1e-12, "UNSPECIFIED must default to LEFT");
    silo_scale_chroma_shifts_420(AVCHROMA_LOC_TOPLEFT, 2.0, 2.0, &sx, &sy);
    EXPECT(fabs(sx + 0.25) < 1e-12 && fabs(sy + 0.25) < 1e-12, "2x TOPLEFT must be (-0.25,-0.25)");
    silo_scale_chroma_shifts_420(AVCHROMA_LOC_CENTER, 2.0, 2.0, &sx, &sy);
    EXPECT(fabs(sx) < 1e-12 && fabs(sy) < 1e-12, "CENTER chroma shift must be (0,0)");
    silo_scale_chroma_shifts_420(AVCHROMA_LOC_BOTTOMLEFT, 0.5, 0.5, &sx, &sy);
    EXPECT(fabs(sx - 0.125) < 1e-12 && fabs(sy + 0.125) < 1e-12, "0.5x BOTTOMLEFT must be (+0.125,-0.125)");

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
#endif /* SILO_UNIT_WITH_FFMPEG */

int main(void)
{
    test_abi_layout();
    test_color_rehash_and_eval();
    test_dovi_base_layer_rpu();
    test_scale_kernels();
#ifdef SILO_UNIT_WITH_FFMPEG
    test_scale_dims_and_options();
#endif
    if (g_failures > 0) {
        fprintf(stderr, "test_silo_unit: %d failure(s)\n", g_failures);
        return 1;
    }
    printf("test_silo_unit: ALL PASSED\n");
    return 0;
}
