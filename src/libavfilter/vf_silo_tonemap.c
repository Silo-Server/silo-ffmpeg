/*
 * Silo CPU SIMD HDR-to-SDR tone-mapping filter (AVX-512 / AVX2 / ARM64 NEON / scalar).
 *
 * Uses the shared Silo perceptual IPT + BT.2408 color science core to build
 * cached Q15 3D YCbCr LUTs in parallel across slice threads, and evaluates
 * branchless tetrahedral interpolation with fused 4:2:0 chroma handling and
 * optional fused area/bilinear downscaling.
 *
 * Copyright (c) 2026 Silo Contributors
 *
 * Portions adapted from libplacebo v7.351 (src/tone_mapping.c,
 * src/gamut_mapping.c, src/colorspace.c),
 * https://code.videolan.org/videolan/libplacebo, which carries this notice:
 *
 *   This file is part of libplacebo.
 *
 *   libplacebo is free software; you can redistribute it and/or
 *   modify it under the terms of the GNU Lesser General Public
 *   License as published by the Free Software Foundation; either
 *   version 2.1 of the License, or (at your option) any later version.
 *
 * Modified for silo-ffmpeg in 2026.
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#include "config.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "libavutil/attributes.h"
#include "libavutil/avassert.h"
#include "libavutil/common.h"
#include "libavutil/cpu.h"
#include "libavutil/imgutils.h"
#include "libavutil/mem.h"
#include "libavutil/opt.h"
#include "libavutil/pixdesc.h"
#include "libavutil/pixfmt.h"
#include "libavutil/thread.h"

#include "avfilter.h"
#include "filters.h"
#include "formats.h"
#include "video.h"

#include "silo_color.h"
#include "silo_ff_common.h"


#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define SILO_HAVE_X86_SIMD 1
#define SILO_TARGET_AVX512 __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl")))
#define SILO_TARGET_AVX2   __attribute__((target("avx2")))
#define SILO_ALWAYS_INLINE __attribute__((always_inline)) inline
#else
#define SILO_ALWAYS_INLINE inline
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define SILO_HAVE_NEON_SIMD 1
#endif

#define SILO_LUT_CACHE_SLOTS  16
#define SILO_DOVI_LUT_SLOTS   4
#define SILO_AXIS_SHIFT       8
#define SILO_GAMUT_LUT_I      48
#define SILO_GAMUT_LUT_C      32
#define SILO_GAMUT_LUT_H      256

typedef struct SiloDoviPqLutEntry {
    int valid;
    uint64_t hash;
    uint64_t last_used;
    int n;
    uint16_t *lut64; /* n^3 * 4 uint16_t: [R_pq, G_pq, B_pq, 0] in [0..32760] */
} SiloDoviPqLutEntry;

enum SiloSimdBackend {
    SILO_SIMD_SCALAR = 0,
    SILO_SIMD_AVX2,
    SILO_SIMD_AVX512,
    SILO_SIMD_NEON,
};

enum SiloInFmtKind {
    SILO_IN_420P10 = 0, /* yuv420p10le / yuv420p12le (planar 16-bit, zero shift) */
    SILO_IN_P010   = 1, /* p010le (semi-planar 16-bit MSBs >> 6) */
    SILO_IN_420P8  = 2, /* yuv420p (planar 8-bit) */
    SILO_IN_NV12   = 3, /* nv12 (semi-planar 8-bit) */
};

typedef struct SiloAxisMap {
    /* 32-bit exact Q15 mapping (used by scalar / AVX2 / NEON) */
    int32_t scale_fx;   /* (lut_scale * (N - 1) * 32768 * 256) / max_sample */
    int32_t offset_fx;  /* (lut_offset * (N - 1) * 32768 * 256) + 128       */
    int32_t max_fx;     /* (N - 1) * 32768 - 1                              */
    /* 16-bit unsigned Q9 mapping (used by 32-pixel-wide AVX-512 path) */
    uint16_t k_u16;     /* round(lut_scale * (N-1) * 512 * (1<<B) / ((1<<B)-1)) */
    uint16_t neg_off16; /* round(-lut_offset * (N-1) * 512)                 */
    uint16_t max_q9;    /* (N - 1) * 512 - 1                                */
    uint16_t shift_u16; /* 16 - bit_depth (8, 6, or 4)                      */
} SiloAxisMap;

typedef struct SiloLutCacheEntry {
    int valid;
    uint64_t hash;
    uint64_t last_used;
    int ny;
    int nc;
    int is_dovi_pq_rgb_in;
    SiloFrameColorDesc desc;
    SiloColorResolved resolved;
    /* 64-byte aligned 3D LUT: 4 x uint16_t per entry [Y, Cb, Cr, 0], scaled to [0..32640] (255*128). */
    uint16_t *lut64;
    size_t lut64_elems;
} SiloLutCacheEntry;

typedef struct SiloTonemapContext {
    const AVClass *class;
    SiloTonemapOptions opt;
    char *format_str;
    enum AVPixelFormat out_fmt;
    int chroma_fast;     /* 1 for quality=fast (shared quad chroma), 0 for bilinear chroma */
    int cosited_chroma;  /* 1 for [0.25, 0.5, 0.25] LEFT output chroma filter */
    int simd_override;   /* -1=auto, 0=scalar, 1=avx2, 2=avx512, 3=neon */

    enum SiloSimdBackend simd;
    SiloColorState color_state;
    SiloLutCacheEntry cache[SILO_LUT_CACHE_SLOTS];
    uint64_t lru_counter;

    int in_w, in_h;
    int out_w, out_h;
    int scaled;
    int use_mitchell_scaled;
    int balanced;   /* quality=balanced: triangle resize, every source kind resized before the 3D LUT */

    /* Precomputed separable Mitchell-Netravali 1D tap tables */
    struct SiloMitchell1D *m_hy;
    struct SiloMitchell1D *m_vy;
    struct SiloMitchell1D *m_hc;
    struct SiloMitchell1D *m_vc;
    /* Plans of the vertical-first path. Its first pass keeps the normalised sample in Q14 and truncates
     * it to half-float precision (see mitchell_trunc_half_q14), so the gains are folded into the weights. */
    struct SiloMitchell1D *m_hy_t, *m_vy_t, *m_hc_t, *m_vc_t;
    int in_depth;       /* bits per input sample */
    enum AVChromaLocation m_chroma_loc;

    /* Scratch buffers for Mitchell-444 scaled path (allocated once in config_props) */
    int16_t *m_horiz_y;   /* out_w * in_h (Q12 signed) */
    int16_t *m_horiz_u;   /* out_w * in_ch (Q12 signed) */
    int16_t *m_horiz_v;   /* out_w * in_ch (Q12 signed) */
    int16_t *m_tm_u_h;    /* out_cw * out_h (Q7) */
    int16_t *m_tm_v_h;    /* out_cw * out_h (Q7) */

    /* Lazy-allocated scratch buffers for DV P5 RPU-first PQ-domain scaled path */
    int16_t *m_dovi_h_g;  /* out_w * in_h (Q12 signed, G channel; R reuses m_horiz_y) */
    int16_t *m_dovi_h_b;  /* out_w * in_h (Q12 signed, B channel) */
    SiloDoviPqLutEntry dovi_pq_cache[SILO_DOVI_LUT_SLOTS];
    uint64_t dovi_pq_lru;

    /* Cached 48x32x256 ICh perceptual gamut 3D LUT (RGBA16_UNORM, matches libplacebo) */
    uint16_t *gamut_lut;
    uint64_t gamut_lut_hash;
    int gamut_lut_valid;

    /* Scratch per-thread line buffers for fused downscale/upscale */
    int max_threads;
    uint16_t *scale_buf;
    size_t scale_buf_stride;
} SiloTonemapContext;

/* ==========================================================================
 * Fast L1-resident IEEE-754 1D tables for exact PQ / BT.1886 acceleration
 * (used by parallel 3D LUT builder and DV P5 analytical 720p evaluation)
 * ========================================================================== */

#define SILO_PQ_M1_C (2610.0f / 16384.0f)
#define SILO_PQ_M2_C (2523.0f / 32.0f)
#define SILO_PQ_C1_C (3424.0f / 4096.0f)
#define SILO_PQ_C2_C (2413.0f / 128.0f)
#define SILO_PQ_C3_C (2392.0f / 128.0f)

static AVOnce silo_fast_math_once = AV_ONCE_INIT;
static float k_pq_eotf_tbl[4097];
static float k_pq_oetf_v_tbl[2049];
static float k_pow_m1_exp[128];
static float k_pow_m1_mant[1025];
static float k_pow_inv24_exp[128];
static float k_pow_inv24_mant[1025];

static void init_fast_math_tables(void)
{
    for (int i = 0; i <= 4096; i++) {
        double x = (double)i / 4096.0;
        double xp = pow(x, 1.0 / (double)SILO_PQ_M2_C);
        double num = fmax(xp - (double)SILO_PQ_C1_C, 0.0);
        double den = fmax((double)SILO_PQ_C2_C - (double)SILO_PQ_C3_C * xp, 1e-12);
        k_pq_eotf_tbl[i] = (float)pow(num / den, 1.0 / (double)SILO_PQ_M1_C);
    }
    for (int i = 0; i <= 2048; i++) {
        double v = (double)SILO_PQ_C1_C + ((double)i / 2048.0) * (1.0 - (double)SILO_PQ_C1_C);
        k_pq_oetf_v_tbl[i] = (float)pow(v, (double)SILO_PQ_M2_C);
    }
    for (int e = -64; e < 64; e++) {
        k_pow_m1_exp[e + 64]    = (float)pow(2.0, (double)e * (double)SILO_PQ_M1_C);
        k_pow_inv24_exp[e + 64] = (float)pow(2.0, (double)e / 2.4);
    }
    for (int i = 0; i <= 1024; i++) {
        double m = 1.0 + (double)i / 1024.0;
        k_pow_m1_mant[i]    = (float)pow(m, (double)SILO_PQ_M1_C);
        k_pow_inv24_mant[i] = (float)pow(m, 1.0 / 2.4);
    }
}

static inline float fast_pow_bits(float x, float p,
                                  const float exp_tbl[128], const float mant_tbl[1025])
{
    if (x <= 0.0f)
        return 0.0f;
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    int e = (int)((u >> 23) & 0xFFu) - 127;
    if (e < -64 || e > 63)
        return powf(x, p);
    uint32_t m = u & 0x7FFFFFu;
    int idx = (int)(m >> 13);
    float frac = (float)(m & 0x1FFFu) * (1.0f / 8192.0f);
    float mv = mant_tbl[idx] + (mant_tbl[idx + 1] - mant_tbl[idx]) * frac;
    return exp_tbl[e + 64] * mv;
}

static inline float fast_pq_eotf_10k(float x)
{
    if (x <= 0.0f) return 0.0f;
    if (x >= 1.0f) return 1.0f;
    float f = x * 4096.0f;
    int idx = (int)f;
    if (idx >= 4096) return 1.0f;
    float frac = f - (float)idx;
    return k_pq_eotf_tbl[idx] + (k_pq_eotf_tbl[idx + 1] - k_pq_eotf_tbl[idx]) * frac;
}

static inline float fast_pq_oetf_10k(float x)
{
    if (x <= 0.0f) return 0.0f;
    float xp = fast_pow_bits(x, SILO_PQ_M1_C, k_pow_m1_exp, k_pow_m1_mant);
    float v = (SILO_PQ_C1_C + SILO_PQ_C2_C * xp) / (1.0f + SILO_PQ_C3_C * xp);
    if (v <= SILO_PQ_C1_C) return 0.0f;
    if (v >= 1.0f)         return 1.0f;
    float f = (v - SILO_PQ_C1_C) * (2048.0f / (1.0f - SILO_PQ_C1_C));
    int idx = (int)f;
    if (idx >= 2048) return 1.0f;
    float frac = f - (float)idx;
    return k_pq_oetf_v_tbl[idx] + (k_pq_oetf_v_tbl[idx + 1] - k_pq_oetf_v_tbl[idx]) * frac;
}

static inline void fast_mat3(const float m[3][3], const float in[3], float out[3])
{
    float x = m[0][0] * in[0] + m[0][1] * in[1] + m[0][2] * in[2];
    float y = m[1][0] * in[0] + m[1][1] * in[1] + m[1][2] * in[2];
    float z = m[2][0] * in[0] + m[2][1] * in[1] + m[2][2] * in[2];
    out[0] = x; out[1] = y; out[2] = z;
}

static inline void fast_lms2ipt(const float lmspq[3], float ipt[3])
{
    ipt[0] =  0.4000f * lmspq[0] +  0.4000f * lmspq[1] +  0.2000f * lmspq[2];
    ipt[1] =  4.4550f * lmspq[0] -  4.8510f * lmspq[1] +  0.3960f * lmspq[2];
    ipt[2] =  0.8056f * lmspq[0] +  0.3572f * lmspq[1] -  1.1628f * lmspq[2];
}

static inline void fast_ipt2lms(const float ipt[3], float lmspq[3])
{
    lmspq[0] = ipt[0] + 0.0975689f * ipt[1] + 0.205226f * ipt[2];
    lmspq[1] = ipt[0] - 0.1138760f * ipt[1] + 0.133217f * ipt[2];
    lmspq[2] = ipt[0] + 0.0326151f * ipt[1] - 0.676887f * ipt[2];
}

static inline float fast_eval_eetf(const SiloColorResolved *r, float x_pq)
{
    float u = x_pq * r->tm_lut_scale + r->tm_lut_offset;
    if (u <= 0.0f) return r->eetf_lut[0];
    if (u >= 1.0f) return r->eetf_lut[SILO_EETF_LUT_SIZE - 1];
    float f = u * (float)(SILO_EETF_LUT_SIZE - 1);
    int idx = (int)f;
    if (idx >= SILO_EETF_LUT_SIZE - 1) return r->eetf_lut[SILO_EETF_LUT_SIZE - 1];
    float frac = f - (float)idx;
    return r->eetf_lut[idx] + (r->eetf_lut[idx + 1] - r->eetf_lut[idx]) * frac;
}

static inline float fast_eval_hue_max_c(const SiloColorResolved *r, float hue)
{
    float u = hue * (0.5f / 3.14159265358979323846f) + 0.5f;
    u -= floorf(u);
    float f = u * (float)(SILO_HUE_LUT_SIZE - 1);
    int idx = (int)f;
    if (idx < 0) return r->hue_max_c[0];
    if (idx >= SILO_HUE_LUT_SIZE - 1) return r->hue_max_c[SILO_HUE_LUT_SIZE - 1];
    float frac = f - (float)idx;
    return r->hue_max_c[idx] + (r->hue_max_c[idx + 1] - r->hue_max_c[idx]) * frac;
}

static inline float fast_softclip(float value, float source, float target, float knee)
{
    if (target <= 0.0f) return 0.0f;
    float peak = source / target;
    float x = fminf(value / target, peak);
    if (x <= knee || peak <= 1.0f) return value;
    float a = -knee * knee * (peak - 1.0f) / fmaxf(knee * knee - 2.0f * knee + peak, 1e-6f);
    float b = (knee * knee - 2.0f * knee * peak + peak) / fmaxf(peak - 1.0f, 1e-6f);
    float sc = (b * b + 2.0f * b * knee + knee * knee) / fmaxf(b - a, 1e-6f);
    return sc * (x + a) / fmaxf(x + b, 1e-6f) * target;
}

static inline void fast_sample_gamut_lut(const uint16_t *restrict glut,
                                         const SiloColorResolved *restrict r,
                                         float ipt[3])
{
    const float rng = fmaxf(r->gamut_max_pq - r->gamut_min_pq, 1e-6f);
    const float C = sqrtf(ipt[1] * ipt[1] + ipt[2] * ipt[2]);
    const float h = (C > 1e-7f) ? atan2f(ipt[2], ipt[1]) : 0.0f;

    float uI = av_clipf((ipt[0] - r->gamut_min_pq) / rng, 0.0f, 1.0f) * (float)(SILO_GAMUT_LUT_I - 1);
    float uC = av_clipf(2.0f * C, 0.0f, 1.0f) * (float)(SILO_GAMUT_LUT_C - 1);
    float uH = av_clipf(h * (0.5f / 3.14159265358979323846f) + 0.5f, 0.0f, 1.0f) * (float)(SILO_GAMUT_LUT_H - 1);

    int i0 = (int)uI;
    int c0 = (int)uC;
    int h0 = (int)uH;
    if (i0 >= SILO_GAMUT_LUT_I - 1) i0 = SILO_GAMUT_LUT_I - 2;
    if (c0 >= SILO_GAMUT_LUT_C - 1) c0 = SILO_GAMUT_LUT_C - 2;
    if (h0 >= SILO_GAMUT_LUT_H - 1) h0 = SILO_GAMUT_LUT_H - 2;
    float fi = uI - (float)i0;
    float fc = uC - (float)c0;
    float fh = uH - (float)h0;

    const size_t sc = (size_t)SILO_GAMUT_LUT_I * 4;
    const size_t sh = (size_t)SILO_GAMUT_LUT_C * sc;
    const uint16_t *p000 = glut + (size_t)h0 * sh + (size_t)c0 * sc + (size_t)i0 * 4;
    const uint16_t *p100 = p000 + 4;
    const uint16_t *p010 = p000 + sc;
    const uint16_t *p110 = p010 + 4;
    const uint16_t *p001 = p000 + sh;
    const uint16_t *p101 = p001 + 4;
    const uint16_t *p011 = p001 + sc;
    const uint16_t *p111 = p011 + 4;

    const float inv65535 = 1.0f / 65535.0f;
    for (int ch = 0; ch < 3; ch++) {
        float c00 = (float)p000[ch] + ((float)p100[ch] - (float)p000[ch]) * fi;
        float c10 = (float)p010[ch] + ((float)p110[ch] - (float)p010[ch]) * fi;
        float c01 = (float)p001[ch] + ((float)p101[ch] - (float)p001[ch]) * fi;
        float c11 = (float)p011[ch] + ((float)p111[ch] - (float)p011[ch]) * fi;
        float v0  = c00 + (c10 - c00) * fc;
        float v1  = c01 + (c11 - c01) * fc;
        ipt[ch]   = (v0 + (v1 - v0) * fh) * inv65535;
    }
    ipt[1] -= (32768.0f / 65535.0f);
    ipt[2] -= (32768.0f / 65535.0f);
}

static inline void fast_eval_from_lms10k(const SiloColorResolved *restrict r,
                                         const float lms10k[3],
                                         const uint16_t *restrict gamut_lut,
                                         float *y_out, float *cb_out, float *cr_out)
{
    float lmspq[3] = {
        fast_pq_oetf_10k(lms10k[0]),
        fast_pq_oetf_10k(lms10k[1]),
        fast_pq_oetf_10k(lms10k[2]),
    };
    float ipt[3];
    fast_lms2ipt(lmspq, ipt);

    if (r->need_tone_map) {
        float i_orig = ipt[0];
        float i_new  = fast_eval_eetf(r, i_orig);
        ipt[0] = i_new;

        float h_orig = ((i_orig - 6.0f) * i_orig + 9.0f) * i_orig;
        float h_new  = ((i_new  - 6.0f) * i_new  + 9.0f) * i_new;
        float sat = 1.0f;
        if (i_new > 1e-6f && h_orig > 1e-6f)
            sat = fminf(i_orig / i_new, h_new / h_orig);
        else if (i_new <= 1e-6f)
            sat = 0.0f;
        ipt[1] *= sat;
        ipt[2] *= sat;
    }

    float dst_rgb10k[3];
    if (r->need_gamut_map && r->gamut_mode == SILO_GAMUT_PERCEPTUAL) {
        if (gamut_lut) {
            fast_sample_gamut_lut(gamut_lut, r, ipt);
            float tmp_pq[3], tmp_lms[3];
            fast_ipt2lms(ipt, tmp_pq);
            tmp_lms[0] = fast_pq_eotf_10k(tmp_pq[0]);
            tmp_lms[1] = fast_pq_eotf_10k(tmp_pq[1]);
            tmp_lms[2] = fast_pq_eotf_10k(tmp_pq[2]);
            fast_mat3(r->dst_lms_to_rgb, tmp_lms, dst_rgb10k);
        } else {
            float C = sqrtf(ipt[1] * ipt[1] + ipt[2] * ipt[2]);
            float h = (C > 1e-7f) ? atan2f(ipt[2], ipt[1]) : 0.0f;
            float maxC = fast_eval_hue_max_c(r, h);

            float tmp_pq[3], tmp_lms[3], src_rgb[3], dst_lms[3], dst_pq[3], mapped[3];
            fast_ipt2lms(ipt, tmp_pq);
            tmp_lms[0] = fast_pq_eotf_10k(tmp_pq[0]);
            tmp_lms[1] = fast_pq_eotf_10k(tmp_pq[1]);
            tmp_lms[2] = fast_pq_eotf_10k(tmp_pq[2]);
            fast_mat3(r->src_lms_to_rgb, tmp_lms, src_rgb);
            fast_mat3(r->dst_rgb_to_lms, src_rgb, dst_lms);
            dst_pq[0] = fast_pq_oetf_10k(dst_lms[0]);
            dst_pq[1] = fast_pq_oetf_10k(dst_lms[1]);
            dst_pq[2] = fast_pq_oetf_10k(dst_lms[2]);
            fast_lms2ipt(dst_pq, mapped);

            float e0 = r->perceptual_deadzone;
            float t = (e0 == 1.0f) ? (C / maxC < 1.0f ? 0.0f : 1.0f)
                                   : av_clipf((C / maxC - e0) / (1.0f - e0), 0.0f, 1.0f);
            float k = t * t * (3.0f - 2.0f * t) * r->perceptual_strength;
            ipt[0] += (mapped[0] - ipt[0]) * k;
            ipt[1] += (mapped[1] - ipt[1]) * k;
            ipt[2] += (mapped[2] - ipt[2]) * k;

            fast_ipt2lms(ipt, tmp_pq);
            tmp_lms[0] = fast_pq_eotf_10k(tmp_pq[0]);
            tmp_lms[1] = fast_pq_eotf_10k(tmp_pq[1]);
            tmp_lms[2] = fast_pq_eotf_10k(tmp_pq[2]);
            fast_mat3(r->dst_lms_to_rgb, tmp_lms, dst_rgb10k);

            float maxRGB = fmaxf(dst_rgb10k[0], fmaxf(dst_rgb10k[1], dst_rgb10k[2]));
            for (int c = 0; c < 3; c++) {
                dst_rgb10k[c] = fmaxf(fast_softclip(dst_rgb10k[c], maxRGB, r->gamut_max_rgb, r->softclip_knee),
                                      r->gamut_min_rgb);
            }
        }
    } else {
        float tmp_pq[3], tmp_lms[3];
        fast_ipt2lms(ipt, tmp_pq);
        tmp_lms[0] = fast_pq_eotf_10k(tmp_pq[0]);
        tmp_lms[1] = fast_pq_eotf_10k(tmp_pq[1]);
        tmp_lms[2] = fast_pq_eotf_10k(tmp_pq[2]);
        fast_mat3(r->dst_lms_to_rgb, tmp_lms, dst_rgb10k);
    }

    const float k10k_to_sdr = 10000.0f / SILO_SDR_WHITE_NITS;
    float rgb_out[3];
    float inv_span = 1.0f / fmaxf(r->dst_max_norm - r->dst_min_norm, 1e-6f);
    for (int c = 0; c < 3; c++) {
        float lin = dst_rgb10k[c] * k10k_to_sdr;
        if (r->dst_trc == SILO_OUT_TRC_BT1886) {
            float v = av_clipf(lin, 0.0f, 1.0f);
            rgb_out[c] = av_clipf(fast_pow_bits(v * r->bt1886_inv_a, 1.0f / 2.4f,
                                                k_pow_inv24_exp, k_pow_inv24_mant) - r->bt1886_b,
                                  0.0f, 1.0f);
        } else if (r->dst_trc == SILO_OUT_TRC_BT709) {
            float v = av_clipf((lin - r->dst_min_norm) * inv_span, 0.0f, 1.0f);
            rgb_out[c] = (v < 0.018f) ? (4.5f * v) : (1.099f * powf(v, 0.45f) - 0.099f);
        } else if (r->dst_trc == SILO_OUT_TRC_SRGB) {
            float v = av_clipf((lin - r->dst_min_norm) * inv_span, 0.0f, 1.0f);
            rgb_out[c] = (v < 0.0031308f) ? (12.92f * v)
                : (1.055f * fast_pow_bits(v, 1.0f / 2.4f, k_pow_inv24_exp, k_pow_inv24_mant) - 0.055f);
        } else {
            float v = av_clipf((lin - r->dst_min_norm) * inv_span, 0.0f, 1.0f);
            rgb_out[c] = powf(v, 1.0f / 2.2f);
        }
    }

    float yuv[3];
    fast_mat3(r->rgb_to_yuv, rgb_out, yuv);
    *y_out  = av_clipf(yuv[0] + r->rgb_to_yuv_offset[0], 0.0f, 1.0f);
    *cb_out = av_clipf(yuv[1] + r->rgb_to_yuv_offset[1], 0.0f, 1.0f);
    *cr_out = av_clipf(yuv[2] + r->rgb_to_yuv_offset[2], 0.0f, 1.0f);
}

static inline void fast_eval_ycbcr(const SiloColorResolved *restrict r,
                                   const uint16_t *restrict gamut_lut,
                                   float y_in, float cb_in, float cr_in,
                                   float *y_out, float *cb_out, float *cr_out)
{
    if (r->src_is_dovi_ipt) {
        if (!gamut_lut) {
            silo_color_eval_ycbcr(r, y_in, cb_in, cr_in, y_out, cb_out, cr_out);
            return;
        }
        float sig[3] = {
            av_clipf(y_in,  0.0f, 1.0f),
            av_clipf(cb_in, 0.0f, 1.0f),
            av_clipf(cr_in, 0.0f, 1.0f),
        };
        float in_s[3] = { sig[0], sig[1], sig[2] };
        for (int c = 0; c < 3; c++) {
            const SiloDoviComp *comp = &r->dovi.comp[c];
            if (comp->num_pivots < 2) {
                sig[c] = in_s[c];
                continue;
            }
            float sv = in_s[c];
            int seg = 0;
            for (int i = 1; i < comp->num_pivots - 1; i++)
                if (sv >= comp->pivots[i]) seg = i;
            float ov;
            if (comp->method[seg] == 0) {
                ov = (comp->poly_coeffs[seg][2] * sv + comp->poly_coeffs[seg][1]) * sv +
                     comp->poly_coeffs[seg][0];
            } else {
                int order = comp->mmr_order[seg];
                float r0 = in_s[0], r1 = in_s[1], r2 = in_s[2];
                float rr0 = r0 * r1, rr1 = r0 * r2, rr2 = r1 * r2, rr3 = rr0 * r2;
                float v0 = r0, v1 = r1, v2 = r2;
                float w0 = rr0, w1 = rr1, w2 = rr2, w3 = rr3;
                ov = comp->mmr_constant[seg];
                for (int j = 0; j < order && j < 3; j++) {
                    const float *mc = comp->mmr_coeffs[seg][j];
                    ov += mc[0] * v0 + mc[1] * v1 + mc[2] * v2 +
                          mc[3] * w0 + mc[4] * w1 + mc[5] * w2 + mc[6] * w3;
                    v0 *= r0; v1 *= r1; v2 *= r2;
                    w0 *= rr0; w1 *= rr1; w2 *= rr2; w3 *= rr3;
                }
            }
            sig[c] = av_clipf(ov, comp->pivots[0], comp->pivots[comp->num_pivots - 1]);
        }
        float lmspq_dv[3];
        fast_mat3(r->yuv_to_rgb, sig, lmspq_dv);
        lmspq_dv[0] += r->yuv_to_rgb_offset[0];
        lmspq_dv[1] += r->yuv_to_rgb_offset[1];
        lmspq_dv[2] += r->yuv_to_rgb_offset[2];
        float lms_dv[3] = {
            fast_pq_eotf_10k(lmspq_dv[0]),
            fast_pq_eotf_10k(lmspq_dv[1]),
            fast_pq_eotf_10k(lmspq_dv[2]),
        };
        float rgb_bt2020[3], lms10k[3];
        fast_mat3(r->dovi_lms_to_bt2020, lms_dv, rgb_bt2020);
        rgb_bt2020[0] = fmaxf(rgb_bt2020[0], 0.0f);
        rgb_bt2020[1] = fmaxf(rgb_bt2020[1], 0.0f);
        rgb_bt2020[2] = fmaxf(rgb_bt2020[2], 0.0f);
        fast_mat3(r->src_rgb_to_lms, rgb_bt2020, lms10k);
        fast_eval_from_lms10k(r, lms10k, gamut_lut, y_out, cb_out, cr_out);
        return;
    }

    float sig[3] = { y_in, cb_in, cr_in };
    float rgb_nl[3];
    fast_mat3(r->yuv_to_rgb, sig, rgb_nl);
    rgb_nl[0] += r->yuv_to_rgb_offset[0];
    rgb_nl[1] += r->yuv_to_rgb_offset[1];
    rgb_nl[2] += r->yuv_to_rgb_offset[2];

    float rgb10k[3];
    if (r->src_trc == SILO_TRC_PQ) {
        rgb10k[0] = fast_pq_eotf_10k(rgb_nl[0]);
        rgb10k[1] = fast_pq_eotf_10k(rgb_nl[1]);
        rgb10k[2] = fast_pq_eotf_10k(rgb_nl[2]);
    } else if (r->src_trc == SILO_TRC_HLG) {
        const float b = r->hlg_black_lift;
        const float scale_b = 1.0f - b;
        float e[3];
        for (int c = 0; c < 3; c++) {
            float v = scale_b * fmaxf(rgb_nl[c], 0.0f) + b;
            if (v <= 0.5f)
                e[c] = 4.0f * v * v;
            else
                e[c] = expf((v - 0.55991073f) / 0.17883277f) + 0.28466892f;
            e[c] *= (1.0f / 12.0f);
        }
        float ys = fmaxf(r->src_luma_coeffs[0] * e[0] +
                         r->src_luma_coeffs[1] * e[1] +
                         r->src_luma_coeffs[2] * e[2], 0.0f);
        float ootf = r->hlg_peak_norm * powf(ys, r->hlg_gamma - 1.0f) * (SILO_SDR_WHITE_NITS / 10000.0f);
        rgb10k[0] = e[0] * ootf;
        rgb10k[1] = e[1] * ootf;
        rgb10k[2] = e[2] * ootf;
    } else {
        const float sdr_to_10k = SILO_SDR_WHITE_NITS / 10000.0f;
        for (int c = 0; c < 3; c++) {
            float v = av_clipf(rgb_nl[c], 0.0f, 1.0f);
            rgb10k[c] = powf(v, 2.4f) * sdr_to_10k;
        }
    }

    float lms10k[3];
    fast_mat3(r->src_rgb_to_lms, rgb10k, lms10k);
    fast_eval_from_lms10k(r, lms10k, gamut_lut, y_out, cb_out, cr_out);
}

/* 4x4 ordered Bayer matrix in Q7 [4..124], mean = 64 (0.5 LSB) */
static const int16_t k_bayer4x4_q7[4][4] = {
    {  4,  68,  20,  84 },
    { 100,  36, 116,  52 },
    {  28,  92,  12,  76 },
    { 124,  60, 108,  44 },
};

static inline void compute_axis_map(const SiloColorResolved *r, int ny, int nc,
                                    int bit_depth, SiloAxisMap map[3])
{
    const double max_sample = (double)((1 << bit_depth) - 1);
    const double pow2_b     = (double)(1 << bit_depth);
    const int dims[3] = { ny, nc, nc };
    for (int c = 0; c < 3; c++) {
        double span = (double)(dims[c] - 1) * 32768.0 * (double)(1 << SILO_AXIS_SHIFT);
        map[c].scale_fx  = (int32_t)llround((double)r->lut_scale[c] * span / max_sample);
        map[c].offset_fx = (int32_t)llround((double)r->lut_offset[c] * span) + (1 << (SILO_AXIS_SHIFT - 1));
        map[c].max_fx    = (dims[c] - 1) * 32768 - 1;

        double k16 = (double)r->lut_scale[c] * (double)(dims[c] - 1) * 512.0 * pow2_b / max_sample;
        double nof = -(double)r->lut_offset[c] * (double)(dims[c] - 1) * 512.0;
        /* Compensate for -0.5 truncation of vpmulhuw so exact endpoints/midpoints hit integer grid nodes. */
        if (nof > 0.5)
            nof -= 0.5;
        else
            nof = 0.0;
        map[c].k_u16     = (uint16_t)av_clip((int)llround(k16), 0, 65535);
        map[c].neg_off16 = (uint16_t)av_clip((int)llround(nof), 0, 65535);
        map[c].max_q9    = (uint16_t)((dims[c] - 1) * 512 - 1);
        map[c].shift_u16 = (uint16_t)(16 - bit_depth);
    }
}

static inline int desc_matches(const SiloFrameColorDesc *a, const SiloFrameColorDesc *b)
{
    if (!a->dovi.active && !b->dovi.active && !a->hdr10p.active && !b->hdr10p.active)
        return memcmp(a, b, offsetof(SiloFrameColorDesc, hdr10p)) == 0;
    if (a->dovi.active != b->dovi.active || a->hdr10p.active != b->hdr10p.active)
        return 0;
    if (memcmp(a, b, offsetof(SiloFrameColorDesc, hdr10p)) != 0)
        return 0;
    if (a->hdr10p.active && memcmp(&a->hdr10p, &b->hdr10p, sizeof(a->hdr10p)) != 0)
        return 0;
    if (a->dovi.active && memcmp(&a->dovi, &b->dovi, sizeof(a->dovi)) != 0)
        return 0;
    return 1;
}

/* ---- Parallel 48x32x256 ICh Perceptual Gamut 3D LUT builder ---- */

static uint64_t cpu_fnv1a_bytes(const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t compute_gamut_lut_hash(const SiloColorResolved *r)
{
    uint64_t h = 14695981039346656037ULL;
    h ^= cpu_fnv1a_bytes(r->src_lms_to_rgb, sizeof(r->src_lms_to_rgb));
    h *= 1099511628211ULL;
    h ^= cpu_fnv1a_bytes(r->dst_rgb_to_lms, sizeof(r->dst_rgb_to_lms));
    h *= 1099511628211ULL;
    h ^= cpu_fnv1a_bytes(r->dst_lms_to_rgb, sizeof(r->dst_lms_to_rgb));
    h *= 1099511628211ULL;
    float fvals[7] = {
        r->gamut_min_pq, r->gamut_max_pq,
        r->gamut_min_rgb, r->gamut_max_rgb,
        r->perceptual_deadzone, r->perceptual_strength, r->softclip_knee
    };
    h ^= cpu_fnv1a_bytes(fvals, sizeof(fvals));
    return h;
}

typedef struct GamutLutBuildTask {
    const SiloColorResolved *resolved;
    uint16_t *glut;
} GamutLutBuildTask;

static int build_gamut_lut_slice(AVFilterContext *ctx, void *arg, int jobnr, int nb_jobs)
{
    const GamutLutBuildTask *t = (const GamutLutBuildTask *)arg;
    const SiloColorResolved *r = t->resolved;
    const int h_start = (SILO_GAMUT_LUT_H * jobnr) / nb_jobs;
    const int h_end   = (SILO_GAMUT_LUT_H * (jobnr + 1)) / nb_jobs;
    if (h_start >= h_end)
        return 0;

    const float pi = 3.14159265358979323846f;
    const float i_min = r->gamut_min_pq, i_span = r->gamut_max_pq - r->gamut_min_pq;
    const float inv_i = 1.0f / (float)(SILO_GAMUT_LUT_I - 1);
    const float inv_c = 1.0f / (float)(SILO_GAMUT_LUT_C - 1);
    const float inv_h = 1.0f / (float)(SILO_GAMUT_LUT_H - 1);

    for (int ih = h_start; ih < h_end; ih++) {
        float h = -pi + 2.0f * pi * ((float)ih * inv_h);
        float ch = cosf(h), sh = sinf(h);
        float maxC = fast_eval_hue_max_c(r, h);

        for (int ic = 0; ic < SILO_GAMUT_LUT_C; ic++) {
            float C = 0.5f * ((float)ic * inv_c);
            float P0 = C * ch, T0 = C * sh;
            float e0 = r->perceptual_deadzone;
            float st = (e0 == 1.0f) ? (C / maxC < 1.0f ? 0.0f : 1.0f)
                                    : av_clipf((C / maxC - e0) / (1.0f - e0), 0.0f, 1.0f);
            float k = st * st * (3.0f - 2.0f * st) * r->perceptual_strength;
            uint16_t *row = t->glut + ((size_t)ih * SILO_GAMUT_LUT_C + (size_t)ic) * SILO_GAMUT_LUT_I * 4;

            for (int ii = 0; ii < SILO_GAMUT_LUT_I; ii++) {
                float I0 = i_min + ((float)ii * inv_i) * i_span;
                float ipt[3] = { I0, P0, T0 };
                float tmp_pq[3], tmp_lms[3], src_rgb[3], dst_lms[3], dst_pq[3], mapped[3];

                fast_ipt2lms(ipt, tmp_pq);
                tmp_lms[0] = fast_pq_eotf_10k(tmp_pq[0]);
                tmp_lms[1] = fast_pq_eotf_10k(tmp_pq[1]);
                tmp_lms[2] = fast_pq_eotf_10k(tmp_pq[2]);
                fast_mat3(r->src_lms_to_rgb, tmp_lms, src_rgb);
                fast_mat3(r->dst_rgb_to_lms, src_rgb, dst_lms);
                dst_pq[0] = fast_pq_oetf_10k(dst_lms[0]);
                dst_pq[1] = fast_pq_oetf_10k(dst_lms[1]);
                dst_pq[2] = fast_pq_oetf_10k(dst_lms[2]);
                fast_lms2ipt(dst_pq, mapped);

                ipt[0] += (mapped[0] - ipt[0]) * k;
                ipt[1] += (mapped[1] - ipt[1]) * k;
                ipt[2] += (mapped[2] - ipt[2]) * k;

                float dst_rgb[3];
                fast_ipt2lms(ipt, tmp_pq);
                tmp_lms[0] = fast_pq_eotf_10k(tmp_pq[0]);
                tmp_lms[1] = fast_pq_eotf_10k(tmp_pq[1]);
                tmp_lms[2] = fast_pq_eotf_10k(tmp_pq[2]);
                fast_mat3(r->dst_lms_to_rgb, tmp_lms, dst_rgb);

                float maxRGB = fmaxf(dst_rgb[0], fmaxf(dst_rgb[1], dst_rgb[2]));
                for (int c = 0; c < 3; c++) {
                    dst_rgb[c] = fmaxf(fast_softclip(dst_rgb[c], maxRGB, r->gamut_max_rgb, r->softclip_knee),
                                       r->gamut_min_rgb);
                }

                float out_ipt[3];
                fast_mat3(r->dst_rgb_to_lms, dst_rgb, dst_lms);
                dst_pq[0] = fast_pq_oetf_10k(dst_lms[0]);
                dst_pq[1] = fast_pq_oetf_10k(dst_lms[1]);
                dst_pq[2] = fast_pq_oetf_10k(dst_lms[2]);
                fast_lms2ipt(dst_pq, out_ipt);

                row[ii * 4 + 0] = (uint16_t)(av_clipf(out_ipt[0], 0.0f, 1.0f) * 65535.0f + 0.5f);
                row[ii * 4 + 1] = (uint16_t)(av_clipf(out_ipt[1] + (32768.0f / 65535.0f), 0.0f, 1.0f) * 65535.0f + 0.5f);
                row[ii * 4 + 2] = (uint16_t)(av_clipf(out_ipt[2] + (32768.0f / 65535.0f), 0.0f, 1.0f) * 65535.0f + 0.5f);
                row[ii * 4 + 3] = 65535;
            }
        }
    }
    return 0;
}

static int ensure_cpu_gamut_lut(AVFilterContext *ctx, const SiloColorResolved *r)
{
    SiloTonemapContext *s = ctx->priv;
    if (!r->need_gamut_map || r->gamut_mode != SILO_GAMUT_PERCEPTUAL)
        return 0;

    uint64_t ghash = compute_gamut_lut_hash(r);
    if (s->gamut_lut_valid && s->gamut_lut && s->gamut_lut_hash == ghash)
        return 0;

    if (!s->gamut_lut) {
        size_t elems = (size_t)SILO_GAMUT_LUT_I * SILO_GAMUT_LUT_C * SILO_GAMUT_LUT_H * 4;
        s->gamut_lut = av_malloc(elems * sizeof(uint16_t));
        if (!s->gamut_lut)
            return AVERROR(ENOMEM);
    }

    GamutLutBuildTask gtask = {
        .resolved = r,
        .glut     = s->gamut_lut,
    };
    int nb_jobs = FFMIN(SILO_GAMUT_LUT_H, ff_filter_get_nb_threads(ctx));
    if (nb_jobs < 1)
        nb_jobs = 1;
    ff_filter_execute(ctx, build_gamut_lut_slice, &gtask, NULL, nb_jobs);

    s->gamut_lut_hash  = ghash;
    s->gamut_lut_valid = 1;
    return 0;
}

/* ---- Parallel 3D LUT builder ---- */

typedef struct LutBuildTask {
    const SiloColorResolved *resolved;
    const uint16_t *gamut_lut;
    uint16_t *lut64;
    int ny;
    int nc;
    int is_dovi_pq_rgb_in;
} LutBuildTask;

/* Round toward zero to half-float precision (valid above the half subnormal range, i.e. for
 * the [0, 1] colour values used here). The reference keeps its results in 16-bit float targets. */
static inline float silo_trunc_half_f(float f)
{
    union { float f; uint32_t u; } v = { .f = f };
    if (f < 6.2e-5f)
        return f;
    v.u &= 0xFFFFE000u;
    return v.f;
}

static int build_lut_slice(AVFilterContext *ctx, void *arg, int jobnr, int nb_jobs)
{
    const LutBuildTask *t = (const LutBuildTask *)arg;
    const SiloColorResolved *r = t->resolved;
    const int y_start = (t->ny * jobnr) / nb_jobs;
    const int y_end   = (t->ny * (jobnr + 1)) / nb_jobs;
    if (y_start >= y_end)
        return 0;

    const float inv_y  = 1.0f / (float)(t->ny - 1);
    const float inv_c  = 1.0f / (float)(t->nc - 1);

    if (t->is_dovi_pq_rgb_in) {
        /* PQ-encoded BT.2020 (R', G', B') in [0..1]^3 -> SDR YCbCr Q15 (for Mitchell-scaled DV P5) */
        for (int ir = y_start; ir < y_end; ir++) {
            float r_lin = fast_pq_eotf_10k((float)ir * inv_y);
            for (int ib = 0; ib < t->nc; ib++) {
                float b_lin = fast_pq_eotf_10k((float)ib * inv_c);
                uint16_t *row = t->lut64 + ((size_t)(ir * t->nc + ib) * (size_t)t->nc) * 4;
                for (int ig = 0; ig < t->nc; ig++) {
                    float g_lin = fast_pq_eotf_10k((float)ig * inv_c);
                    float rgb10k[3] = { r_lin, g_lin, b_lin };
                    float lms10k[3];
                    fast_mat3(r->src_rgb_to_lms, rgb10k, lms10k);
                    float oy, ocb, ocr;
                    fast_eval_from_lms10k(r, lms10k, t->gamut_lut, &oy, &ocb, &ocr);
                    row[ig * 4 + 0] = (uint16_t)(silo_trunc_half_f(av_clipf(oy,  0.0f, 1.0f)) * 32640.0f + 0.5f);
                    row[ig * 4 + 1] = (uint16_t)(silo_trunc_half_f(av_clipf(ocb, 0.0f, 1.0f)) * 32640.0f + 0.5f);
                    row[ig * 4 + 2] = (uint16_t)(silo_trunc_half_f(av_clipf(ocr, 0.0f, 1.0f)) * 32640.0f + 0.5f);
                    row[ig * 4 + 3] = 0;
                }
            }
        }
        return 0;
    }

    const float y0     = r->lut_min[0], y_span  = r->lut_max[0] - r->lut_min[0];
    const float cb0    = r->lut_min[1], cb_span = r->lut_max[1] - r->lut_min[1];
    const float cr0    = r->lut_min[2], cr_span = r->lut_max[2] - r->lut_min[2];

    for (int iy = y_start; iy < y_end; iy++) {
        float y = y0 + ((float)iy * inv_y) * y_span;
        for (int icr = 0; icr < t->nc; icr++) {
            float cr = cr0 + ((float)icr * inv_c) * cr_span;
            uint16_t *row = t->lut64 + ((size_t)(iy * t->nc + icr) * (size_t)t->nc) * 4;
            for (int icb = 0; icb < t->nc; icb++) {
                float cb = cb0 + ((float)icb * inv_c) * cb_span;
                float oy, ocb, ocr;
                fast_eval_ycbcr(r, t->gamut_lut, y, cb, cr, &oy, &ocb, &ocr);
                row[icb * 4 + 0] = (uint16_t)(silo_trunc_half_f(av_clipf(oy,  0.0f, 1.0f)) * 32640.0f + 0.5f);
                row[icb * 4 + 1] = (uint16_t)(silo_trunc_half_f(av_clipf(ocb, 0.0f, 1.0f)) * 32640.0f + 0.5f);
                row[icb * 4 + 2] = (uint16_t)(silo_trunc_half_f(av_clipf(ocr, 0.0f, 1.0f)) * 32640.0f + 0.5f);
                row[icb * 4 + 3] = 0;
            }
        }
    }
    return 0;
}

static void resolve_lut_dims(const SiloTonemapOptions *opt, int use_mitchell_scaled,
                             const SiloFrameColorDesc *desc, int *out_ny, int *out_nc)
{
    if (opt->lut_size >= 17) {
        int n = av_clip(opt->lut_size, 17, 65);
        *out_ny = n;
        *out_nc = n;
        return;
    }
    switch (opt->quality) {
    case SILO_QUALITY_FAST:
        /* 39^3 = 59,319 entries (474 KB, L2-resident): largest odd cube fitting
         * in 16-bit indices (<= 65,535) with neutral chroma on exact center node 19
         * and zero power-of-2 cache-set aliasing. */
        *out_ny = 39;
        *out_nc = 39;
        break;
    case SILO_QUALITY_ULTRA:
        if (use_mitchell_scaled && desc && !desc->hdr10p.active && !desc->dovi.active) {
            *out_ny = 97;
            *out_nc = 97;
        } else {
            *out_ny = 65;
            *out_nc = 65;
        }
        break;
    case SILO_QUALITY_HIGH:
    default:
        *out_ny = 65;
        *out_nc = 65;
        break;
    }
}

static int get_or_build_lut(AVFilterContext *ctx, const SiloFrameColorDesc *desc,
                            SiloLutCacheEntry **out_entry)
{
    SiloTonemapContext *s = ctx->priv;
    int ny, nc;
    resolve_lut_dims(&s->opt, s->use_mitchell_scaled, desc, &ny, &nc);

    const int want_dovi_pq_in = (s->use_mitchell_scaled && !s->balanced && desc->dovi.active && desc->dovi.profile == 5);

    for (int i = 0; i < SILO_LUT_CACHE_SLOTS; i++) {
        SiloLutCacheEntry *e = &s->cache[i];
        if (e->valid && e->ny == ny && e->nc == nc &&
            e->is_dovi_pq_rgb_in == want_dovi_pq_in && e->lut64 != NULL &&
            desc_matches(&e->desc, desc)) {
            e->last_used = ++s->lru_counter;
            *out_entry = e;
            return 0;
        }
    }

    SiloColorResolved resolved;
    silo_color_resolve(&s->color_state, desc, &resolved);

    /*
     * Snap limited-range LUT endpoints to exact ITU-R legal black/white and
     * neutral-centered chroma (10-bit: Y in [64..940], Cb/Cr in [64..960]).
     * Pure black (Y=64) lands directly on grid node 0 with zero black-level
     * lift, and neutral chroma (Cb=Cr=512) lands on the exact center node
     * (N-1)/2 for odd grid sizes.
     */
    if (!resolved.src_is_dovi_ipt && desc->src_range == SILO_RANGE_LIMITED) {
        int bd = desc->src_bit_depth >= 8 ? desc->src_bit_depth : 10;
        float maxv = (float)((1 << bd) - 1);
        float cmin = (float)(16 << (bd - 8)) / maxv;
        float ymax = (float)(235 << (bd - 8)) / maxv;
        float cmax = (float)(240 << (bd - 8)) / maxv;
        resolved.lut_min[0] = cmin; resolved.lut_max[0] = ymax;
        resolved.lut_min[1] = cmin; resolved.lut_max[1] = cmax;
        resolved.lut_min[2] = cmin; resolved.lut_max[2] = cmax;
        for (int c = 0; c < 3; c++) {
            resolved.lut_scale[c]  = 1.0f / (resolved.lut_max[c] - resolved.lut_min[c]);
            resolved.lut_offset[c] = -resolved.lut_min[c] * resolved.lut_scale[c];
        }
        silo_color_rehash(&resolved);
    }

    int is_dovi_pq_rgb_in = (s->use_mitchell_scaled && !s->balanced && resolved.src_is_dovi_ipt);

    for (int i = 0; i < SILO_LUT_CACHE_SLOTS; i++) {
        SiloLutCacheEntry *e = &s->cache[i];
        if (e->valid && e->ny == ny && e->nc == nc && e->hash == resolved.hash &&
            e->is_dovi_pq_rgb_in == is_dovi_pq_rgb_in && e->lut64 != NULL) {
            e->desc = *desc;
            e->last_used = ++s->lru_counter;
            *out_entry = e;
            return 0;
        }
    }

    int victim = 0;
    uint64_t oldest = UINT64_MAX;
    for (int i = 0; i < SILO_LUT_CACHE_SLOTS; i++) {
        if (!s->cache[i].valid) {
            victim = i;
            break;
        }
        if (s->cache[i].last_used < oldest) {
            oldest = s->cache[i].last_used;
            victim = i;
        }
    }

    SiloLutCacheEntry *slot = &s->cache[victim];
    int gret = ensure_cpu_gamut_lut(ctx, &resolved);
    if (gret < 0)
        return gret;

    {
        const size_t needed_elems = (size_t)ny * (size_t)nc * (size_t)nc * 4;
        if (slot->lut64_elems < needed_elems || !slot->lut64) {
            av_freep(&slot->lut64);
            slot->lut64 = av_malloc(needed_elems * sizeof(uint16_t));
            if (!slot->lut64) {
                slot->valid = 0;
                slot->lut64_elems = 0;
                return AVERROR(ENOMEM);
            }
            slot->lut64_elems = needed_elems;
        }

        LutBuildTask task = {
            .resolved          = &resolved,
            .gamut_lut         = (resolved.need_gamut_map && resolved.gamut_mode == SILO_GAMUT_PERCEPTUAL) ? s->gamut_lut : NULL,
            .lut64             = slot->lut64,
            .ny                = ny,
            .nc                = nc,
            .is_dovi_pq_rgb_in = is_dovi_pq_rgb_in,
        };
        int nb_jobs = FFMIN(ny, ff_filter_get_nb_threads(ctx));
        if (nb_jobs < 1)
            nb_jobs = 1;
        ff_filter_execute(ctx, build_lut_slice, &task, NULL, nb_jobs);
    }

    slot->valid             = 1;
    slot->hash              = resolved.hash;
    slot->last_used         = ++s->lru_counter;
    slot->ny                = ny;
    slot->nc                = nc;
    slot->is_dovi_pq_rgb_in = is_dovi_pq_rgb_in;
    slot->desc              = *desc;
    slot->resolved          = resolved;

    *out_entry = slot;
    return 0;
}

/* ---- Scalar tetrahedral lookup (portable fallback & row tail handler) ---- */

static inline void eval_tetra_scalar(const uint16_t *restrict lut64,
                                     int sy, int scr,
                                     const SiloAxisMap map[3],
                                     int y_s, int cb_s, int cr_s,
                                     int *out_y, int *out_cb, int *out_cr)
{
    int32_t py  = (y_s  * map[0].scale_fx + map[0].offset_fx) >> SILO_AXIS_SHIFT;
    int32_t pcb = (cb_s * map[1].scale_fx + map[1].offset_fx) >> SILO_AXIS_SHIFT;
    int32_t pcr = (cr_s * map[2].scale_fx + map[2].offset_fx) >> SILO_AXIS_SHIFT;

    if (py  < 0) py  = 0; else if (py  > map[0].max_fx) py  = map[0].max_fx;
    if (pcb < 0) pcb = 0; else if (pcb > map[1].max_fx) pcb = map[1].max_fx;
    if (pcr < 0) pcr = 0; else if (pcr > map[2].max_fx) pcr = map[2].max_fx;

    int iy  = py  >> 15, fy  = py  & 0x7FFF;
    int icb = pcb >> 15, fcb = pcb & 0x7FFF;
    int icr = pcr >> 15, fcr = pcr & 0x7FFF;

    int base = iy * sy + icr * scr + icb;
    int d1, d12, f1, f2, f3;
    if (fy >= fcb) {
        if (fcb >= fcr) {
            f1 = fy;  f2 = fcb; f3 = fcr; d1 = sy;  d12 = sy + 1;
        } else if (fy >= fcr) {
            f1 = fy;  f2 = fcr; f3 = fcb; d1 = sy;  d12 = sy + scr;
        } else {
            f1 = fcr; f2 = fy;  f3 = fcb; d1 = scr; d12 = scr + sy;
        }
    } else {
        if (fcr > fcb) {
            f1 = fcr; f2 = fcb; f3 = fy;  d1 = scr; d12 = scr + 1;
        } else if (fcr > fy) {
            f1 = fcb; f2 = fcr; f3 = fy;  d1 = 1;   d12 = 1 + scr;
        } else {
            f1 = fcb; f2 = fy;  f3 = fcr; d1 = 1;   d12 = 1 + sy;
        }
    }

    const uint16_t *p0 = lut64 + (size_t)base * 4;
    const uint16_t *p1 = lut64 + (size_t)(base + d1) * 4;
    const uint16_t *p2 = lut64 + (size_t)(base + d12) * 4;
    const uint16_t *p3 = lut64 + (size_t)(base + sy + scr + 1) * 4;

    int c0y = p0[0], c1y = p1[0], c2y = p2[0], c3y = p3[0];
    int c0u = p0[1], c1u = p1[1], c2u = p2[1], c3u = p3[1];
    int c0v = p0[2], c1v = p1[2], c2v = p2[2], c3v = p3[2];

    *out_y  = c0y + (((c1y - c0y) * f1 + 16384) >> 15)
                  + (((c2y - c1y) * f2 + 16384) >> 15)
                  + (((c3y - c2y) * f3 + 16384) >> 15);
    *out_cb = c0u + (((c1u - c0u) * f1 + 16384) >> 15)
                  + (((c2u - c1u) * f2 + 16384) >> 15)
                  + (((c3u - c2u) * f3 + 16384) >> 15);
    *out_cr = c0v + (((c1v - c0v) * f1 + 16384) >> 15)
                  + (((c2v - c1v) * f2 + 16384) >> 15)
                  + (((c3v - c2v) * f3 + 16384) >> 15);
}

static inline int read_y_sample(const uint8_t *row, int x, enum AVPixelFormat fmt)
{
    switch (fmt) {
    case AV_PIX_FMT_YUV420P10LE:
    case AV_PIX_FMT_YUV420P12LE:
        return ((const uint16_t *)row)[x];
    case AV_PIX_FMT_P010LE:
        return ((const uint16_t *)row)[x] >> 6;
    case AV_PIX_FMT_YUV420P:
    case AV_PIX_FMT_NV12:
    default:
        return row[x];
    }
}

static inline void read_uv_sample(const uint8_t *u_row, const uint8_t *v_row,
                                  int cx, enum AVPixelFormat fmt, int *u, int *v)
{
    switch (fmt) {
    case AV_PIX_FMT_YUV420P10LE:
    case AV_PIX_FMT_YUV420P12LE:
        *u = ((const uint16_t *)u_row)[cx];
        *v = ((const uint16_t *)v_row)[cx];
        break;
    case AV_PIX_FMT_P010LE: {
        const uint16_t *uv = (const uint16_t *)u_row;
        *u = uv[cx * 2 + 0] >> 6;
        *v = uv[cx * 2 + 1] >> 6;
        break;
    }
    case AV_PIX_FMT_NV12:
        *u = u_row[cx * 2 + 0];
        *v = u_row[cx * 2 + 1];
        break;
    case AV_PIX_FMT_YUV420P:
    default:
        *u = u_row[cx];
        *v = v_row[cx];
        break;
    }
}

static inline void write_uv_out(uint8_t *dst_u, uint8_t *dst_v, int cx,
                                enum AVPixelFormat out_fmt, uint8_t u8, uint8_t v8)
{
    if (out_fmt == AV_PIX_FMT_NV12) {
        dst_u[cx * 2 + 0] = u8;
        dst_u[cx * 2 + 1] = v8;
    } else {
        dst_u[cx] = u8;
        dst_v[cx] = v8;
    }
}

typedef struct RowParams {
    const uint16_t *lut64;
    int sy;
    int scr;
    int lut_total;
    SiloAxisMap map[3];
    enum AVPixelFormat in_fmt;
    enum AVPixelFormat out_fmt;
    int chroma_fast;
    int topleft_chroma;
    int cosited_chroma;
    int dither;
    int width;
    int cy;
} RowParams;

static void process_row_pair_scalar_tail(const RowParams *p,
                                         const uint8_t *restrict src_y0, const uint8_t *restrict src_y1,
                                         const uint8_t *restrict src_u_prev, const uint8_t *restrict src_u_cur, const uint8_t *restrict src_u_next,
                                         const uint8_t *restrict src_v_prev, const uint8_t *restrict src_v_cur, const uint8_t *restrict src_v_next,
                                         uint8_t *restrict dst_y0, uint8_t *restrict dst_y1,
                                         uint8_t *restrict dst_u, uint8_t *restrict dst_v,
                                         int cx_start, int cw,
                                         int prev_odd_u, int prev_odd_v)
{
    const int y0_idx = (p->cy * 2) & 3;
    const int y1_idx = (p->cy * 2 + 1) & 3;
    const int u_idx  = p->cy & 3;
    const enum AVPixelFormat ifmt = p->in_fmt;

    for (int cx = cx_start; cx < cw; cx++) {
        int x0 = cx * 2;
        int x1 = x0 + 1;
        int cx_r = (cx + 1 < cw) ? cx + 1 : cw - 1;

        int u00, v00, u01, v01, u10, v10, u11, v11;
        if (p->chroma_fast) {
            int uc, vc;
            read_uv_sample(src_u_cur, src_v_cur, cx, ifmt, &uc, &vc);
            u00 = u01 = u10 = u11 = uc;
            v00 = v01 = v10 = v11 = vc;
        } else {
            int uc, vc, ur, vr;
            read_uv_sample(src_u_cur, src_v_cur, cx, ifmt, &uc, &vc);
            read_uv_sample(src_u_cur, src_v_cur, cx_r, ifmt, &ur, &vr);
            if (p->topleft_chroma) {
                int un, vn, unr, vnr;
                read_uv_sample(src_u_next, src_v_next, cx, ifmt, &un, &vn);
                read_uv_sample(src_u_next, src_v_next, cx_r, ifmt, &unr, &vnr);
                u00 = uc;
                v00 = vc;
                u01 = (uc + ur + 1) >> 1;
                v01 = (vc + vr + 1) >> 1;
                u10 = (uc + un + 1) >> 1;
                v10 = (vc + vn + 1) >> 1;
                int u_br = (ur + unr + 1) >> 1;
                int v_br = (vr + vnr + 1) >> 1;
                u11 = (u10 + u_br + 1) >> 1;
                v11 = (v10 + v_br + 1) >> 1;
            } else {
                int up, vp, upr, vpr, un, vn, unr, vnr;
                read_uv_sample(src_u_prev, src_v_prev, cx, ifmt, &up, &vp);
                read_uv_sample(src_u_prev, src_v_prev, cx_r, ifmt, &upr, &vpr);
                read_uv_sample(src_u_next, src_v_next, cx, ifmt, &un, &vn);
                read_uv_sample(src_u_next, src_v_next, cx_r, ifmt, &unr, &vnr);
                u00 = (3 * uc + up + 2) >> 2;
                v00 = (3 * vc + vp + 2) >> 2;
                int u0r = (3 * ur + upr + 2) >> 2;
                int v0r = (3 * vr + vpr + 2) >> 2;
                u01 = (u00 + u0r + 1) >> 1;
                v01 = (v00 + v0r + 1) >> 1;

                u10 = (3 * uc + un + 2) >> 2;
                v10 = (3 * vc + vn + 2) >> 2;
                int u1r = (3 * ur + unr + 2) >> 2;
                int v1r = (3 * vr + vnr + 2) >> 2;
                u11 = (u10 + u1r + 1) >> 1;
                v11 = (v10 + v1r + 1) >> 1;
            }
        }

        int oy00, ou00, ov00, oy01, ou01, ov01;
        int oy10, ou10, ov10, oy11, ou11, ov11;
        eval_tetra_scalar(p->lut64, p->sy, p->scr, p->map,
                          read_y_sample(src_y0, x0, ifmt), u00, v00, &oy00, &ou00, &ov00);
        eval_tetra_scalar(p->lut64, p->sy, p->scr, p->map,
                          read_y_sample(src_y0, x1, ifmt), u01, v01, &oy01, &ou01, &ov01);
        eval_tetra_scalar(p->lut64, p->sy, p->scr, p->map,
                          read_y_sample(src_y1, x0, ifmt), u10, v10, &oy10, &ou10, &ov10);
        eval_tetra_scalar(p->lut64, p->sy, p->scr, p->map,
                          read_y_sample(src_y1, x1, ifmt), u11, v11, &oy11, &ou11, &ov11);

        int eu = (ou00 + ou10 + 1) >> 1;
        int ev = (ov00 + ov10 + 1) >> 1;
        int ou = (ou01 + ou11 + 1) >> 1;
        int ov = (ov01 + ov11 + 1) >> 1;

        int fu, fv;
        if (p->cosited_chroma && !p->chroma_fast) {
            int lu = (cx == 0) ? eu : prev_odd_u;
            int lv = (cx == 0) ? ev : prev_odd_v;
            fu = (eu + ((lu + ou + 1) >> 1) + 1) >> 1;
            fv = (ev + ((lv + ov + 1) >> 1) + 1) >> 1;
        } else {
            fu = (eu + ou + 1) >> 1;
            fv = (ev + ov + 1) >> 1;
        }
        prev_odd_u = ou;
        prev_odd_v = ov;

        if (p->dither) {
            int d00 = k_bayer4x4_q7[y0_idx][x0 & 3];
            int d01 = k_bayer4x4_q7[y0_idx][x1 & 3];
            int d10 = k_bayer4x4_q7[y1_idx][x0 & 3];
            int d11 = k_bayer4x4_q7[y1_idx][x1 & 3];
            int dc  = k_bayer4x4_q7[u_idx][cx & 3];
            dst_y0[x0] = (uint8_t)av_clip_uint8((oy00 + d00) >> 7);
            dst_y0[x1] = (uint8_t)av_clip_uint8((oy01 + d01) >> 7);
            dst_y1[x0] = (uint8_t)av_clip_uint8((oy10 + d10) >> 7);
            dst_y1[x1] = (uint8_t)av_clip_uint8((oy11 + d11) >> 7);
            write_uv_out(dst_u, dst_v, cx, p->out_fmt,
                         (uint8_t)av_clip_uint8((fu + dc) >> 7),
                         (uint8_t)av_clip_uint8((fv + dc) >> 7));
        } else {
            dst_y0[x0] = (uint8_t)((oy00 + 64) >> 7);
            dst_y0[x1] = (uint8_t)((oy01 + 64) >> 7);
            dst_y1[x0] = (uint8_t)((oy10 + 64) >> 7);
            dst_y1[x1] = (uint8_t)((oy11 + 64) >> 7);
            write_uv_out(dst_u, dst_v, cx, p->out_fmt,
                         (uint8_t)((fu + 64) >> 7),
                         (uint8_t)((fv + 64) >> 7));
        }
    }
}

/* ==========================================================================
 * AVX-512 (F + BW + DQ + VL) Double-Buffered 32-Pixel Tetrahedral Kernel
 *
 * Zen 5 microarchitectural highlights:
 * - Processes ALL 32 pixels (row 0 + row 1 = 8 quads) simultaneously in 16-bit
 *   AVX-512 for axis mapping (vpmulhuw), 6-simplex classification (__mmask32),
 *   and fraction sorting (vpmaxsw/vpminsw).
 * - Software-pipelined 1-iteration double buffering of index buffers completely
 *   eliminates Zen 5 store-to-load forwarding (STLF) stalls.
 * - Packed 64-bit index loads (4x uint16_t or 2x uint32_t per load) + paired
 *   (c0, c3) lookup via pre-offset lut_all cuts stack load traffic by 4x.
 * - Parallel non-dependent vmovsd + vunpcklpd pairs unlock full 3-load/cycle
 *   throughput (~150-205 fps per single Zen 5 core on 4K!).
 * ========================================================================== */
#if defined(SILO_HAVE_X86_SIMD)

static const int16_t k_avx512_bcast0[32] __attribute__((aligned(64))) = {
     0, 0, 0, 0,  1, 1, 1, 1,  2, 2, 2, 2,  3, 3, 3, 3,
     4, 4, 4, 4,  5, 5, 5, 5,  6, 6, 6, 6,  7, 7, 7, 7
};
static const int16_t k_avx512_bcast1[32] __attribute__((aligned(64))) = {
     8, 8, 8, 8,  9, 9, 9, 9, 10,10,10,10, 11,11,11,11,
    12,12,12,12, 13,13,13,13, 14,14,14,14, 15,15,15,15
};
static const int16_t k_avx512_bcast2[32] __attribute__((aligned(64))) = {
    16,16,16,16, 17,17,17,17, 18,18,18,18, 19,19,19,19,
    20,20,20,20, 21,21,21,21, 22,22,22,22, 23,23,23,23
};
static const int16_t k_avx512_bcast3[32] __attribute__((aligned(64))) = {
    24,24,24,24, 25,25,25,25, 26,26,26,26, 27,27,27,27,
    28,28,28,28, 29,29,29,29, 30,30,30,30, 31,31,31,31
};
static const int16_t k_avx512_perm_y16[32] __attribute__((aligned(64))) = {
    0,4,8,12, 16,20,24,28, 32,36,40,44, 48,52,56,60,
    0,4,8,12, 16,20,24,28, 32,36,40,44, 48,52,56,60
};
static const int16_t k_avx512_perm_u16[32] __attribute__((aligned(64))) = {
    1,5,9,13, 17,21,25,29, 33,37,41,45, 49,53,57,61,
    1,5,9,13, 17,21,25,29, 33,37,41,45, 49,53,57,61
};
static const int16_t k_avx512_perm_v16[32] __attribute__((aligned(64))) = {
    2,6,10,14, 18,22,26,30, 34,38,42,46, 50,54,58,62,
    2,6,10,14, 18,22,26,30, 34,38,42,46, 50,54,58,62
};
static const int16_t k_avx512_perm_uv_planar[32] __attribute__((aligned(64))) = {
    1,5,9,13, 17,21,25,29, 2,6,10,14, 18,22,26,30,
    0,0,0,0,  0,0,0,0,     0,0,0,0,   0,0,0,0
};
static const int16_t k_avx512_perm_uv_nv12[32] __attribute__((aligned(64))) = {
    1,2, 5,6, 9,10, 13,14, 17,18, 21,22, 25,26, 29,30,
    0,0, 0,0, 0,0,  0,0,   0,0,   0,0,   0,0,   0,0
};
static const int16_t k_avx512_dup_pairs16[32] __attribute__((aligned(64))) = {
    0,0, 1,1, 2,2, 3,3, 4,4, 5,5, 6,6, 7,7,
    0,0, 1,1, 2,2, 3,3, 4,4, 5,5, 6,6, 7,7
};

/* Parallel non-dependent vmovsd + vunpcklpd with packed 64-bit index reads */
static SILO_ALWAYS_INLINE SILO_TARGET_AVX512 void
avx512_load8_pair_u16(const uint64_t *restrict lut, const uint64_t *restrict lut_all,
                      const uint16_t *restrict idx, __m512i *out_c0, __m512i *out_c3)
{
    uint64_t q0 = *(const uint64_t *)(idx + 0);
    size_t i0 = (uint16_t)q0,         i1 = (uint16_t)(q0 >> 16);
    size_t i2 = (uint16_t)(q0 >> 32), i3 = (uint16_t)(q0 >> 48);
    __m128d a0 = _mm_unpacklo_pd(_mm_load_sd((const double *)(lut     + i0)), _mm_load_sd((const double *)(lut     + i1)));
    __m128d a3 = _mm_unpacklo_pd(_mm_load_sd((const double *)(lut_all + i0)), _mm_load_sd((const double *)(lut_all + i1)));
    __m128d b0 = _mm_unpacklo_pd(_mm_load_sd((const double *)(lut     + i2)), _mm_load_sd((const double *)(lut     + i3)));
    __m128d b3 = _mm_unpacklo_pd(_mm_load_sd((const double *)(lut_all + i2)), _mm_load_sd((const double *)(lut_all + i3)));

    uint64_t q1 = *(const uint64_t *)(idx + 4);
    size_t i4 = (uint16_t)q1,         i5 = (uint16_t)(q1 >> 16);
    size_t i6 = (uint16_t)(q1 >> 32), i7 = (uint16_t)(q1 >> 48);
    __m128d c0 = _mm_unpacklo_pd(_mm_load_sd((const double *)(lut     + i4)), _mm_load_sd((const double *)(lut     + i5)));
    __m128d c3 = _mm_unpacklo_pd(_mm_load_sd((const double *)(lut_all + i4)), _mm_load_sd((const double *)(lut_all + i5)));
    __m128d d0 = _mm_unpacklo_pd(_mm_load_sd((const double *)(lut     + i6)), _mm_load_sd((const double *)(lut     + i7)));
    __m128d d3 = _mm_unpacklo_pd(_mm_load_sd((const double *)(lut_all + i6)), _mm_load_sd((const double *)(lut_all + i7)));

    __m256i lo0 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_castpd_si128(a0)), _mm_castpd_si128(b0), 1);
    __m256i hi0 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_castpd_si128(c0)), _mm_castpd_si128(d0), 1);
    *out_c0 = _mm512_inserti64x4(_mm512_castsi256_si512(lo0), hi0, 1);

    __m256i lo3 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_castpd_si128(a3)), _mm_castpd_si128(b3), 1);
    __m256i hi3 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_castpd_si128(c3)), _mm_castpd_si128(d3), 1);
    *out_c3 = _mm512_inserti64x4(_mm512_castsi256_si512(lo3), hi3, 1);
}

static SILO_ALWAYS_INLINE SILO_TARGET_AVX512 __m512i
avx512_load8_one_u16(const uint64_t *restrict lut, const uint16_t *restrict idx)
{
    uint64_t q0 = *(const uint64_t *)(idx + 0);
    uint64_t q1 = *(const uint64_t *)(idx + 4);
    __m128d a = _mm_unpacklo_pd(_mm_load_sd((const double *)(lut + (uint16_t)q0)),         _mm_load_sd((const double *)(lut + (uint16_t)(q0 >> 16))));
    __m128d b = _mm_unpacklo_pd(_mm_load_sd((const double *)(lut + (uint16_t)(q0 >> 32))), _mm_load_sd((const double *)(lut + (uint16_t)(q0 >> 48))));
    __m128d c = _mm_unpacklo_pd(_mm_load_sd((const double *)(lut + (uint16_t)q1)),         _mm_load_sd((const double *)(lut + (uint16_t)(q1 >> 16))));
    __m128d d = _mm_unpacklo_pd(_mm_load_sd((const double *)(lut + (uint16_t)(q1 >> 32))), _mm_load_sd((const double *)(lut + (uint16_t)(q1 >> 48))));
    __m256i lo = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_castpd_si128(a)), _mm_castpd_si128(b), 1);
    __m256i hi = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_castpd_si128(c)), _mm_castpd_si128(d), 1);
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}

static SILO_ALWAYS_INLINE SILO_TARGET_AVX512 void
avx512_load8_pair_u32(const uint64_t *restrict lut, const uint64_t *restrict lut_all,
                      const uint32_t *restrict idx, __m512i *out_c0, __m512i *out_c3)
{
    uint64_t q0 = *(const uint64_t *)(idx + 0);
    size_t i0 = (uint32_t)q0, i1 = (uint32_t)(q0 >> 32);
    __m128d a0 = _mm_unpacklo_pd(_mm_load_sd((const double *)(lut     + i0)), _mm_load_sd((const double *)(lut     + i1)));
    __m128d a3 = _mm_unpacklo_pd(_mm_load_sd((const double *)(lut_all + i0)), _mm_load_sd((const double *)(lut_all + i1)));

    uint64_t q1 = *(const uint64_t *)(idx + 2);
    size_t i2 = (uint32_t)q1, i3 = (uint32_t)(q1 >> 32);
    __m128d b0 = _mm_unpacklo_pd(_mm_load_sd((const double *)(lut     + i2)), _mm_load_sd((const double *)(lut     + i3)));
    __m128d b3 = _mm_unpacklo_pd(_mm_load_sd((const double *)(lut_all + i2)), _mm_load_sd((const double *)(lut_all + i3)));

    uint64_t q2 = *(const uint64_t *)(idx + 4);
    size_t i4 = (uint32_t)q2, i5 = (uint32_t)(q2 >> 32);
    __m128d c0 = _mm_unpacklo_pd(_mm_load_sd((const double *)(lut     + i4)), _mm_load_sd((const double *)(lut     + i5)));
    __m128d c3 = _mm_unpacklo_pd(_mm_load_sd((const double *)(lut_all + i4)), _mm_load_sd((const double *)(lut_all + i5)));

    uint64_t q3 = *(const uint64_t *)(idx + 6);
    size_t i6 = (uint32_t)q3, i7 = (uint32_t)(q3 >> 32);
    __m128d d0 = _mm_unpacklo_pd(_mm_load_sd((const double *)(lut     + i6)), _mm_load_sd((const double *)(lut     + i7)));
    __m128d d3 = _mm_unpacklo_pd(_mm_load_sd((const double *)(lut_all + i6)), _mm_load_sd((const double *)(lut_all + i7)));

    __m256i lo0 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_castpd_si128(a0)), _mm_castpd_si128(b0), 1);
    __m256i hi0 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_castpd_si128(c0)), _mm_castpd_si128(d0), 1);
    *out_c0 = _mm512_inserti64x4(_mm512_castsi256_si512(lo0), hi0, 1);

    __m256i lo3 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_castpd_si128(a3)), _mm_castpd_si128(b3), 1);
    __m256i hi3 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_castpd_si128(c3)), _mm_castpd_si128(d3), 1);
    *out_c3 = _mm512_inserti64x4(_mm512_castsi256_si512(lo3), hi3, 1);
}

static SILO_ALWAYS_INLINE SILO_TARGET_AVX512 __m512i
avx512_load8_one_u32(const uint64_t *restrict lut, const uint32_t *restrict idx)
{
    uint64_t q0 = *(const uint64_t *)(idx + 0);
    uint64_t q1 = *(const uint64_t *)(idx + 2);
    uint64_t q2 = *(const uint64_t *)(idx + 4);
    uint64_t q3 = *(const uint64_t *)(idx + 6);
    __m128d a = _mm_unpacklo_pd(_mm_load_sd((const double *)(lut + (uint32_t)q0)), _mm_load_sd((const double *)(lut + (uint32_t)(q0 >> 32))));
    __m128d b = _mm_unpacklo_pd(_mm_load_sd((const double *)(lut + (uint32_t)q1)), _mm_load_sd((const double *)(lut + (uint32_t)(q1 >> 32))));
    __m128d c = _mm_unpacklo_pd(_mm_load_sd((const double *)(lut + (uint32_t)q2)), _mm_load_sd((const double *)(lut + (uint32_t)(q2 >> 32))));
    __m128d d = _mm_unpacklo_pd(_mm_load_sd((const double *)(lut + (uint32_t)q3)), _mm_load_sd((const double *)(lut + (uint32_t)(q3 >> 32))));
    __m256i lo = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_castpd_si128(a)), _mm_castpd_si128(b), 1);
    __m256i hi = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_castpd_si128(c)), _mm_castpd_si128(d), 1);
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}

#define DEFINE_AVX512_INTERP8(SFX, IDX_T) \
static SILO_ALWAYS_INLINE SILO_TARGET_AVX512 __m512i \
avx512_interp8_##SFX(const uint64_t *restrict lut, const uint64_t *restrict lut_all, \
                     const IDX_T *restrict b0, const IDX_T *restrict b1, const IDX_T *restrict b2, \
                     __m512i f1_32, __m512i f2_32, __m512i f3_32, __m512i bcast_perm) \
{ \
    __m512i c0, c3; \
    avx512_load8_pair_##SFX(lut, lut_all, b0, &c0, &c3); \
    __m512i c1 = avx512_load8_one_##SFX(lut, b1); \
    __m512i c2 = avx512_load8_one_##SFX(lut, b2); \
    __m512i vf1 = _mm512_permutexvar_epi16(bcast_perm, f1_32); \
    __m512i vf2 = _mm512_permutexvar_epi16(bcast_perm, f2_32); \
    __m512i vf3 = _mm512_permutexvar_epi16(bcast_perm, f3_32); \
    __m512i res = _mm512_add_epi16(c0,  _mm512_mulhrs_epi16(_mm512_sub_epi16(c1, c0), vf1)); \
    res         = _mm512_add_epi16(res, _mm512_mulhrs_epi16(_mm512_sub_epi16(c2, c1), vf2)); \
    res         = _mm512_add_epi16(res, _mm512_mulhrs_epi16(_mm512_sub_epi16(c3, c2), vf3)); \
    return res; \
}

DEFINE_AVX512_INTERP8(u16, uint16_t)
DEFINE_AVX512_INTERP8(u32, uint32_t)

static SILO_ALWAYS_INLINE SILO_TARGET_AVX512 __m512i
avx512_map32_q9(__m512i s32, int shift_bits, __m512i k16, __m512i neg_off16, __m512i max_q9)
{
    __m512i shifted = _mm512_slli_epi16(s32, shift_bits);
    __m512i prod = _mm512_mulhi_epu16(shifted, k16);
    __m512i sub  = _mm512_subs_epu16(prod, neg_off16);
    return _mm512_min_epu16(sub, max_q9);
}

static SILO_ALWAYS_INLINE SILO_TARGET_AVX512 __m128i
avx512_map8_q9(__m128i s8, int shift_bits, __m128i k16, __m128i neg_off16, __m128i max_q9)
{
    __m128i shifted = _mm_slli_epi16(s8, shift_bits);
    __m128i prod = _mm_mulhi_epu16(shifted, k16);
    __m128i sub  = _mm_subs_epu16(prod, neg_off16);
    return _mm_min_epu16(sub, max_q9);
}

static SILO_ALWAYS_INLINE SILO_TARGET_AVX512 __m256i
avx512_load_y16_k(const uint8_t *restrict row, int x, int in_kind)
{
    if (in_kind == SILO_IN_420P10)
        return _mm256_loadu_si256((const __m256i *)((const uint16_t *)row + x));
    if (in_kind == SILO_IN_P010)
        return _mm256_srli_epi16(_mm256_loadu_si256((const __m256i *)((const uint16_t *)row + x)), 6);
    return _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(row + x)));
}

static SILO_ALWAYS_INLINE SILO_TARGET_AVX512 void
avx512_load_uv8_k(const uint8_t *restrict u_row, const uint8_t *restrict v_row, int cx,
                  int in_kind, __m128i *out_u, __m128i *out_v)
{
    if (in_kind == SILO_IN_420P10) {
        *out_u = _mm_loadu_si128((const __m128i *)((const uint16_t *)u_row + cx));
        *out_v = _mm_loadu_si128((const __m128i *)((const uint16_t *)v_row + cx));
    } else if (in_kind == SILO_IN_P010) {
        __m256i uv = _mm256_srli_epi16(_mm256_loadu_si256((const __m256i *)((const uint16_t *)u_row + cx * 2)), 6);
        const __m256i deint = _mm256_setr_epi8(
            0,1, 4,5, 8,9, 12,13, 2,3, 6,7, 10,11, 14,15,
            0,1, 4,5, 8,9, 12,13, 2,3, 6,7, 10,11, 14,15);
        __m256i s = _mm256_shuffle_epi8(uv, deint);
        __m128i lo = _mm256_castsi256_si128(s);
        __m128i hi = _mm256_extracti128_si256(s, 1);
        *out_u = _mm_unpacklo_epi64(lo, hi);
        *out_v = _mm_unpackhi_epi64(lo, hi);
    } else if (in_kind == SILO_IN_NV12) {
        __m128i uv = _mm_loadu_si128((const __m128i *)(u_row + cx * 2));
        const __m128i shuf = _mm_setr_epi8(0,2,4,6,8,10,12,14, 1,3,5,7,9,11,13,15);
        __m128i s = _mm_shuffle_epi8(uv, shuf);
        *out_u = _mm_cvtepu8_epi16(s);
        *out_v = _mm_cvtepu8_epi16(_mm_srli_si128(s, 8));
    } else {
        *out_u = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(u_row + cx)));
        *out_v = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(v_row + cx)));
    }
}

static SILO_ALWAYS_INLINE SILO_TARGET_AVX512 __m256i
avx512_h_upsample_8_to_16(__m128i c0, __m128i c1)
{
    __m128i mid = _mm_avg_epu16(c0, c1);
    __m128i lo  = _mm_unpacklo_epi16(c0, mid);
    __m128i hi  = _mm_unpackhi_epi16(c0, mid);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

static SILO_ALWAYS_INLINE SILO_TARGET_AVX512 __m128i
avx512_v_blend_3_1(__m128i cur, __m128i adj)
{
    __m128i sum = _mm_add_epi16(_mm_add_epi16(_mm_slli_epi16(cur, 1), cur),
                                _mm_add_epi16(adj, _mm_set1_epi16(2)));
    return _mm_srli_epi16(sum, 2);
}

static SILO_ALWAYS_INLINE SILO_TARGET_AVX512 void
process_row_pair_avx512_tmpl(const RowParams *restrict p,
                             const uint8_t *restrict src_y0, const uint8_t *restrict src_y1,
                             const uint8_t *restrict src_u_prev, const uint8_t *restrict src_u_cur, const uint8_t *restrict src_u_next,
                             const uint8_t *restrict src_v_prev, const uint8_t *restrict src_v_cur, const uint8_t *restrict src_v_next,
                             uint8_t *restrict dst_y0, uint8_t *restrict dst_y1,
                             uint8_t *restrict dst_u, uint8_t *restrict dst_v,
                             int in_kind, int is_nv12, int fast_chroma, int cosited,
                             int topleft, int dither, int idx16_mode)
{
    const int cw = p->width >> 1;
    const int cw_simd = (cw > 8) ? ((cw - 1) & ~7) : 0;
    const uint64_t *restrict lut64     = (const uint64_t *)p->lut64;
    const uint64_t *restrict lut64_all = lut64 + (size_t)(p->sy + p->scr + 1);
    const int shift_bits = (in_kind == SILO_IN_420P10 && p->in_fmt == AV_PIX_FMT_YUV420P12LE)
                         ? 4 : ((in_kind == SILO_IN_420P8 || in_kind == SILO_IN_NV12) ? 8 : 6);

    const __m512i y_k16   = _mm512_set1_epi16((short)p->map[0].k_u16);
    const __m512i y_off16 = _mm512_set1_epi16((short)p->map[0].neg_off16);
    const __m512i y_max16 = _mm512_set1_epi16((short)p->map[0].max_q9);

    const __m512i u_k16   = _mm512_set1_epi16((short)p->map[1].k_u16);
    const __m512i u_off16 = _mm512_set1_epi16((short)p->map[1].neg_off16);
    const __m512i u_max16 = _mm512_set1_epi16((short)p->map[1].max_q9);

    const __m512i v_k16   = _mm512_set1_epi16((short)p->map[2].k_u16);
    const __m512i v_off16 = _mm512_set1_epi16((short)p->map[2].neg_off16);
    const __m512i v_max16 = _mm512_set1_epi16((short)p->map[2].max_q9);

    const __m512i mask_1ff = _mm512_set1_epi16(0x01FF);

    const __m512i bc0         = _mm512_load_si512((const __m512i *)k_avx512_bcast0);
    const __m512i bc1         = _mm512_load_si512((const __m512i *)k_avx512_bcast1);
    const __m512i bc2         = _mm512_load_si512((const __m512i *)k_avx512_bcast2);
    const __m512i bc3         = _mm512_load_si512((const __m512i *)k_avx512_bcast3);
    const __m512i perm_y16    = _mm512_load_si512((const __m512i *)k_avx512_perm_y16);
    const __m512i perm_uv     = _mm512_load_si512((const __m512i *)(is_nv12 ? k_avx512_perm_uv_nv12 : k_avx512_perm_uv_planar));
    const __m512i dup_pairs16 = _mm512_load_si512((const __m512i *)k_avx512_dup_pairs16);
    const __m512i perm_even_q = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
    const __m512i perm_odd_q  = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);

    const __m512i v_sy16      = _mm512_set1_epi16((short)p->sy);
    const __m512i v_scr16     = _mm512_set1_epi16((short)p->scr);
    const __m512i v_scb16     = _mm512_set1_epi16(1);
    const __m512i v_sy_scb16  = _mm512_set1_epi16((short)(p->sy + 1));
    const __m512i v_sy_scr16  = _mm512_set1_epi16((short)(p->sy + p->scr));
    const __m512i v_scb_scr16 = _mm512_set1_epi16((short)(1 + p->scr));

    const __m512i v_sy32      = _mm512_set1_epi32(p->sy);
    const __m512i v_scr32     = _mm512_set1_epi32(p->scr);
    const __m512i v_scb32     = _mm512_set1_epi32(1);
    const __m512i v_sy_scb32  = _mm512_set1_epi32(p->sy + 1);
    const __m512i v_sy_scr32  = _mm512_set1_epi32(p->sy + p->scr);
    const __m512i v_scb_scr32 = _mm512_set1_epi32(1 + p->scr);

    __m256i dither_y0 = _mm256_set1_epi16(64);
    __m256i dither_y1 = _mm256_set1_epi16(64);
    __m256i dither_uv = _mm256_set1_epi16(64);
    if (dither) {
        const int16_t *b0 = k_bayer4x4_q7[(p->cy * 2) & 3];
        const int16_t *b1 = k_bayer4x4_q7[(p->cy * 2 + 1) & 3];
        const int16_t *bc = k_bayer4x4_q7[p->cy & 3];
        dither_y0 = _mm256_setr_epi16(
            b0[0],b0[1],b0[2],b0[3], b0[0],b0[1],b0[2],b0[3],
            b0[0],b0[1],b0[2],b0[3], b0[0],b0[1],b0[2],b0[3]);
        dither_y1 = _mm256_setr_epi16(
            b1[0],b1[1],b1[2],b1[3], b1[0],b1[1],b1[2],b1[3],
            b1[0],b1[1],b1[2],b1[3], b1[0],b1[1],b1[2],b1[3]);
        if (is_nv12) {
            dither_uv = _mm256_setr_epi16(
                bc[0],bc[0], bc[1],bc[1], bc[2],bc[2], bc[3],bc[3],
                bc[0],bc[0], bc[1],bc[1], bc[2],bc[2], bc[3],bc[3]);
        } else {
            dither_uv = _mm256_setr_epi16(
                bc[0],bc[1],bc[2],bc[3], bc[0],bc[1],bc[2],bc[3],
                bc[0],bc[1],bc[2],bc[3], bc[0],bc[1],bc[2],bc[3]);
        }
    }

    __m512i prev_odd_q = _mm512_setzero_si512();

    if (cw_simd > 0) {
        /* Double-buffered index arrays eliminate Zen 5 STLF stalls completely */
        uint16_t b0_16[2][32] __attribute__((aligned(64)));
        uint16_t b1_16[2][32] __attribute__((aligned(64)));
        uint16_t b2_16[2][32] __attribute__((aligned(64)));
        uint32_t b0_32[2][32] __attribute__((aligned(64)));
        uint32_t b1_32[2][32] __attribute__((aligned(64)));
        uint32_t b2_32[2][32] __attribute__((aligned(64)));
        __m512i f1_cur = _mm512_setzero_si512();
        __m512i f2_cur = _mm512_setzero_si512();
        __m512i f3_cur = _mm512_setzero_si512();
        int cur = 0;

        for (int cx = 0; cx <= cw_simd; cx += 8) {
            int nxt = cur ^ 1;
            __m512i f1_nxt = _mm512_setzero_si512();
            __m512i f2_nxt = _mm512_setzero_si512();
            __m512i f3_nxt = _mm512_setzero_si512();

            /* Stage 1: Prepare indices & sorted weights for strip cx into buffer [nxt] */
            if (cx < cw_simd) {
                const int x = cx * 2;
                __m256i sy0 = avx512_load_y16_k(src_y0, x, in_kind);
                __m256i sy1 = avx512_load_y16_k(src_y1, x, in_kind);
                __m512i sy32 = _mm512_inserti64x4(_mm512_castsi256_si512(sy0), sy1, 1);

                __m512i py32 = avx512_map32_q9(sy32, shift_bits, y_k16, y_off16, y_max16);
                __m512i iy32 = _mm512_srli_epi16(py32, 9);
                __m512i fy32 = _mm512_slli_epi16(_mm512_and_si512(py32, mask_1ff), 6);

                __m512i icb32, icr32, fcb32, fcr32;
                if (fast_chroma) {
                    __m128i uc8, vc8;
                    avx512_load_uv8_k(src_u_cur, src_v_cur, cx, in_kind, &uc8, &vc8);
                    __m128i pu8 = avx512_map8_q9(uc8, shift_bits,
                                                 _mm512_castsi512_si128(u_k16),
                                                 _mm512_castsi512_si128(u_off16),
                                                 _mm512_castsi512_si128(u_max16));
                    __m128i pv8 = avx512_map8_q9(vc8, shift_bits,
                                                 _mm512_castsi512_si128(v_k16),
                                                 _mm512_castsi512_si128(v_off16),
                                                 _mm512_castsi512_si128(v_max16));
                    __m512i pu32 = _mm512_permutexvar_epi16(dup_pairs16, _mm512_castsi128_si512(pu8));
                    __m512i pv32 = _mm512_permutexvar_epi16(dup_pairs16, _mm512_castsi128_si512(pv8));
                    icb32 = _mm512_srli_epi16(pu32, 9);
                    icr32 = _mm512_srli_epi16(pv32, 9);
                    fcb32 = _mm512_slli_epi16(_mm512_and_si512(pu32, mask_1ff), 6);
                    fcr32 = _mm512_slli_epi16(_mm512_and_si512(pv32, mask_1ff), 6);
                } else {
                    __m128i uc0, vc0, uc1, vc1;
                    avx512_load_uv8_k(src_u_cur, src_v_cur, cx,     in_kind, &uc0, &vc0);
                    avx512_load_uv8_k(src_u_cur, src_v_cur, cx + 1, in_kind, &uc1, &vc1);

                    __m128i ut0, vt0, ut1, vt1, ub0, vb0, ub1, vb1;
                    if (topleft) {
                        __m128i un0, vn0, un1, vn1;
                        avx512_load_uv8_k(src_u_next, src_v_next, cx,     in_kind, &un0, &vn0);
                        avx512_load_uv8_k(src_u_next, src_v_next, cx + 1, in_kind, &un1, &vn1);
                        ut0 = uc0; vt0 = vc0; ut1 = uc1; vt1 = vc1;
                        ub0 = _mm_avg_epu16(uc0, un0); vb0 = _mm_avg_epu16(vc0, vn0);
                        ub1 = _mm_avg_epu16(uc1, un1); vb1 = _mm_avg_epu16(vc1, vn1);
                    } else {
                        __m128i up0, vp0, up1, vp1, un0, vn0, un1, vn1;
                        avx512_load_uv8_k(src_u_prev, src_v_prev, cx,     in_kind, &up0, &vp0);
                        avx512_load_uv8_k(src_u_prev, src_v_prev, cx + 1, in_kind, &up1, &vp1);
                        avx512_load_uv8_k(src_u_next, src_v_next, cx,     in_kind, &un0, &vn0);
                        avx512_load_uv8_k(src_u_next, src_v_next, cx + 1, in_kind, &un1, &vn1);
                        ut0 = avx512_v_blend_3_1(uc0, up0); vt0 = avx512_v_blend_3_1(vc0, vp0);
                        ut1 = avx512_v_blend_3_1(uc1, up1); vt1 = avx512_v_blend_3_1(vc1, vp1);
                        ub0 = avx512_v_blend_3_1(uc0, un0); vb0 = avx512_v_blend_3_1(vc0, vn0);
                        ub1 = avx512_v_blend_3_1(uc1, un1); vb1 = avx512_v_blend_3_1(vc1, vn1);
                    }

                    __m512i su32 = _mm512_inserti64x4(
                        _mm512_castsi256_si512(avx512_h_upsample_8_to_16(ut0, ut1)),
                        avx512_h_upsample_8_to_16(ub0, ub1), 1);
                    __m512i sv32 = _mm512_inserti64x4(
                        _mm512_castsi256_si512(avx512_h_upsample_8_to_16(vt0, vt1)),
                        avx512_h_upsample_8_to_16(vb0, vb1), 1);

                    __m512i pu32 = avx512_map32_q9(su32, shift_bits, u_k16, u_off16, u_max16);
                    __m512i pv32 = avx512_map32_q9(sv32, shift_bits, v_k16, v_off16, v_max16);
                    icb32 = _mm512_srli_epi16(pu32, 9);
                    icr32 = _mm512_srli_epi16(pv32, 9);
                    fcb32 = _mm512_slli_epi16(_mm512_and_si512(pu32, mask_1ff), 6);
                    fcr32 = _mm512_slli_epi16(_mm512_and_si512(pv32, mask_1ff), 6);
                }

                __mmask32 k_yb   = _mm512_cmpge_epi16_mask(fy32, fcb32);
                __mmask32 k_bc   = _mm512_cmpge_epi16_mask(fcb32, fcr32);
                __mmask32 k_yc   = _mm512_cmpge_epi16_mask(fy32, fcr32);
                __mmask32 k_ymax = k_yb & k_yc;
                __mmask32 k_bmax = (~k_yb) & k_bc;
                __mmask32 k_ymin = (~k_yb) & (~k_yc);
                __mmask32 k_bmin = k_yb & (~k_bc);

                __m512i tmax = _mm512_max_epi16(fy32, fcb32);
                __m512i tmin = _mm512_min_epi16(fy32, fcb32);
                f1_nxt = _mm512_max_epi16(tmax, fcr32);
                f3_nxt = _mm512_min_epi16(tmin, fcr32);
                f2_nxt = _mm512_min_epi16(tmax, _mm512_max_epi16(tmin, fcr32));

                if (idx16_mode) {
                    __m512i base32 = _mm512_add_epi16(
                        _mm512_add_epi16(_mm512_mullo_epi16(iy32, v_sy16), _mm512_mullo_epi16(icr32, v_scr16)),
                        icb32);
                    __m512i d1_32  = _mm512_mask_blend_epi16(k_ymax, _mm512_mask_blend_epi16(k_bmax, v_scr16, v_scb16), v_sy16);
                    __m512i d12_32 = _mm512_mask_blend_epi16(k_ymin, _mm512_mask_blend_epi16(k_bmin, v_sy_scb16, v_sy_scr16), v_scb_scr16);
                    _mm512_store_si512(b0_16[nxt], base32);
                    _mm512_store_si512(b1_16[nxt], _mm512_add_epi16(base32, d1_32));
                    _mm512_store_si512(b2_16[nxt], _mm512_add_epi16(base32, d12_32));
                    __asm__ volatile("" : "+m"(b0_16[nxt]), "+m"(b1_16[nxt]), "+m"(b2_16[nxt]));
                } else {
                    __m512i base_r0 = _mm512_add_epi32(
                        _mm512_add_epi32(_mm512_mullo_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(iy32)), v_sy32),
                                         _mm512_mullo_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(icr32)), v_scr32)),
                        _mm512_cvtepu16_epi32(_mm512_castsi512_si256(icb32)));
                    __m512i base_r1 = _mm512_add_epi32(
                        _mm512_add_epi32(_mm512_mullo_epi32(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(iy32, 1)), v_sy32),
                                         _mm512_mullo_epi32(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(icr32, 1)), v_scr32)),
                        _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(icb32, 1)));

                    __mmask16 k_ymax0 = (__mmask16)k_ymax, k_ymax1 = (__mmask16)(k_ymax >> 16);
                    __mmask16 k_bmax0 = (__mmask16)k_bmax, k_bmax1 = (__mmask16)(k_bmax >> 16);
                    __mmask16 k_ymin0 = (__mmask16)k_ymin, k_ymin1 = (__mmask16)(k_ymin >> 16);
                    __mmask16 k_bmin0 = (__mmask16)k_bmin, k_bmin1 = (__mmask16)(k_bmin >> 16);

                    __m512i d1_r0  = _mm512_mask_blend_epi32(k_ymax0, _mm512_mask_blend_epi32(k_bmax0, v_scr32, v_scb32), v_sy32);
                    __m512i d12_r0 = _mm512_mask_blend_epi32(k_ymin0, _mm512_mask_blend_epi32(k_bmin0, v_sy_scb32, v_sy_scr32), v_scb_scr32);
                    __m512i d1_r1  = _mm512_mask_blend_epi32(k_ymax1, _mm512_mask_blend_epi32(k_bmax1, v_scr32, v_scb32), v_sy32);
                    __m512i d12_r1 = _mm512_mask_blend_epi32(k_ymin1, _mm512_mask_blend_epi32(k_bmin1, v_sy_scb32, v_sy_scr32), v_scb_scr32);

                    _mm512_store_si512(b0_32[nxt] +  0, base_r0);
                    _mm512_store_si512(b1_32[nxt] +  0, _mm512_add_epi32(base_r0, d1_r0));
                    _mm512_store_si512(b2_32[nxt] +  0, _mm512_add_epi32(base_r0, d12_r0));
                    _mm512_store_si512(b0_32[nxt] + 16, base_r1);
                    _mm512_store_si512(b1_32[nxt] + 16, _mm512_add_epi32(base_r1, d1_r1));
                    _mm512_store_si512(b2_32[nxt] + 16, _mm512_add_epi32(base_r1, d12_r1));
                    __asm__ volatile("" : "+m"(b0_32[nxt]), "+m"(b1_32[nxt]), "+m"(b2_32[nxt]));
                }
            }

            /* Stage 2: Lookup & interpolate strip (cx - 8) from L1-committed buffer [cur] */
            if (cx > 0) {
                const int pcx = cx - 8;
                const int px  = pcx * 2;
                __m512i r0_lo, r0_hi, r1_lo, r1_hi;

                if (idx16_mode) {
                    r0_lo = avx512_interp8_u16(lut64, lut64_all, b0_16[cur] +  0, b1_16[cur] +  0, b2_16[cur] +  0, f1_cur, f2_cur, f3_cur, bc0);
                    r0_hi = avx512_interp8_u16(lut64, lut64_all, b0_16[cur] +  8, b1_16[cur] +  8, b2_16[cur] +  8, f1_cur, f2_cur, f3_cur, bc1);
                    r1_lo = avx512_interp8_u16(lut64, lut64_all, b0_16[cur] + 16, b1_16[cur] + 16, b2_16[cur] + 16, f1_cur, f2_cur, f3_cur, bc2);
                    r1_hi = avx512_interp8_u16(lut64, lut64_all, b0_16[cur] + 24, b1_16[cur] + 24, b2_16[cur] + 24, f1_cur, f2_cur, f3_cur, bc3);
                } else {
                    r0_lo = avx512_interp8_u32(lut64, lut64_all, b0_32[cur] +  0, b1_32[cur] +  0, b2_32[cur] +  0, f1_cur, f2_cur, f3_cur, bc0);
                    r0_hi = avx512_interp8_u32(lut64, lut64_all, b0_32[cur] +  8, b1_32[cur] +  8, b2_32[cur] +  8, f1_cur, f2_cur, f3_cur, bc1);
                    r1_lo = avx512_interp8_u32(lut64, lut64_all, b0_32[cur] + 16, b1_32[cur] + 16, b2_32[cur] + 16, f1_cur, f2_cur, f3_cur, bc2);
                    r1_hi = avx512_interp8_u32(lut64, lut64_all, b0_32[cur] + 24, b1_32[cur] + 24, b2_32[cur] + 24, f1_cur, f2_cur, f3_cur, bc3);
                }

                __m256i y0_16 = _mm512_castsi512_si256(_mm512_permutex2var_epi16(r0_lo, perm_y16, r0_hi));
                __m256i y1_16 = _mm512_castsi512_si256(_mm512_permutex2var_epi16(r1_lo, perm_y16, r1_hi));
                y0_16 = _mm256_srli_epi16(_mm256_add_epi16(y0_16, dither_y0), 7);
                y1_16 = _mm256_srli_epi16(_mm256_add_epi16(y1_16, dither_y1), 7);
                _mm_storeu_si128((__m128i *)(dst_y0 + px), _mm256_cvtusepi16_epi8(y0_16));
                _mm_storeu_si128((__m128i *)(dst_y1 + px), _mm256_cvtusepi16_epi8(y1_16));

                __m512i vavg_lo = _mm512_avg_epu16(r0_lo, r1_lo);
                __m512i vavg_hi = _mm512_avg_epu16(r0_hi, r1_hi);
                __m512i even_q = _mm512_permutex2var_epi64(vavg_lo, perm_even_q, vavg_hi);
                __m512i odd_q  = _mm512_permutex2var_epi64(vavg_lo, perm_odd_q,  vavg_hi);

                __m512i c_q;
                if (cosited) {
                    __m512i odd_l = _mm512_alignr_epi64(odd_q, prev_odd_q, 7);
                    if (pcx == 0)
                        odd_l = _mm512_mask_mov_epi64(odd_l, 0x01, even_q);
                    c_q = _mm512_avg_epu16(even_q, _mm512_avg_epu16(odd_l, odd_q));
                    prev_odd_q = odd_q;
                } else {
                    c_q = _mm512_avg_epu16(even_q, odd_q);
                }

                __m256i uv16 = _mm512_castsi512_si256(_mm512_permutexvar_epi16(perm_uv, c_q));
                uv16 = _mm256_srli_epi16(_mm256_add_epi16(uv16, dither_uv), 7);
                __m128i uv8 = _mm256_cvtusepi16_epi8(uv16);
                if (is_nv12) {
                    _mm_storeu_si128((__m128i *)(dst_u + pcx * 2), uv8);
                } else {
                    _mm_storel_epi64((__m128i *)(dst_u + pcx), uv8);
                    _mm_storel_epi64((__m128i *)(dst_v + pcx), _mm_srli_si128(uv8, 8));
                }
            }

            cur = nxt;
            f1_cur = f1_nxt;
            f2_cur = f2_nxt;
            f3_cur = f3_nxt;
        }
    }

    if (cw_simd < cw) {
        int prev_u = 0, prev_v = 0;
        if (cosited && cw_simd > 0) {
            uint16_t tmp[4];
            __m128i hi128 = _mm512_extracti32x4_epi32(prev_odd_q, 3);
            uint64_t q7 = (uint64_t)_mm_extract_epi64(hi128, 1);
            memcpy(tmp, &q7, sizeof(tmp));
            prev_u = tmp[1];
            prev_v = tmp[2];
        }
        process_row_pair_scalar_tail(p, src_y0, src_y1,
                                     src_u_prev, src_u_cur, src_u_next,
                                     src_v_prev, src_v_cur, src_v_next,
                                     dst_y0, dst_y1, dst_u, dst_v,
                                     cw_simd, cw, prev_u, prev_v);
    }
}

#define DEFINE_AVX512_SPEC(name, in_kind, is_nv12, fast_c, cosited_c, idx16) \
static SILO_TARGET_AVX512 void name( \
    const RowParams *restrict p, \
    const uint8_t *restrict src_y0, const uint8_t *restrict src_y1, \
    const uint8_t *restrict src_u_prev, const uint8_t *restrict src_u_cur, const uint8_t *restrict src_u_next, \
    const uint8_t *restrict src_v_prev, const uint8_t *restrict src_v_cur, const uint8_t *restrict src_v_next, \
    uint8_t *restrict dst_y0, uint8_t *restrict dst_y1, \
    uint8_t *restrict dst_u, uint8_t *restrict dst_v) \
{ \
    process_row_pair_avx512_tmpl(p, src_y0, src_y1, \
                                 src_u_prev, src_u_cur, src_u_next, \
                                 src_v_prev, src_v_cur, src_v_next, \
                                 dst_y0, dst_y1, dst_u, dst_v, \
                                 (in_kind), (is_nv12), (fast_c), (cosited_c), 0, 0, (idx16)); \
}

DEFINE_AVX512_SPEC(avx512_420p10_420p_fast_u16, SILO_IN_420P10, 0, 1, 0, 1)
DEFINE_AVX512_SPEC(avx512_420p10_420p_fast_u32, SILO_IN_420P10, 0, 1, 0, 0)
DEFINE_AVX512_SPEC(avx512_420p10_420p_high_u16, SILO_IN_420P10, 0, 0, 1, 1)
DEFINE_AVX512_SPEC(avx512_420p10_420p_high_u32, SILO_IN_420P10, 0, 0, 1, 0)
DEFINE_AVX512_SPEC(avx512_420p10_nv12_fast_u16, SILO_IN_420P10, 1, 1, 0, 1)
DEFINE_AVX512_SPEC(avx512_420p10_nv12_high_u32, SILO_IN_420P10, 1, 0, 1, 0)
DEFINE_AVX512_SPEC(avx512_p010_nv12_fast_u16,   SILO_IN_P010,   1, 1, 0, 1)
DEFINE_AVX512_SPEC(avx512_p010_nv12_high_u32,   SILO_IN_P010,   1, 0, 1, 0)

static SILO_TARGET_AVX512 void
avx512_generic(const RowParams *restrict p,
               const uint8_t *restrict src_y0, const uint8_t *restrict src_y1,
               const uint8_t *restrict src_u_prev, const uint8_t *restrict src_u_cur, const uint8_t *restrict src_u_next,
               const uint8_t *restrict src_v_prev, const uint8_t *restrict src_v_cur, const uint8_t *restrict src_v_next,
               uint8_t *restrict dst_y0, uint8_t *restrict dst_y1,
               uint8_t *restrict dst_u, uint8_t *restrict dst_v)
{
    int in_kind = SILO_IN_420P10;
    if (p->in_fmt == AV_PIX_FMT_P010LE) in_kind = SILO_IN_P010;
    else if (p->in_fmt == AV_PIX_FMT_NV12) in_kind = SILO_IN_NV12;
    else if (p->in_fmt == AV_PIX_FMT_YUV420P) in_kind = SILO_IN_420P8;
    process_row_pair_avx512_tmpl(p, src_y0, src_y1,
                                 src_u_prev, src_u_cur, src_u_next,
                                 src_v_prev, src_v_cur, src_v_next,
                                 dst_y0, dst_y1, dst_u, dst_v,
                                 in_kind, p->out_fmt == AV_PIX_FMT_NV12,
                                 p->chroma_fast, p->cosited_chroma && !p->chroma_fast,
                                 p->topleft_chroma, p->dither, p->lut_total <= 65535);
}

static void process_row_pair_avx512(const RowParams *restrict p,
                                    const uint8_t *restrict src_y0, const uint8_t *restrict src_y1,
                                    const uint8_t *restrict src_u_prev, const uint8_t *restrict src_u_cur, const uint8_t *restrict src_u_next,
                                    const uint8_t *restrict src_v_prev, const uint8_t *restrict src_v_cur, const uint8_t *restrict src_v_next,
                                    uint8_t *restrict dst_y0, uint8_t *restrict dst_y1,
                                    uint8_t *restrict dst_u, uint8_t *restrict dst_v)
{
    const int idx16 = (p->lut_total <= 65535);
    if (!p->dither && !p->topleft_chroma) {
        if (p->in_fmt == AV_PIX_FMT_YUV420P10LE) {
            if (p->out_fmt == AV_PIX_FMT_YUV420P) {
                if (p->chroma_fast) {
                    if (idx16)
                        avx512_420p10_420p_fast_u16(p, src_y0, src_y1, src_u_prev, src_u_cur, src_u_next,
                                                    src_v_prev, src_v_cur, src_v_next, dst_y0, dst_y1, dst_u, dst_v);
                    else
                        avx512_420p10_420p_fast_u32(p, src_y0, src_y1, src_u_prev, src_u_cur, src_u_next,
                                                    src_v_prev, src_v_cur, src_v_next, dst_y0, dst_y1, dst_u, dst_v);
                    return;
                }
                if (p->cosited_chroma) {
                    if (idx16)
                        avx512_420p10_420p_high_u16(p, src_y0, src_y1, src_u_prev, src_u_cur, src_u_next,
                                                    src_v_prev, src_v_cur, src_v_next, dst_y0, dst_y1, dst_u, dst_v);
                    else
                        avx512_420p10_420p_high_u32(p, src_y0, src_y1, src_u_prev, src_u_cur, src_u_next,
                                                    src_v_prev, src_v_cur, src_v_next, dst_y0, dst_y1, dst_u, dst_v);
                    return;
                }
            } else {
                if (p->chroma_fast && idx16) {
                    avx512_420p10_nv12_fast_u16(p, src_y0, src_y1, src_u_prev, src_u_cur, src_u_next,
                                                src_v_prev, src_v_cur, src_v_next, dst_y0, dst_y1, dst_u, dst_v);
                    return;
                }
                if (!p->chroma_fast && p->cosited_chroma && !idx16) {
                    avx512_420p10_nv12_high_u32(p, src_y0, src_y1, src_u_prev, src_u_cur, src_u_next,
                                                src_v_prev, src_v_cur, src_v_next, dst_y0, dst_y1, dst_u, dst_v);
                    return;
                }
            }
        } else if (p->in_fmt == AV_PIX_FMT_P010LE && p->out_fmt == AV_PIX_FMT_NV12) {
            if (p->chroma_fast && idx16) {
                avx512_p010_nv12_fast_u16(p, src_y0, src_y1, src_u_prev, src_u_cur, src_u_next,
                                          src_v_prev, src_v_cur, src_v_next, dst_y0, dst_y1, dst_u, dst_v);
                return;
            }
            if (!p->chroma_fast && p->cosited_chroma && !idx16) {
                avx512_p010_nv12_high_u32(p, src_y0, src_y1, src_u_prev, src_u_cur, src_u_next,
                                          src_v_prev, src_v_cur, src_v_next, dst_y0, dst_y1, dst_u, dst_v);
                return;
            }
        }
    }
    avx512_generic(p, src_y0, src_y1, src_u_prev, src_u_cur, src_u_next,
                   src_v_prev, src_v_cur, src_v_next, dst_y0, dst_y1, dst_u, dst_v);
}

/* ==========================================================================
 * AVX2 2x2-Quad Tetrahedral Kernel (8 pixels / 4 quads per strip)
 * ========================================================================== */

static SILO_ALWAYS_INLINE SILO_TARGET_AVX2 void
avx2_load4_pair_u32(const uint64_t *restrict lut, const uint64_t *restrict lut_all,
                    const uint32_t *restrict idx, __m256i *out_c0, __m256i *out_c3)
{
    uint64_t q0 = *(const uint64_t *)(idx + 0);
    size_t i0 = (uint32_t)q0, i1 = (uint32_t)(q0 >> 32);
    __m128d a0 = _mm_unpacklo_pd(_mm_load_sd((const double *)(lut     + i0)), _mm_load_sd((const double *)(lut     + i1)));
    __m128d a3 = _mm_unpacklo_pd(_mm_load_sd((const double *)(lut_all + i0)), _mm_load_sd((const double *)(lut_all + i1)));
    uint64_t q1 = *(const uint64_t *)(idx + 2);
    size_t i2 = (uint32_t)q1, i3 = (uint32_t)(q1 >> 32);
    __m128d b0 = _mm_unpacklo_pd(_mm_load_sd((const double *)(lut     + i2)), _mm_load_sd((const double *)(lut     + i3)));
    __m128d b3 = _mm_unpacklo_pd(_mm_load_sd((const double *)(lut_all + i2)), _mm_load_sd((const double *)(lut_all + i3)));
    *out_c0 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_castpd_si128(a0)), _mm_castpd_si128(b0), 1);
    *out_c3 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_castpd_si128(a3)), _mm_castpd_si128(b3), 1);
}

static SILO_ALWAYS_INLINE SILO_TARGET_AVX2 __m256i
avx2_load4_one_u32(const uint64_t *restrict lut, const uint32_t *restrict idx)
{
    uint64_t q0 = *(const uint64_t *)(idx + 0);
    uint64_t q1 = *(const uint64_t *)(idx + 2);
    __m128d a = _mm_unpacklo_pd(_mm_load_sd((const double *)(lut + (uint32_t)q0)), _mm_load_sd((const double *)(lut + (uint32_t)(q0 >> 32))));
    __m128d b = _mm_unpacklo_pd(_mm_load_sd((const double *)(lut + (uint32_t)q1)), _mm_load_sd((const double *)(lut + (uint32_t)(q1 >> 32))));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_castpd_si128(a)), _mm_castpd_si128(b), 1);
}

static SILO_ALWAYS_INLINE SILO_TARGET_AVX2 __m256i
avx2_map_axis_8(__m128i samples8, __m256i v_scale, __m256i v_off, __m256i v_max)
{
    __m256i s32 = _mm256_cvtepu16_epi32(samples8);
    __m256i pos = _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(s32, v_scale), v_off),
                                    SILO_AXIS_SHIFT);
    pos = _mm256_max_epi32(pos, _mm256_setzero_si256());
    return _mm256_min_epi32(pos, v_max);
}

static SILO_ALWAYS_INLINE SILO_TARGET_AVX2 __m256i
avx2_bcast_f4(__m128i f4)
{
    __m256i dup = _mm256_broadcastq_epi64(f4);
    const __m256i shuf = _mm256_setr_epi8(
        0,1, 0,1, 0,1, 0,1,  2,3, 2,3, 2,3, 2,3,
        4,5, 4,5, 4,5, 4,5,  6,7, 6,7, 6,7, 6,7);
    return _mm256_shuffle_epi8(dup, shuf);
}

static SILO_ALWAYS_INLINE SILO_TARGET_AVX2 void
avx2_eval_row8(const uint64_t *restrict lut64, const uint64_t *restrict lut64_all,
               __m256i py8, __m256i c_base8, __m256i fcb8, __m256i fcr8,
               __m256i v_sy, __m256i v_scr, __m256i v_scb,
               __m256i v_sy_scb, __m256i v_sy_scr, __m256i v_scb_scr,
               __m256i *out_lo, __m256i *out_hi)
{
    const __m256i mask_7fff = _mm256_set1_epi32(0x7FFF);
    const __m256i ones = _mm256_set1_epi32(-1);
    __m256i iy8 = _mm256_srli_epi32(py8, 15);
    __m256i fy8 = _mm256_and_si256(py8, mask_7fff);
    __m256i base8 = _mm256_add_epi32(_mm256_mullo_epi32(iy8, v_sy), c_base8);

    __m256i m_yb = _mm256_xor_si256(_mm256_cmpgt_epi32(fcb8, fy8), ones);
    __m256i m_bc = _mm256_xor_si256(_mm256_cmpgt_epi32(fcr8, fcb8), ones);
    __m256i m_yc = _mm256_xor_si256(_mm256_cmpgt_epi32(fcr8, fy8), ones);

    __m256i m_ymax = _mm256_and_si256(m_yb, m_yc);
    __m256i m_bmax = _mm256_andnot_si256(m_yb, m_bc);
    __m256i m_ymin = _mm256_andnot_si256(_mm256_or_si256(m_yb, m_yc), ones);
    __m256i m_bmin = _mm256_andnot_si256(m_bc, m_yb);

    __m256i d1_8  = _mm256_blendv_epi8(_mm256_blendv_epi8(v_scr, v_scb, m_bmax), v_sy, m_ymax);
    __m256i d12_8 = _mm256_blendv_epi8(_mm256_blendv_epi8(v_sy_scb, v_sy_scr, m_bmin), v_scb_scr, m_ymin);

    uint32_t b0[8] __attribute__((aligned(32)));
    uint32_t b1[8] __attribute__((aligned(32)));
    uint32_t b2[8] __attribute__((aligned(32)));
    _mm256_store_si256((__m256i *)b0, base8);
    _mm256_store_si256((__m256i *)b1, _mm256_add_epi32(base8, d1_8));
    _mm256_store_si256((__m256i *)b2, _mm256_add_epi32(base8, d12_8));
    __asm__ volatile("" : "+m"(b0), "+m"(b1), "+m"(b2));

    __m256i tmax = _mm256_max_epi32(fy8, fcb8);
    __m256i tmin = _mm256_min_epi32(fy8, fcb8);
    __m256i f1_32 = _mm256_max_epi32(tmax, fcr8);
    __m256i f3_32 = _mm256_min_epi32(tmin, fcr8);
    __m256i f2_32 = _mm256_min_epi32(tmax, _mm256_max_epi32(tmin, fcr8));

    __m128i f1_lo = _mm_packs_epi32(_mm256_castsi256_si128(f1_32), _mm256_extracti128_si256(f1_32, 1));
    __m128i f2_lo = _mm_packs_epi32(_mm256_castsi256_si128(f2_32), _mm256_extracti128_si256(f2_32, 1));
    __m128i f3_lo = _mm_packs_epi32(_mm256_castsi256_si128(f3_32), _mm256_extracti128_si256(f3_32, 1));

    {
        __m256i c0, c3;
        avx2_load4_pair_u32(lut64, lut64_all, b0, &c0, &c3);
        __m256i c1 = avx2_load4_one_u32(lut64, b1);
        __m256i c2 = avx2_load4_one_u32(lut64, b2);
        __m256i res = _mm256_add_epi16(c0,  _mm256_mulhrs_epi16(_mm256_sub_epi16(c1, c0), avx2_bcast_f4(f1_lo)));
        res         = _mm256_add_epi16(res, _mm256_mulhrs_epi16(_mm256_sub_epi16(c2, c1), avx2_bcast_f4(f2_lo)));
        res         = _mm256_add_epi16(res, _mm256_mulhrs_epi16(_mm256_sub_epi16(c3, c2), avx2_bcast_f4(f3_lo)));
        *out_lo = res;
    }
    {
        __m256i c0, c3;
        avx2_load4_pair_u32(lut64, lut64_all, b0 + 4, &c0, &c3);
        __m256i c1 = avx2_load4_one_u32(lut64, b1 + 4);
        __m256i c2 = avx2_load4_one_u32(lut64, b2 + 4);
        __m256i res = _mm256_add_epi16(c0,  _mm256_mulhrs_epi16(_mm256_sub_epi16(c1, c0), avx2_bcast_f4(_mm_srli_si128(f1_lo, 8))));
        res         = _mm256_add_epi16(res, _mm256_mulhrs_epi16(_mm256_sub_epi16(c2, c1), avx2_bcast_f4(_mm_srli_si128(f2_lo, 8))));
        res         = _mm256_add_epi16(res, _mm256_mulhrs_epi16(_mm256_sub_epi16(c3, c2), avx2_bcast_f4(_mm_srli_si128(f3_lo, 8))));
        *out_hi = res;
    }
}

static SILO_ALWAYS_INLINE SILO_TARGET_AVX2 __m128i
avx2_load_y8(const uint8_t *restrict row, int x, enum AVPixelFormat fmt)
{
    if (fmt == AV_PIX_FMT_YUV420P10LE || fmt == AV_PIX_FMT_YUV420P12LE)
        return _mm_loadu_si128((const __m128i *)((const uint16_t *)row + x));
    if (fmt == AV_PIX_FMT_P010LE)
        return _mm_srli_epi16(_mm_loadu_si128((const __m128i *)((const uint16_t *)row + x)), 6);
    return _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(row + x)));
}

static SILO_ALWAYS_INLINE SILO_TARGET_AVX2 void
avx2_load_uv4(const uint8_t *restrict u_row, const uint8_t *restrict v_row, int cx,
              enum AVPixelFormat fmt, __m128i *out_u, __m128i *out_v)
{
    if (fmt == AV_PIX_FMT_YUV420P10LE || fmt == AV_PIX_FMT_YUV420P12LE) {
        *out_u = _mm_loadl_epi64((const __m128i *)((const uint16_t *)u_row + cx));
        *out_v = _mm_loadl_epi64((const __m128i *)((const uint16_t *)v_row + cx));
    } else if (fmt == AV_PIX_FMT_P010LE) {
        __m128i uv = _mm_srli_epi16(_mm_loadu_si128((const __m128i *)((const uint16_t *)u_row + cx * 2)), 6);
        const __m128i deint = _mm_setr_epi8(0,1, 4,5, 8,9, 12,13, 2,3, 6,7, 10,11, 14,15);
        __m128i s = _mm_shuffle_epi8(uv, deint);
        *out_u = s;
        *out_v = _mm_srli_si128(s, 8);
    } else if (fmt == AV_PIX_FMT_NV12) {
        __m128i uv = _mm_loadl_epi64((const __m128i *)(u_row + cx * 2));
        const __m128i shuf = _mm_setr_epi8(0,2,4,6, 1,3,5,7, -1,-1,-1,-1,-1,-1,-1,-1);
        __m128i s = _mm_shuffle_epi8(uv, shuf);
        __m128i w = _mm_cvtepu8_epi16(s);
        *out_u = w;
        *out_v = _mm_srli_si128(w, 8);
    } else {
        uint32_t u4, v4;
        memcpy(&u4, u_row + cx, 4);
        memcpy(&v4, v_row + cx, 4);
        *out_u = _mm_cvtepu8_epi16(_mm_cvtsi32_si128((int)u4));
        *out_v = _mm_cvtepu8_epi16(_mm_cvtsi32_si128((int)v4));
    }
}

static SILO_ALWAYS_INLINE SILO_TARGET_AVX2 __m128i
avx2_extract_y8(__m256i lo, __m256i hi, __m128i dither_y)
{
    const __m256i shuf_y = _mm256_setr_epi8(
        0,1, 8,9, -1,-1,-1,-1, -1,-1,-1,-1, -1,-1,-1,-1,
        0,1, 8,9, -1,-1,-1,-1, -1,-1,-1,-1, -1,-1,-1,-1);
    __m256i a = _mm256_shuffle_epi8(lo, shuf_y);
    __m256i b = _mm256_shuffle_epi8(hi, shuf_y);
    __m128i ylo = _mm_unpacklo_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
    __m128i yhi = _mm_unpacklo_epi32(_mm256_castsi256_si128(b), _mm256_extracti128_si256(b, 1));
    __m128i y8  = _mm_unpacklo_epi64(ylo, yhi);
    y8 = _mm_srli_epi16(_mm_add_epi16(y8, dither_y), 7);
    return _mm_packus_epi16(y8, y8);
}

static SILO_TARGET_AVX2 void
process_row_pair_avx2(const RowParams *restrict p,
                      const uint8_t *restrict src_y0, const uint8_t *restrict src_y1,
                      const uint8_t *restrict src_u_prev, const uint8_t *restrict src_u_cur, const uint8_t *restrict src_u_next,
                      const uint8_t *restrict src_v_prev, const uint8_t *restrict src_v_cur, const uint8_t *restrict src_v_next,
                      uint8_t *restrict dst_y0, uint8_t *restrict dst_y1,
                      uint8_t *restrict dst_u, uint8_t *restrict dst_v)
{
    const int cw = p->width >> 1;
    const int cw_simd = (cw > 4) ? ((cw - 1) & ~3) : 0;
    const uint64_t *restrict lut64     = (const uint64_t *)p->lut64;
    const uint64_t *restrict lut64_all = lut64 + (size_t)(p->sy + p->scr + 1);
    const enum AVPixelFormat ifmt = p->in_fmt;

    const __m256i v_sy      = _mm256_set1_epi32(p->sy);
    const __m256i v_scr     = _mm256_set1_epi32(p->scr);
    const __m256i v_scb     = _mm256_set1_epi32(1);
    const __m256i v_sy_scb  = _mm256_set1_epi32(p->sy + 1);
    const __m256i v_sy_scr  = _mm256_set1_epi32(p->sy + p->scr);
    const __m256i v_scb_scr = _mm256_set1_epi32(1 + p->scr);
    const __m256i mask_7fff = _mm256_set1_epi32(0x7FFF);

    const __m256i y_sc = _mm256_set1_epi32(p->map[0].scale_fx);
    const __m256i y_of = _mm256_set1_epi32(p->map[0].offset_fx);
    const __m256i y_mx = _mm256_set1_epi32(p->map[0].max_fx);

    const __m256i u_sc = _mm256_set1_epi32(p->map[1].scale_fx);
    const __m256i u_of = _mm256_set1_epi32(p->map[1].offset_fx);
    const __m256i u_mx = _mm256_set1_epi32(p->map[1].max_fx);

    const __m256i v_sc = _mm256_set1_epi32(p->map[2].scale_fx);
    const __m256i v_of = _mm256_set1_epi32(p->map[2].offset_fx);
    const __m256i v_mx = _mm256_set1_epi32(p->map[2].max_fx);

    __m128i dither_y0 = _mm_set1_epi16(64);
    __m128i dither_y1 = _mm_set1_epi16(64);
    __m128i dither_uv = _mm_set1_epi16(64);
    if (p->dither) {
        const int16_t *b0 = k_bayer4x4_q7[(p->cy * 2) & 3];
        const int16_t *b1 = k_bayer4x4_q7[(p->cy * 2 + 1) & 3];
        const int16_t *bc = k_bayer4x4_q7[p->cy & 3];
        dither_y0 = _mm_setr_epi16(b0[0],b0[1],b0[2],b0[3], b0[0],b0[1],b0[2],b0[3]);
        dither_y1 = _mm_setr_epi16(b1[0],b1[1],b1[2],b1[3], b1[0],b1[1],b1[2],b1[3]);
        if (p->out_fmt == AV_PIX_FMT_NV12)
            dither_uv = _mm_setr_epi16(bc[0],bc[0], bc[1],bc[1], bc[2],bc[2], bc[3],bc[3]);
        else
            dither_uv = _mm_setr_epi16(bc[0],bc[1],bc[2],bc[3], bc[0],bc[1],bc[2],bc[3]);
    }

    const int fast_chroma = p->chroma_fast;
    const int cosited = p->cosited_chroma && !fast_chroma;
    const int is_nv12 = (p->out_fmt == AV_PIX_FMT_NV12);
    const int topleft = p->topleft_chroma;
    uint64_t prev_odd_val = 0;

    for (int cx = 0; cx < cw_simd; cx += 4) {
        const int x = cx * 2;
        __m128i sy0 = avx2_load_y8(src_y0, x, ifmt);
        __m128i sy1 = avx2_load_y8(src_y1, x, ifmt);
        __m256i py0 = avx2_map_axis_8(sy0, y_sc, y_of, y_mx);
        __m256i py1 = avx2_map_axis_8(sy1, y_sc, y_of, y_mx);

        __m256i r0_lo, r0_hi, r1_lo, r1_hi;

        if (fast_chroma) {
            __m128i uc4, vc4;
            avx2_load_uv4(src_u_cur, src_v_cur, cx, ifmt, &uc4, &vc4);
            __m128i uc8 = _mm_unpacklo_epi16(uc4, uc4);
            __m128i vc8 = _mm_unpacklo_epi16(vc4, vc4);
            __m256i pu8 = avx2_map_axis_8(uc8, u_sc, u_of, u_mx);
            __m256i pv8 = avx2_map_axis_8(vc8, v_sc, v_of, v_mx);
            __m256i cbas = _mm256_add_epi32(_mm256_mullo_epi32(_mm256_srli_epi32(pv8, 15), v_scr),
                                            _mm256_srli_epi32(pu8, 15));
            __m256i fcb8 = _mm256_and_si256(pu8, mask_7fff);
            __m256i fcr8 = _mm256_and_si256(pv8, mask_7fff);

            avx2_eval_row8(lut64, lut64_all, py0, cbas, fcb8, fcr8,
                           v_sy, v_scr, v_scb, v_sy_scb, v_sy_scr, v_scb_scr,
                           &r0_lo, &r0_hi);
            avx2_eval_row8(lut64, lut64_all, py1, cbas, fcb8, fcr8,
                           v_sy, v_scr, v_scb, v_sy_scb, v_sy_scr, v_scb_scr,
                           &r1_lo, &r1_hi);
        } else {
            __m128i uc0, vc0, uc1, vc1;
            avx2_load_uv4(src_u_cur, src_v_cur, cx,     ifmt, &uc0, &vc0);
            avx2_load_uv4(src_u_cur, src_v_cur, cx + 1, ifmt, &uc1, &vc1);

            __m128i ut0, vt0, ut1, vt1, ub0, vb0, ub1, vb1;
            if (topleft) {
                __m128i un0, vn0, un1, vn1;
                avx2_load_uv4(src_u_next, src_v_next, cx,     ifmt, &un0, &vn0);
                avx2_load_uv4(src_u_next, src_v_next, cx + 1, ifmt, &un1, &vn1);
                ut0 = uc0; vt0 = vc0; ut1 = uc1; vt1 = vc1;
                ub0 = _mm_avg_epu16(uc0, un0); vb0 = _mm_avg_epu16(vc0, vn0);
                ub1 = _mm_avg_epu16(uc1, un1); vb1 = _mm_avg_epu16(vc1, vn1);
            } else {
                __m128i up0, vp0, up1, vp1, un0, vn0, un1, vn1;
                avx2_load_uv4(src_u_prev, src_v_prev, cx,     ifmt, &up0, &vp0);
                avx2_load_uv4(src_u_prev, src_v_prev, cx + 1, ifmt, &up1, &vp1);
                avx2_load_uv4(src_u_next, src_v_next, cx,     ifmt, &un0, &vn0);
                avx2_load_uv4(src_u_next, src_v_next, cx + 1, ifmt, &un1, &vn1);
                const __m128i two = _mm_set1_epi16(2);
                ut0 = _mm_srli_epi16(_mm_add_epi16(_mm_add_epi16(_mm_slli_epi16(uc0, 1), uc0), _mm_add_epi16(up0, two)), 2);
                vt0 = _mm_srli_epi16(_mm_add_epi16(_mm_add_epi16(_mm_slli_epi16(vc0, 1), vc0), _mm_add_epi16(vp0, two)), 2);
                ut1 = _mm_srli_epi16(_mm_add_epi16(_mm_add_epi16(_mm_slli_epi16(uc1, 1), uc1), _mm_add_epi16(up1, two)), 2);
                vt1 = _mm_srli_epi16(_mm_add_epi16(_mm_add_epi16(_mm_slli_epi16(vc1, 1), vc1), _mm_add_epi16(vp1, two)), 2);
                ub0 = _mm_srli_epi16(_mm_add_epi16(_mm_add_epi16(_mm_slli_epi16(uc0, 1), uc0), _mm_add_epi16(un0, two)), 2);
                vb0 = _mm_srli_epi16(_mm_add_epi16(_mm_add_epi16(_mm_slli_epi16(vc0, 1), vc0), _mm_add_epi16(vn0, two)), 2);
                ub1 = _mm_srli_epi16(_mm_add_epi16(_mm_add_epi16(_mm_slli_epi16(uc1, 1), uc1), _mm_add_epi16(un1, two)), 2);
                vb1 = _mm_srli_epi16(_mm_add_epi16(_mm_add_epi16(_mm_slli_epi16(vc1, 1), vc1), _mm_add_epi16(vn1, two)), 2);
            }

            __m128i su_t = _mm_unpacklo_epi16(ut0, _mm_avg_epu16(ut0, ut1));
            __m128i sv_t = _mm_unpacklo_epi16(vt0, _mm_avg_epu16(vt0, vt1));
            __m128i su_b = _mm_unpacklo_epi16(ub0, _mm_avg_epu16(ub0, ub1));
            __m128i sv_b = _mm_unpacklo_epi16(vb0, _mm_avg_epu16(vb0, vb1));

            __m256i pu_t = avx2_map_axis_8(su_t, u_sc, u_of, u_mx);
            __m256i pv_t = avx2_map_axis_8(sv_t, v_sc, v_of, v_mx);
            __m256i cb_t = _mm256_add_epi32(_mm256_mullo_epi32(_mm256_srli_epi32(pv_t, 15), v_scr),
                                            _mm256_srli_epi32(pu_t, 15));
            avx2_eval_row8(lut64, lut64_all, py0, cb_t,
                           _mm256_and_si256(pu_t, mask_7fff), _mm256_and_si256(pv_t, mask_7fff),
                           v_sy, v_scr, v_scb, v_sy_scb, v_sy_scr, v_scb_scr,
                           &r0_lo, &r0_hi);

            __m256i pu_b = avx2_map_axis_8(su_b, u_sc, u_of, u_mx);
            __m256i pv_b = avx2_map_axis_8(sv_b, v_sc, v_of, v_mx);
            __m256i cb_b = _mm256_add_epi32(_mm256_mullo_epi32(_mm256_srli_epi32(pv_b, 15), v_scr),
                                            _mm256_srli_epi32(pu_b, 15));
            avx2_eval_row8(lut64, lut64_all, py1, cb_b,
                           _mm256_and_si256(pu_b, mask_7fff), _mm256_and_si256(pv_b, mask_7fff),
                           v_sy, v_scr, v_scb, v_sy_scb, v_sy_scr, v_scb_scr,
                           &r1_lo, &r1_hi);
        }

        _mm_storel_epi64((__m128i *)(dst_y0 + x), avx2_extract_y8(r0_lo, r0_hi, dither_y0));
        _mm_storel_epi64((__m128i *)(dst_y1 + x), avx2_extract_y8(r1_lo, r1_hi, dither_y1));

        __m256i va_lo = _mm256_avg_epu16(r0_lo, r1_lo);
        __m256i va_hi = _mm256_avg_epu16(r0_hi, r1_hi);

        __m256i lo_eo = _mm256_permute4x64_epi64(va_lo, _MM_SHUFFLE(3, 1, 2, 0));
        __m256i hi_eo = _mm256_permute4x64_epi64(va_hi, _MM_SHUFFLE(3, 1, 2, 0));
        __m256i even_q = _mm256_permute2x128_si256(lo_eo, hi_eo, 0x20);
        __m256i odd_q  = _mm256_permute2x128_si256(lo_eo, hi_eo, 0x31);

        __m256i c_q;
        if (cosited) {
            uint64_t oq[4];
            _mm256_storeu_si256((__m256i *)oq, odd_q);
            uint64_t ol0 = (cx == 0) ? (uint64_t)_mm_cvtsi128_si64(_mm256_castsi256_si128(even_q)) : prev_odd_val;
            __m256i odd_l = _mm256_setr_epi64x((long long)ol0, (long long)oq[0], (long long)oq[1], (long long)oq[2]);
            prev_odd_val = oq[3];
            c_q = _mm256_avg_epu16(even_q, _mm256_avg_epu16(odd_l, odd_q));
        } else {
            c_q = _mm256_avg_epu16(even_q, odd_q);
        }

        const __m256i shuf_uv = _mm256_setr_epi8(
            2,3, 4,5, 10,11, 12,13, -1,-1,-1,-1,-1,-1,-1,-1,
            2,3, 4,5, 10,11, 12,13, -1,-1,-1,-1,-1,-1,-1,-1);
        __m256i uvp = _mm256_shuffle_epi8(c_q, shuf_uv);
        __m128i uv16 = _mm_unpacklo_epi64(_mm256_castsi256_si128(uvp), _mm256_extracti128_si256(uvp, 1));
        if (is_nv12) {
            uv16 = _mm_srli_epi16(_mm_add_epi16(uv16, dither_uv), 7);
            _mm_storel_epi64((__m128i *)(dst_u + cx * 2), _mm_packus_epi16(uv16, uv16));
        } else {
            const __m128i deint = _mm_setr_epi8(0,1, 4,5, 8,9, 12,13, 2,3, 6,7, 10,11, 14,15);
            uv16 = _mm_shuffle_epi8(uv16, deint);
            uv16 = _mm_srli_epi16(_mm_add_epi16(uv16, dither_uv), 7);
            __m128i uv8 = _mm_packus_epi16(uv16, uv16);
            uint32_t u4 = (uint32_t)_mm_cvtsi128_si32(uv8);
            uint32_t v4 = (uint32_t)_mm_extract_epi32(uv8, 1);
            memcpy(dst_u + cx, &u4, 4);
            memcpy(dst_v + cx, &v4, 4);
        }
    }

    if (cw_simd < cw) {
        int prev_u = 0, prev_v = 0;
        if (cosited && cw_simd > 0) {
            uint16_t tmp[4];
            memcpy(tmp, &prev_odd_val, sizeof(tmp));
            prev_u = tmp[1];
            prev_v = tmp[2];
        }
        process_row_pair_scalar_tail(p, src_y0, src_y1,
                                     src_u_prev, src_u_cur, src_u_next,
                                     src_v_prev, src_v_cur, src_v_next,
                                     dst_y0, dst_y1, dst_u, dst_v,
                                     cw_simd, cw, prev_u, prev_v);
    }
}
#endif /* SILO_HAVE_X86_SIMD */

/* ==========================================================================
 * ARM64 NEON 2x2-Quad Tetrahedral Kernel (Apple M4 Max / ARM64)
 * ========================================================================== */
#if defined(SILO_HAVE_NEON_SIMD)

static inline int32x4_t neon_map_axis_4(uint16x4_t s4, int32x4_t sc, int32x4_t of, int32x4_t mx)
{
    int32x4_t s32 = vreinterpretq_s32_u32(vmovl_u16(s4));
    int32x4_t pos = vshrq_n_s32(vmlaq_s32(of, s32, sc), SILO_AXIS_SHIFT);
    pos = vmaxq_s32(pos, vdupq_n_s32(0));
    return vminq_s32(pos, mx);
}

static inline void neon_eval_4(const uint16_t *restrict lut64,
                               int32x4_t py, int32x4_t cbas, int32x4_t fcb, int32x4_t fcr,
                               int sy, int scr,
                               int16x8_t *out01, int16x8_t *out23)
{
    const int32x4_t mask = vdupq_n_s32(0x7FFF);
    const int32x4_t v_sy = vdupq_n_s32(sy);
    const int32x4_t v_scr = vdupq_n_s32(scr);
    const int32x4_t v_scb = vdupq_n_s32(1);

    int32x4_t iy = vshrq_n_s32(py, 15);
    int32x4_t fy = vandq_s32(py, mask);
    int32x4_t base = vmlaq_s32(cbas, iy, v_sy);

    uint32x4_t k_yb = vcgeq_s32(fy, fcb);
    uint32x4_t k_bc = vcgeq_s32(fcb, fcr);
    uint32x4_t k_yc = vcgeq_s32(fy, fcr);

    uint32x4_t k_ymax = vandq_u32(k_yb, k_yc);
    uint32x4_t k_bmax = vbicq_u32(k_bc, k_yb);
    uint32x4_t k_ymin = vmvnq_u32(vorrq_u32(k_yb, k_yc));
    uint32x4_t k_bmin = vbicq_u32(k_yb, k_bc);

    int32x4_t d1  = vbslq_s32(k_ymax, v_sy, vbslq_s32(k_bmax, v_scb, v_scr));
    int32x4_t d12 = vbslq_s32(k_ymin, vdupq_n_s32(1 + scr),
                              vbslq_s32(k_bmin, vdupq_n_s32(sy + scr), vdupq_n_s32(sy + 1)));

    int32x4_t tmax = vmaxq_s32(fy, fcb);
    int32x4_t tmin = vminq_s32(fy, fcb);
    int16x4_t f1 = vmovn_s32(vmaxq_s32(tmax, fcr));
    int16x4_t f3 = vmovn_s32(vminq_s32(tmin, fcr));
    int16x4_t f2 = vmovn_s32(vminq_s32(tmax, vmaxq_s32(tmin, fcr)));

    uint32_t b[4], o1[4], o2[4];
    vst1q_u32(b, vreinterpretq_u32_s32(base));
    vst1q_u32(o1, vreinterpretq_u32_s32(vaddq_s32(base, d1)));
    vst1q_u32(o2, vreinterpretq_u32_s32(vaddq_s32(base, d12)));
    const uint16_t *restrict lut_all = lut64 + (size_t)(sy + scr + 1) * 4;

    int16x8_t c0_01 = vreinterpretq_s16_u16(vcombine_u16(vld1_u16(lut64 + (size_t)b[0] * 4),
                                                         vld1_u16(lut64 + (size_t)b[1] * 4)));
    int16x8_t c1_01 = vreinterpretq_s16_u16(vcombine_u16(vld1_u16(lut64 + (size_t)o1[0] * 4),
                                                         vld1_u16(lut64 + (size_t)o1[1] * 4)));
    int16x8_t c2_01 = vreinterpretq_s16_u16(vcombine_u16(vld1_u16(lut64 + (size_t)o2[0] * 4),
                                                         vld1_u16(lut64 + (size_t)o2[1] * 4)));
    int16x8_t c3_01 = vreinterpretq_s16_u16(vcombine_u16(vld1_u16(lut_all + (size_t)b[0] * 4),
                                                         vld1_u16(lut_all + (size_t)b[1] * 4)));
    int16x8_t vf1_01 = vcombine_s16(vdup_lane_s16(f1, 0), vdup_lane_s16(f1, 1));
    int16x8_t vf2_01 = vcombine_s16(vdup_lane_s16(f2, 0), vdup_lane_s16(f2, 1));
    int16x8_t vf3_01 = vcombine_s16(vdup_lane_s16(f3, 0), vdup_lane_s16(f3, 1));

    int16x8_t r01 = vaddq_s16(c0_01, vqrdmulhq_s16(vsubq_s16(c1_01, c0_01), vf1_01));
    r01           = vaddq_s16(r01,   vqrdmulhq_s16(vsubq_s16(c2_01, c1_01), vf2_01));
    r01           = vaddq_s16(r01,   vqrdmulhq_s16(vsubq_s16(c3_01, c2_01), vf3_01));
    *out01 = r01;

    int16x8_t c0_23 = vreinterpretq_s16_u16(vcombine_u16(vld1_u16(lut64 + (size_t)b[2] * 4),
                                                         vld1_u16(lut64 + (size_t)b[3] * 4)));
    int16x8_t c1_23 = vreinterpretq_s16_u16(vcombine_u16(vld1_u16(lut64 + (size_t)o1[2] * 4),
                                                         vld1_u16(lut64 + (size_t)o1[3] * 4)));
    int16x8_t c2_23 = vreinterpretq_s16_u16(vcombine_u16(vld1_u16(lut64 + (size_t)o2[2] * 4),
                                                         vld1_u16(lut64 + (size_t)o2[3] * 4)));
    int16x8_t c3_23 = vreinterpretq_s16_u16(vcombine_u16(vld1_u16(lut_all + (size_t)b[2] * 4),
                                                         vld1_u16(lut_all + (size_t)b[3] * 4)));
    int16x8_t vf1_23 = vcombine_s16(vdup_lane_s16(f1, 2), vdup_lane_s16(f1, 3));
    int16x8_t vf2_23 = vcombine_s16(vdup_lane_s16(f2, 2), vdup_lane_s16(f2, 3));
    int16x8_t vf3_23 = vcombine_s16(vdup_lane_s16(f3, 2), vdup_lane_s16(f3, 3));

    int16x8_t r23 = vaddq_s16(c0_23, vqrdmulhq_s16(vsubq_s16(c1_23, c0_23), vf1_23));
    r23           = vaddq_s16(r23,   vqrdmulhq_s16(vsubq_s16(c2_23, c1_23), vf2_23));
    r23           = vaddq_s16(r23,   vqrdmulhq_s16(vsubq_s16(c3_23, c2_23), vf3_23));
    *out23 = r23;
}

static inline uint16x8_t neon_load_y8(const uint8_t *restrict row, int x, enum AVPixelFormat fmt)
{
    if (fmt == AV_PIX_FMT_YUV420P10LE || fmt == AV_PIX_FMT_YUV420P12LE)
        return vld1q_u16((const uint16_t *)row + x);
    if (fmt == AV_PIX_FMT_P010LE)
        return vshrq_n_u16(vld1q_u16((const uint16_t *)row + x), 6);
    return vmovl_u8(vld1_u8(row + x));
}

static inline void neon_load_uv4(const uint8_t *restrict u_row, const uint8_t *restrict v_row, int cx,
                                 enum AVPixelFormat fmt, uint16x4_t *u, uint16x4_t *v)
{
    if (fmt == AV_PIX_FMT_YUV420P10LE || fmt == AV_PIX_FMT_YUV420P12LE) {
        *u = vld1_u16((const uint16_t *)u_row + cx);
        *v = vld1_u16((const uint16_t *)v_row + cx);
    } else if (fmt == AV_PIX_FMT_P010LE) {
        uint16x4x2_t uv = vld2_u16((const uint16_t *)u_row + cx * 2);
        *u = vshr_n_u16(uv.val[0], 6);
        *v = vshr_n_u16(uv.val[1], 6);
    } else if (fmt == AV_PIX_FMT_NV12) {
        uint8x8_t raw = vld1_u8(u_row + cx * 2);
        uint8x8x2_t uv = vuzp_u8(raw, raw);
        *u = vget_low_u16(vmovl_u8(uv.val[0]));
        *v = vget_low_u16(vmovl_u8(uv.val[1]));
    } else {
        uint32_t u4, v4;
        memcpy(&u4, u_row + cx, 4);
        memcpy(&v4, v_row + cx, 4);
        *u = vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(u4))));
        *v = vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(v4))));
    }
}

static void process_row_pair_neon(const RowParams *restrict p,
                                  const uint8_t *restrict src_y0, const uint8_t *restrict src_y1,
                                  const uint8_t *restrict src_u_prev, const uint8_t *restrict src_u_cur, const uint8_t *restrict src_u_next,
                                  const uint8_t *restrict src_v_prev, const uint8_t *restrict src_v_cur, const uint8_t *restrict src_v_next,
                                  uint8_t *restrict dst_y0, uint8_t *restrict dst_y1,
                                  uint8_t *restrict dst_u, uint8_t *restrict dst_v)
{
    const int cw = p->width >> 1;
    const int cw_simd = (cw > 4) ? ((cw - 1) & ~3) : 0;
    const enum AVPixelFormat ifmt = p->in_fmt;

    const int32x4_t y_sc = vdupq_n_s32(p->map[0].scale_fx);
    const int32x4_t y_of = vdupq_n_s32(p->map[0].offset_fx);
    const int32x4_t y_mx = vdupq_n_s32(p->map[0].max_fx);
    const int32x4_t u_sc = vdupq_n_s32(p->map[1].scale_fx);
    const int32x4_t u_of = vdupq_n_s32(p->map[1].offset_fx);
    const int32x4_t u_mx = vdupq_n_s32(p->map[1].max_fx);
    const int32x4_t v_sc = vdupq_n_s32(p->map[2].scale_fx);
    const int32x4_t v_of = vdupq_n_s32(p->map[2].offset_fx);
    const int32x4_t v_mx = vdupq_n_s32(p->map[2].max_fx);
    const int32x4_t v_scr = vdupq_n_s32(p->scr);
    const int32x4_t mask = vdupq_n_s32(0x7FFF);

    const int fast_chroma = p->chroma_fast;
    const int cosited = p->cosited_chroma && !fast_chroma;
    const int topleft = p->topleft_chroma;
    const int y0_idx = (p->cy * 2) & 3;
    const int y1_idx = (p->cy * 2 + 1) & 3;
    const int u_idx  = p->cy & 3;
    int16x4_t prev_odd = vdup_n_s16(0);

    for (int cx = 0; cx < cw_simd; cx += 4) {
        const int x = cx * 2;
        uint16x8_t sy0 = neon_load_y8(src_y0, x, ifmt);
        uint16x8_t sy1 = neon_load_y8(src_y1, x, ifmt);
        int32x4_t py0_lo = neon_map_axis_4(vget_low_u16(sy0), y_sc, y_of, y_mx);
        int32x4_t py0_hi = neon_map_axis_4(vget_high_u16(sy0), y_sc, y_of, y_mx);
        int32x4_t py1_lo = neon_map_axis_4(vget_low_u16(sy1), y_sc, y_of, y_mx);
        int32x4_t py1_hi = neon_map_axis_4(vget_high_u16(sy1), y_sc, y_of, y_mx);

        uint16x8_t su_t, sv_t, su_b, sv_b;
        if (fast_chroma) {
            uint16x4_t uc, vc;
            neon_load_uv4(src_u_cur, src_v_cur, cx, ifmt, &uc, &vc);
            uint16x4x2_t uz = vzip_u16(uc, uc);
            uint16x4x2_t vz = vzip_u16(vc, vc);
            su_t = su_b = vcombine_u16(uz.val[0], uz.val[1]);
            sv_t = sv_b = vcombine_u16(vz.val[0], vz.val[1]);
        } else {
            uint16x4_t uc0, vc0, uc1, vc1, ut0, vt0, ut1, vt1, ub0, vb0, ub1, vb1;
            neon_load_uv4(src_u_cur, src_v_cur, cx,     ifmt, &uc0, &vc0);
            neon_load_uv4(src_u_cur, src_v_cur, cx + 1, ifmt, &uc1, &vc1);
            if (topleft) {
                uint16x4_t un0, vn0, un1, vn1;
                neon_load_uv4(src_u_next, src_v_next, cx,     ifmt, &un0, &vn0);
                neon_load_uv4(src_u_next, src_v_next, cx + 1, ifmt, &un1, &vn1);
                ut0 = uc0; vt0 = vc0; ut1 = uc1; vt1 = vc1;
                ub0 = vrhadd_u16(uc0, un0); vb0 = vrhadd_u16(vc0, vn0);
                ub1 = vrhadd_u16(uc1, un1); vb1 = vrhadd_u16(vc1, vn1);
            } else {
                uint16x4_t up0, vp0, up1, vp1, un0, vn0, un1, vn1;
                neon_load_uv4(src_u_prev, src_v_prev, cx,     ifmt, &up0, &vp0);
                neon_load_uv4(src_u_prev, src_v_prev, cx + 1, ifmt, &up1, &vp1);
                neon_load_uv4(src_u_next, src_v_next, cx,     ifmt, &un0, &vn0);
                neon_load_uv4(src_u_next, src_v_next, cx + 1, ifmt, &un1, &vn1);
                uint16x4_t two = vdup_n_u16(2);
                ut0 = vshr_n_u16(vadd_u16(vadd_u16(vshl_n_u16(uc0, 1), uc0), vadd_u16(up0, two)), 2);
                vt0 = vshr_n_u16(vadd_u16(vadd_u16(vshl_n_u16(vc0, 1), vc0), vadd_u16(vp0, two)), 2);
                ut1 = vshr_n_u16(vadd_u16(vadd_u16(vshl_n_u16(uc1, 1), uc1), vadd_u16(up1, two)), 2);
                vt1 = vshr_n_u16(vadd_u16(vadd_u16(vshl_n_u16(vc1, 1), vc1), vadd_u16(vp1, two)), 2);
                ub0 = vshr_n_u16(vadd_u16(vadd_u16(vshl_n_u16(uc0, 1), uc0), vadd_u16(un0, two)), 2);
                vb0 = vshr_n_u16(vadd_u16(vadd_u16(vshl_n_u16(vc0, 1), vc0), vadd_u16(vn0, two)), 2);
                ub1 = vshr_n_u16(vadd_u16(vadd_u16(vshl_n_u16(uc1, 1), uc1), vadd_u16(un1, two)), 2);
                vb1 = vshr_n_u16(vadd_u16(vadd_u16(vshl_n_u16(vc1, 1), vc1), vadd_u16(vn1, two)), 2);
            }
            uint16x4x2_t z;
            z = vzip_u16(ut0, vrhadd_u16(ut0, ut1)); su_t = vcombine_u16(z.val[0], z.val[1]);
            z = vzip_u16(vt0, vrhadd_u16(vt0, vt1)); sv_t = vcombine_u16(z.val[0], z.val[1]);
            z = vzip_u16(ub0, vrhadd_u16(ub0, ub1)); su_b = vcombine_u16(z.val[0], z.val[1]);
            z = vzip_u16(vb0, vrhadd_u16(vb0, vb1)); sv_b = vcombine_u16(z.val[0], z.val[1]);
        }

        int16x8_t r0[4], r1[4];
        int32x4_t pu, pv, cb;
        pu = neon_map_axis_4(vget_low_u16(su_t), u_sc, u_of, u_mx);
        pv = neon_map_axis_4(vget_low_u16(sv_t), v_sc, v_of, v_mx);
        cb = vmlaq_s32(vshrq_n_s32(pu, 15), vshrq_n_s32(pv, 15), v_scr);
        neon_eval_4(p->lut64, py0_lo, cb, vandq_s32(pu, mask), vandq_s32(pv, mask), p->sy, p->scr, &r0[0], &r0[1]);

        pu = neon_map_axis_4(vget_high_u16(su_t), u_sc, u_of, u_mx);
        pv = neon_map_axis_4(vget_high_u16(sv_t), v_sc, v_of, v_mx);
        cb = vmlaq_s32(vshrq_n_s32(pu, 15), vshrq_n_s32(pv, 15), v_scr);
        neon_eval_4(p->lut64, py0_hi, cb, vandq_s32(pu, mask), vandq_s32(pv, mask), p->sy, p->scr, &r0[2], &r0[3]);

        pu = neon_map_axis_4(vget_low_u16(su_b), u_sc, u_of, u_mx);
        pv = neon_map_axis_4(vget_low_u16(sv_b), v_sc, v_of, v_mx);
        cb = vmlaq_s32(vshrq_n_s32(pu, 15), vshrq_n_s32(pv, 15), v_scr);
        neon_eval_4(p->lut64, py1_lo, cb, vandq_s32(pu, mask), vandq_s32(pv, mask), p->sy, p->scr, &r1[0], &r1[1]);

        pu = neon_map_axis_4(vget_high_u16(su_b), u_sc, u_of, u_mx);
        pv = neon_map_axis_4(vget_high_u16(sv_b), v_sc, v_of, v_mx);
        cb = vmlaq_s32(vshrq_n_s32(pu, 15), vshrq_n_s32(pv, 15), v_scr);
        neon_eval_4(p->lut64, py1_hi, cb, vandq_s32(pu, mask), vandq_s32(pv, mask), p->sy, p->scr, &r1[2], &r1[3]);

        for (int q = 0; q < 4; q++) {
            int16_t a0[8], a1[8];
            vst1q_s16(a0, r0[q]);
            vst1q_s16(a1, r1[q]);
            int x0 = x + q * 2;
            int x1 = x0 + 1;
            int dy00 = p->dither ? k_bayer4x4_q7[y0_idx][x0 & 3] : 64;
            int dy01 = p->dither ? k_bayer4x4_q7[y0_idx][x1 & 3] : 64;
            int dy10 = p->dither ? k_bayer4x4_q7[y1_idx][x0 & 3] : 64;
            int dy11 = p->dither ? k_bayer4x4_q7[y1_idx][x1 & 3] : 64;
            dst_y0[x0] = (uint8_t)((a0[0] + dy00) >> 7);
            dst_y0[x1] = (uint8_t)((a0[4] + dy01) >> 7);
            dst_y1[x0] = (uint8_t)((a1[0] + dy10) >> 7);
            dst_y1[x1] = (uint8_t)((a1[4] + dy11) >> 7);

            int16x8_t vavg = vrhaddq_s16(r0[q], r1[q]);
            int16x4_t ev = vget_low_s16(vavg);
            int16x4_t od = vget_high_s16(vavg);
            int16x4_t c;
            if (cosited) {
                int16x4_t ol = (cx == 0 && q == 0) ? ev : prev_odd;
                c = vrhadd_s16(ev, vrhadd_s16(ol, od));
                prev_odd = od;
            } else {
                c = vrhadd_s16(ev, od);
            }
            int dc = p->dither ? k_bayer4x4_q7[u_idx][(cx + q) & 3] : 64;
            write_uv_out(dst_u, dst_v, cx + q, p->out_fmt,
                         (uint8_t)((vget_lane_s16(c, 1) + dc) >> 7),
                         (uint8_t)((vget_lane_s16(c, 2) + dc) >> 7));
        }
    }

    if (cw_simd < cw) {
        int prev_u = cosited ? vget_lane_s16(prev_odd, 1) : 0;
        int prev_v = cosited ? vget_lane_s16(prev_odd, 2) : 0;
        process_row_pair_scalar_tail(p, src_y0, src_y1,
                                     src_u_prev, src_u_cur, src_u_next,
                                     src_v_prev, src_v_cur, src_v_next,
                                     dst_y0, dst_y1, dst_u, dst_v,
                                     cw_simd, cw, prev_u, prev_v);
    }
}
#endif /* SILO_HAVE_NEON_SIMD */

/* ---- Dispatch helper for a single 2-row strip ---- */

static inline void dispatch_row_pair(enum SiloSimdBackend simd, const RowParams *p,
                                     const uint8_t *src_y0, const uint8_t *src_y1,
                                     const uint8_t *src_u_prev, const uint8_t *src_u_cur, const uint8_t *src_u_next,
                                     const uint8_t *src_v_prev, const uint8_t *src_v_cur, const uint8_t *src_v_next,
                                     uint8_t *dst_y0, uint8_t *dst_y1,
                                     uint8_t *dst_u, uint8_t *dst_v)
{
#if defined(SILO_HAVE_X86_SIMD)
    if (simd == SILO_SIMD_AVX512) {
        process_row_pair_avx512(p, src_y0, src_y1,
                                src_u_prev, src_u_cur, src_u_next,
                                src_v_prev, src_v_cur, src_v_next,
                                dst_y0, dst_y1, dst_u, dst_v);
        return;
    }
    if (simd == SILO_SIMD_AVX2) {
        process_row_pair_avx2(p, src_y0, src_y1,
                              src_u_prev, src_u_cur, src_u_next,
                              src_v_prev, src_v_cur, src_v_next,
                              dst_y0, dst_y1, dst_u, dst_v);
        return;
    }
#elif defined(SILO_HAVE_NEON_SIMD)
    if (simd == SILO_SIMD_NEON) {
        process_row_pair_neon(p, src_y0, src_y1,
                              src_u_prev, src_u_cur, src_u_next,
                              src_v_prev, src_v_cur, src_v_next,
                              dst_y0, dst_y1, dst_u, dst_v);
        return;
    }
#endif
    process_row_pair_scalar_tail(p, src_y0, src_y1,
                                 src_u_prev, src_u_cur, src_u_next,
                                 src_v_prev, src_v_cur, src_v_next,
                                 dst_y0, dst_y1, dst_u, dst_v,
                                 0, p->width >> 1, 0, 0);
}

/* ==========================================================================
 * Separable Mitchell-Netravali 4:4:4 + 4:4:4 Tetrahedral LUT + Mitchell 4:2:0
 * (plus Dolby Vision Profile 5 RPU-first linear-light Mitchell scaling)
 * ========================================================================== */

typedef struct SiloMitchell1D {
    int in_len;
    int out_len;
    int max_taps;     /* padded to multiple of 8 for SIMD */
    float shift;
    int safe_start;   /* first o with start[o] >= 0 && start[o] + max_taps <= in_len */
    int safe_end;     /* one past last safe o */
    int *start;       /* [out_len]: raw x0 */
    int *count;       /* [out_len]: active taps */
    int16_t *w_q14;   /* [out_len * max_taps]: Q14 weights, sum == 16384 */
    float *w_f32;     /* [out_len * max_taps]: normalized float weights */
    int *indices;     /* [out_len * max_taps]: clamped source indices */
    /* 16-output blocks for the AVX-512 permute kernel: every tap of a block lies inside one
     * 64-sample source window, so a block is two loads plus one permute+multiply-add per tap pair. */
    int blk_n;        /* number of blocks (0 = kernel not applicable) */
    int blk_reg;      /* leading blocks at consecutive 16-output steps; a trailing block may overlap */
    int blk_uniform;  /* all regular blocks share block 0's indices and weights (integer-period ratios) */
    int blk_pairs;    /* tap pairs per output */
    int blk_end;      /* one past the last output covered */
    int *blk_o;       /* [blk_n]: first output of the block */
    int *blk_base;    /* [blk_n]: source index of the block's window */
    int16_t *blk_idx; /* [blk_n * 32]: permute indices of tap pair 0 */
    int16_t *blk_w;   /* [blk_n * blk_pairs * 32]: Q14 weights, interleaved per output */
    /* Phase-split form (AVX2 / NEON): ps_p source samples advance per ps_q outputs. */
    int ps_p;             /* 0 = not applicable */
    int ps_q;
    int ps_taps;          /* even tap count */
    int ps_o0;            /* first output covered */
    int ps_m[2];          /* outputs per output phase */
    int ps_base;          /* source index where the phase rows start */
    int ps_n;             /* samples needed per phase row */
    int ps_stride;        /* scratch stride of one phase row */
    int ps_rsel[2][16];   /* per output phase and tap: phase row */
    int ps_roff[2][16];   /* per output phase and tap: offset into that row */
    int16_t ps_w[2][16];
} SiloMitchell1D;

static void mitchell_1d_free(SiloMitchell1D **pp)
{
    SiloMitchell1D *p = *pp;
    if (!p)
        return;
    av_freep(&p->start);
    av_freep(&p->count);
    av_freep(&p->w_q14);
    av_freep(&p->w_f32);
    av_freep(&p->indices);
    av_freep(&p->blk_o);
    av_freep(&p->blk_base);
    av_freep(&p->blk_idx);
    av_freep(&p->blk_w);
    av_freep(pp);
}

/* triangle != 0 builds the anti-aliased bilinear (triangle, radius 1) filter of quality=balanced. */
/* qsum is the integer the Q14 weights of each output sum to (16384 = unity gain). */
static SiloMitchell1D *mitchell_1d_create(int in_len, int out_len, float shift, int triangle, int qsum)
{
    SiloMitchell1D *p = av_mallocz(sizeof(*p));
    if (!p)
        return NULL;

    p->in_len  = in_len;
    p->out_len = out_len;
    p->shift   = shift;

    float scale  = (float)in_len / (float)out_len;
    float fs     = fmaxf(scale, 1.0f);
    float inv_fs = 1.0f / fs;
    float rad    = (triangle ? 1.0f : 2.0f) * fs;

    int raw_max = 1;
    for (int o = 0; o < out_len; o++) {
        float c = ((float)o + 0.5f) * scale - 0.5f + shift;
        int x0 = (int)ceilf(c - rad);
        int x1 = (int)floorf(c + rad);
        int cnt = x1 - x0 + 1;
        if (cnt > raw_max)
            raw_max = cnt;
    }
    int max_taps = (raw_max + 7) & ~7;
    if (max_taps < 8)
        max_taps = 8;
    p->max_taps = max_taps;

    p->start   = av_calloc((size_t)out_len, sizeof(int));
    p->count   = av_calloc((size_t)out_len, sizeof(int));
    p->w_q14   = av_calloc((size_t)out_len * (size_t)max_taps, sizeof(int16_t));
    p->w_f32   = av_calloc((size_t)out_len * (size_t)max_taps, sizeof(float));
    p->indices = av_calloc((size_t)out_len * (size_t)max_taps, sizeof(int));
    if (!p->start || !p->count || !p->w_q14 || !p->w_f32 || !p->indices) {
        mitchell_1d_free(&p);
        return NULL;
    }

    p->safe_start = out_len;
    p->safe_end   = 0;

    for (int o = 0; o < out_len; o++) {
        float c = ((float)o + 0.5f) * scale - 0.5f + shift;
        int x0 = (int)ceilf(c - rad);
        int x1 = (int)floorf(c + rad);
        int cnt = x1 - x0 + 1;
        if (cnt < 1) {
            x0 = x1 = av_clip((int)llroundf(c), 0, in_len - 1);
            cnt = 1;
        }
        p->start[o] = x0;
        p->count[o] = cnt;

        float *wf = p->w_f32 + (size_t)o * (size_t)max_taps;
        int16_t *wq = p->w_q14 + (size_t)o * (size_t)max_taps;
        int *idx = p->indices + (size_t)o * (size_t)max_taps;

        double wsum = 0.0;
        for (int k = 0; k < cnt; k++) {
            float wx = (c - (float)(x0 + k)) * inv_fs;
            float w = triangle ? FFMAX(1.0f - fabsf(wx), 0.0f) : silo_mitchell_weight(wx);
            wf[k] = w;
            wsum += (double)w;
            idx[k] = av_clip(x0 + k, 0, in_len - 1);
        }
        double inv_w = (wsum > 1e-12) ? (1.0 / wsum) : 0.0;
        int sum_q = 0;
        int max_k = 0;
        float max_w = -1e9f;
        for (int k = 0; k < cnt; k++) {
            double wn = (double)wf[k] * inv_w;
            wf[k] = (float)wn;
            int q = (int)llround(wn * (double)qsum);
            wq[k] = (int16_t)q;
            sum_q += q;
            if (wf[k] > max_w) {
                max_w = wf[k];
                max_k = k;
            }
        }
        wq[max_k] = (int16_t)(wq[max_k] + (qsum - sum_q));
        for (int k = cnt; k < max_taps; k++) {
            wf[k] = 0.0f;
            wq[k] = 0;
            idx[k] = av_clip(x1, 0, in_len - 1);
        }

        if (x0 >= 0 && x0 + max_taps <= in_len) {
            if (p->safe_start == out_len)
                p->safe_start = o;
            p->safe_end = o + 1;
        }
    }
    if (p->safe_start > p->safe_end) {
        p->safe_start = out_len;
        p->safe_end   = out_len;
    }

    /* Block tables for the permute kernel. Optional: on any failure blk_n stays 0. */
    {
        int taps = 0;
        for (int o = 0; o < out_len; o++)
            taps = FFMAX(taps, p->count[o]);
        taps = (taps + 1) & ~1;
        int nreg = 0;
        for (int o0 = p->safe_start; o0 + 16 <= p->safe_end; o0 += 16) {
            int base = p->start[o0];
            if (p->start[o0 + 15] - base + taps > 64) {
                /* 16 outputs do not always fit one 64-sample window at this ratio (about 3.3:1 and
                 * beyond): leave the whole row to the other kernels rather than most of it to scalar. */
                nreg = 0;
                break;
            }
            if (base + 64 > in_len)
                break;
            nreg++;
        }
        int nblk = nreg;
        int tail_o0 = -1;
        /* One more block ending at safe_end, overlapping the regular ones. It must start inside their
         * coverage: the scalar pass resumes at blk_end, so a gap before the tail would never be written. */
        if (nreg > 0 && p->safe_start + nreg * 16 < p->safe_end && p->safe_end - 16 <= p->safe_start + nreg * 16) {
            int o0 = p->safe_end - 16;
            int base = p->start[o0];
            if (p->start[o0 + 15] - base + taps <= 64 && base + 64 <= in_len) {
                tail_o0 = o0;
                nblk++;
            }
        }
        if (nblk > 0 && taps <= max_taps) {
            const int pairs = taps >> 1;
            p->blk_o    = av_calloc((size_t)nblk, sizeof(int));
            p->blk_base = av_calloc((size_t)nblk, sizeof(int));
            p->blk_idx  = av_calloc((size_t)nblk * 32, sizeof(int16_t));
            p->blk_w    = av_calloc((size_t)nblk * (size_t)pairs * 32, sizeof(int16_t));
            if (p->blk_o && p->blk_base && p->blk_idx && p->blk_w) {
                for (int b = 0; b < nblk; b++) {
                    const int o0 = (b < nreg) ? p->safe_start + b * 16 : tail_o0;
                    const int base = p->start[o0];
                    p->blk_o[b]    = o0;
                    p->blk_base[b] = base;
                    for (int i = 0; i < 16; i++) {
                        const int rel = p->start[o0 + i] - base;
                        const int16_t *wq = p->w_q14 + (size_t)(o0 + i) * (size_t)max_taps;
                        p->blk_idx[b * 32 + 2 * i + 0] = (int16_t)rel;
                        p->blk_idx[b * 32 + 2 * i + 1] = (int16_t)(rel + 1);
                        for (int j = 0; j < pairs; j++) {
                            int16_t *bw = p->blk_w + ((size_t)b * (size_t)pairs + (size_t)j) * 32;
                            bw[2 * i + 0] = wq[2 * j + 0];
                            bw[2 * i + 1] = wq[2 * j + 1];
                        }
                    }
                }
                int uniform = 1;
                for (int b = 1; b < nreg && uniform; b++) {
                    if (memcmp(p->blk_idx, p->blk_idx + (size_t)b * 32, 32 * sizeof(int16_t)) ||
                        memcmp(p->blk_w, p->blk_w + (size_t)b * (size_t)pairs * 32, (size_t)pairs * 32 * sizeof(int16_t)))
                        uniform = 0;
                }
                p->blk_n       = nblk;
                p->blk_reg     = nreg;
                p->blk_uniform = uniform && pairs <= 8;
                p->blk_pairs   = pairs;
                p->blk_end     = (tail_o0 >= 0) ? p->safe_end : p->safe_start + nreg * 16;
            } else {
                av_freep(&p->blk_o);
                av_freep(&p->blk_base);
                av_freep(&p->blk_idx);
                av_freep(&p->blk_w);
            }
        }
    }

    /* Phase-split tables: valid when starts and weights repeat every q outputs with a source step of p. */
    {
#if defined(SILO_HAVE_NEON_SIMD)
        const int max_p = 4;
#else
        const int max_p = 3;
#endif
        const int ss = p->safe_start, se = p->safe_end;
        int taps = 0;
        for (int o = ss; o < se; o++)
            taps = FFMAX(taps, p->count[o]);
        taps = (taps + 1) & ~1;
        for (int q = 1; q <= 2 && !p->ps_p && taps >= 2 && taps <= 16 && taps <= max_taps; q++) {
            if (se - ss < 8 * q)
                break;
            const int step = p->start[ss + q] - p->start[ss];
            if (step < 1 || step > max_p)
                continue;
            int ok = 1;
            for (int o = ss; o + q < se && ok; o++) {
                if (p->start[o + q] - p->start[o] != step ||
                    memcmp(p->w_q14 + (size_t)o * (size_t)max_taps, p->w_q14 + (size_t)(o + q) * (size_t)max_taps,
                           (size_t)max_taps * sizeof(int16_t)))
                    ok = 0;
            }
            if (!ok)
                continue;
            const int base = p->start[ss];
            int n = 0;
            for (int e = 0; e < q; e++) {
                const int m = (se - ss - e + q - 1) / q;
                const int delta = p->start[ss + e] - base;
                const int16_t *wq = p->w_q14 + (size_t)(ss + e) * (size_t)max_taps;
                if (delta < 0)
                    ok = 0;
                p->ps_m[e] = m;
                for (int k = 0; k < taps && ok; k++) {
                    p->ps_rsel[e][k] = (delta + k) % step;
                    p->ps_roff[e][k] = (delta + k) / step;
                    p->ps_w[e][k]    = wq[k];
                    n = FFMAX(n, p->ps_roff[e][k] + m);
                }
            }
            if (!ok) {
                p->ps_m[0] = p->ps_m[1] = 0;
                continue;
            }
            if (q == 1)
                p->ps_m[1] = 0;
            p->ps_p      = step;
            p->ps_q      = q;
            p->ps_taps   = taps;
            p->ps_o0     = ss;
            p->ps_base   = base;
            p->ps_n      = n;
            p->ps_stride = FFALIGN(n + 16, 16);
        }
    }
    return p;
}

static void free_mitchell_state(SiloTonemapContext *s)
{
    mitchell_1d_free(&s->m_hy);
    mitchell_1d_free(&s->m_vy);
    mitchell_1d_free(&s->m_hc);
    mitchell_1d_free(&s->m_vc);
    mitchell_1d_free(&s->m_hy_t);
    mitchell_1d_free(&s->m_vy_t);
    mitchell_1d_free(&s->m_hc_t);
    mitchell_1d_free(&s->m_vc_t);
    av_freep(&s->m_horiz_y);
    av_freep(&s->m_horiz_u);
    av_freep(&s->m_horiz_v);
    av_freep(&s->m_tm_u_h);
    av_freep(&s->m_tm_v_h);
    av_freep(&s->m_dovi_h_g);
    av_freep(&s->m_dovi_h_b);
    s->m_chroma_loc = AVCHROMA_LOC_UNSPECIFIED;
}

static inline void get_chroma_shifts(enum AVChromaLocation loc, float *sx, float *sy)
{
    switch (loc) {
    case AVCHROMA_LOC_TOPLEFT:    *sx = 0.25f; *sy =  0.25f; break;
    case AVCHROMA_LOC_CENTER:     *sx = 0.0f;  *sy =  0.0f;  break;
    case AVCHROMA_LOC_TOP:        *sx = 0.0f;  *sy =  0.25f; break;
    case AVCHROMA_LOC_BOTTOMLEFT: *sx = 0.25f; *sy = -0.25f; break;
    case AVCHROMA_LOC_BOTTOM:     *sx = 0.0f;  *sy = -0.25f; break;
    case AVCHROMA_LOC_LEFT:
    default:                      *sx = 0.25f; *sy =  0.0f;  break;
    }
}

/* Weight sums of the vertical-first path for d-bit input codes (max code M = 2^d - 1):
 * vertical: sum = 2^14 * 2^d / M, so (sum of code * w) >> d is the normalised sample in Q14;
 * horizontal: sum = 4 * (M << (12 - d)), so (sum of q14 * w) >> 14 is the sample on a 14-bit code scale
 * [0 .. 4 * max_q12], which the LUT axis map of this path expects. */
static int mitchell_qsum_v(int depth)
{
    return (int)llround(16384.0 * (double)(1 << depth) / (double)((1 << depth) - 1));
}

static int mitchell_qsum_h(int depth)
{
    return 4 * (((1 << depth) - 1) << (12 - depth));
}

static int ensure_mitchell_chroma_plans(SiloTonemapContext *s, enum AVChromaLocation loc)
{
    if (loc == AVCHROMA_LOC_UNSPECIFIED)
        loc = AVCHROMA_LOC_LEFT;
    if (s->m_hc && s->m_vc && s->m_chroma_loc == loc)
        return 0;
    float sx, sy;
    get_chroma_shifts(loc, &sx, &sy);
    int in_cw = (s->in_w + 1) >> 1;
    int in_ch = (s->in_h + 1) >> 1;
    mitchell_1d_free(&s->m_hc);
    mitchell_1d_free(&s->m_vc);
    s->m_hc = mitchell_1d_create(in_cw, s->out_w, sx, s->balanced, 16384);
    s->m_vc = mitchell_1d_create(in_ch, s->out_h, sy, s->balanced, 16384);
    mitchell_1d_free(&s->m_hc_t);
    mitchell_1d_free(&s->m_vc_t);
    if (s->in_depth > 8) {
        s->m_hc_t = mitchell_1d_create(in_cw, s->out_w, sx, s->balanced, mitchell_qsum_h(s->in_depth));
        s->m_vc_t = mitchell_1d_create(in_ch, s->out_h, sy, s->balanced, mitchell_qsum_v(s->in_depth));
    }
    if (!s->m_hc || !s->m_vc || (s->in_depth > 8 && (!s->m_hc_t || !s->m_vc_t))) {
        mitchell_1d_free(&s->m_hc);
        mitchell_1d_free(&s->m_vc);
        mitchell_1d_free(&s->m_hc_t);
        mitchell_1d_free(&s->m_vc_t);
        return AVERROR(ENOMEM);
    }
    s->m_chroma_loc = loc;
    return 0;
}

/* Full-height horizontally scaled planes for the horizontal-first passes (and Dolby Vision's R plane). */
static int ensure_mitchell_hfirst_buffers(SiloTonemapContext *s, int need_chroma)
{
    const int in_ch = (s->in_h + 1) >> 1;
    if (!s->m_horiz_y)
        s->m_horiz_y = av_malloc((size_t)s->out_w * (size_t)s->in_h * sizeof(int16_t));
    if (need_chroma && !s->m_horiz_u)
        s->m_horiz_u = av_malloc((size_t)s->out_w * (size_t)in_ch * sizeof(int16_t));
    if (need_chroma && !s->m_horiz_v)
        s->m_horiz_v = av_malloc((size_t)s->out_w * (size_t)in_ch * sizeof(int16_t));
    if (!s->m_horiz_y || (need_chroma && (!s->m_horiz_u || !s->m_horiz_v)))
        return AVERROR(ENOMEM);
    return 0;
}

static int ensure_cpu_dovi_buffers(SiloTonemapContext *s)
{
    if (ensure_mitchell_hfirst_buffers(s, 0) < 0)
        return AVERROR(ENOMEM);
    if (s->m_dovi_h_g && s->m_dovi_h_b)
        return 0;
    size_t h_elems = (size_t)s->out_w * (size_t)s->in_h;
    s->m_dovi_h_g = av_malloc(h_elems * sizeof(int16_t));
    s->m_dovi_h_b = av_malloc(h_elems * sizeof(int16_t));
    if (!s->m_dovi_h_g || !s->m_dovi_h_b) {
        av_freep(&s->m_dovi_h_g);
        av_freep(&s->m_dovi_h_b);
        return AVERROR(ENOMEM);
    }
    return 0;
}

/* Cached 65^3 DV P5 reshaper -> PQ-encoded BT.2020 R'G'B' LUT (independent of L1!) */
static uint64_t compute_dovi_pq_lut_hash(const SiloColorResolved *r)
{
    uint64_t h = 14695981039346656037ULL;
    h ^= cpu_fnv1a_bytes(r->dovi.comp, sizeof(r->dovi.comp));
    h *= 1099511628211ULL;
    h ^= cpu_fnv1a_bytes(r->yuv_to_rgb, sizeof(r->yuv_to_rgb));
    h *= 1099511628211ULL;
    h ^= cpu_fnv1a_bytes(r->yuv_to_rgb_offset, sizeof(r->yuv_to_rgb_offset));
    h *= 1099511628211ULL;
    h ^= cpu_fnv1a_bytes(r->dovi_lms_to_bt2020, sizeof(r->dovi_lms_to_bt2020));
    h *= 1099511628211ULL;
    h ^= cpu_fnv1a_bytes(r->lut_min, sizeof(r->lut_min));
    h *= 1099511628211ULL;
    h ^= cpu_fnv1a_bytes(r->lut_max, sizeof(r->lut_max));
    return h;
}

typedef struct DoviPqLutTask {
    const SiloColorResolved *resolved;
    uint16_t *lut64;
    int n;
} DoviPqLutTask;

static int build_dovi_pq_lut_slice(AVFilterContext *ctx, void *arg, int jobnr, int nb_jobs)
{
    const DoviPqLutTask *t = (const DoviPqLutTask *)arg;
    const SiloColorResolved *r = t->resolved;
    const int n = t->n;
    const int y0 = (n * jobnr) / nb_jobs;
    const int y1 = (n * (jobnr + 1)) / nb_jobs;
    if (y0 >= y1)
        return 0;

    const float inv = 1.0f / (float)(n - 1);
    const float y_min = r->lut_min[0], y_span  = r->lut_max[0] - r->lut_min[0];
    const float u_min = r->lut_min[1], u_span  = r->lut_max[1] - r->lut_min[1];
    const float v_min = r->lut_min[2], v_span  = r->lut_max[2] - r->lut_min[2];

    for (int iy = y0; iy < y1; iy++) {
        float yv = av_clipf(y_min + ((float)iy * inv) * y_span, 0.0f, 1.0f);
        /* Precompute comp[0] reshape once per Y slice if polynomial */
        float sig0 = yv;
        int c0_is_poly = 0;
        {
            const SiloDoviComp *c0 = &r->dovi.comp[0];
            if (c0->num_pivots < 2) {
                sig0 = yv;
                c0_is_poly = 1;
            } else {
                int seg = 0;
                for (int i = 1; i < c0->num_pivots - 1; i++)
                    if (yv >= c0->pivots[i]) seg = i;
                if (c0->method[seg] == 0) {
                    float ov = (c0->poly_coeffs[seg][2] * yv + c0->poly_coeffs[seg][1]) * yv + c0->poly_coeffs[seg][0];
                    sig0 = av_clipf(ov, c0->pivots[0], c0->pivots[c0->num_pivots - 1]);
                    c0_is_poly = 1;
                }
            }
        }

        for (int icr = 0; icr < n; icr++) {
            float crv = av_clipf(v_min + ((float)icr * inv) * v_span, 0.0f, 1.0f);
            uint16_t *row = t->lut64 + ((size_t)(iy * n + icr) * (size_t)n) * 4;
            for (int icb = 0; icb < n; icb++) {
                float cbv = av_clipf(u_min + ((float)icb * inv) * u_span, 0.0f, 1.0f);
                float in_s[3] = { yv, cbv, crv };
                float sig[3];
                for (int c = 0; c < 3; c++) {
                    if (c == 0 && c0_is_poly) {
                        sig[0] = sig0;
                        continue;
                    }
                    const SiloDoviComp *comp = &r->dovi.comp[c];
                    if (comp->num_pivots < 2) {
                        sig[c] = in_s[c];
                        continue;
                    }
                    float sv = in_s[c];
                    int seg = 0;
                    for (int i = 1; i < comp->num_pivots - 1; i++)
                        if (sv >= comp->pivots[i]) seg = i;
                    float ov;
                    if (comp->method[seg] == 0) {
                        ov = (comp->poly_coeffs[seg][2] * sv + comp->poly_coeffs[seg][1]) * sv +
                             comp->poly_coeffs[seg][0];
                    } else {
                        int order = comp->mmr_order[seg];
                        float r0 = in_s[0], r1 = in_s[1], r2 = in_s[2];
                        float rr0 = r0 * r1, rr1 = r0 * r2, rr2 = r1 * r2, rr3 = rr0 * r2;
                        float v0 = r0, v1 = r1, v2 = r2;
                        float w0 = rr0, w1 = rr1, w2 = rr2, w3 = rr3;
                        ov = comp->mmr_constant[seg];
                        for (int j = 0; j < order && j < 3; j++) {
                            const float *mc = comp->mmr_coeffs[seg][j];
                            ov += mc[0] * v0 + mc[1] * v1 + mc[2] * v2 +
                                  mc[3] * w0 + mc[4] * w1 + mc[5] * w2 + mc[6] * w3;
                            v0 *= r0; v1 *= r1; v2 *= r2;
                            w0 *= rr0; w1 *= rr1; w2 *= rr2; w3 *= rr3;
                        }
                    }
                    sig[c] = av_clipf(ov, comp->pivots[0], comp->pivots[comp->num_pivots - 1]);
                }

                float lmspq_dv[3];
                fast_mat3(r->yuv_to_rgb, sig, lmspq_dv);
                lmspq_dv[0] += r->yuv_to_rgb_offset[0];
                lmspq_dv[1] += r->yuv_to_rgb_offset[1];
                lmspq_dv[2] += r->yuv_to_rgb_offset[2];

                float lms_dv[3] = {
                    fast_pq_eotf_10k(lmspq_dv[0]),
                    fast_pq_eotf_10k(lmspq_dv[1]),
                    fast_pq_eotf_10k(lmspq_dv[2]),
                };
                float rgb_lin[3];
                fast_mat3(r->dovi_lms_to_bt2020, lms_dv, rgb_lin);

                /* Store PQ-encoded BT.2020 R'G'B' scaled to [0..32760] (exact Q12 * 8) */
                row[icb * 4 + 0] = (uint16_t)(av_clipf(fast_pq_oetf_10k(rgb_lin[0]), 0.0f, 1.0f) * 32760.0f + 0.5f);
                row[icb * 4 + 1] = (uint16_t)(av_clipf(fast_pq_oetf_10k(rgb_lin[1]), 0.0f, 1.0f) * 32760.0f + 0.5f);
                row[icb * 4 + 2] = (uint16_t)(av_clipf(fast_pq_oetf_10k(rgb_lin[2]), 0.0f, 1.0f) * 32760.0f + 0.5f);
                row[icb * 4 + 3] = 0;
            }
        }
    }
    return 0;
}

static int get_or_build_dovi_pq_lut(AVFilterContext *ctx, const SiloColorResolved *r,
                                    const SiloDoviPqLutEntry **out_entry)
{
    SiloTonemapContext *s = ctx->priv;
    const int n = 65;
    uint64_t hash = compute_dovi_pq_lut_hash(r);

    int victim = 0;
    uint64_t oldest = UINT64_MAX;
    for (int i = 0; i < SILO_DOVI_LUT_SLOTS; i++) {
        SiloDoviPqLutEntry *e = &s->dovi_pq_cache[i];
        if (e->valid && e->n == n && e->hash == hash && e->lut64) {
            e->last_used = ++s->dovi_pq_lru;
            *out_entry = e;
            return 0;
        }
        if (!e->valid) {
            victim = i;
            oldest = 0;
        } else if (e->last_used < oldest) {
            oldest = e->last_used;
            victim = i;
        }
    }

    SiloDoviPqLutEntry *slot = &s->dovi_pq_cache[victim];
    if (!slot->lut64 || slot->n != n) {
        av_freep(&slot->lut64);
        slot->lut64 = av_malloc((size_t)n * (size_t)n * (size_t)n * 4 * sizeof(uint16_t));
        if (!slot->lut64) {
            slot->valid = 0;
            slot->n = 0;
            return AVERROR(ENOMEM);
        }
        slot->n = n;
    }

    DoviPqLutTask task = { .resolved = r, .lut64 = slot->lut64, .n = n };
    int nb_jobs = FFMIN(n, ff_filter_get_nb_threads(ctx));
    if (nb_jobs < 1)
        nb_jobs = 1;
    ff_filter_execute(ctx, build_dovi_pq_lut_slice, &task, NULL, nb_jobs);

    slot->valid     = 1;
    slot->hash      = hash;
    slot->last_used = ++s->dovi_pq_lru;
    *out_entry = slot;
    return 0;
}

/* ---- SIMD Horizontal Mitchell (int16_t source -> Q12 signed int16_t) ---- */

static inline void mitchell_h_edge_scalar(const SiloMitchell1D *restrict p,
                                          const int16_t *restrict src,
                                          int16_t *restrict dst,
                                          int o_start, int o_end,
                                          int h_shift, int h_round)
{
    const int mt = p->max_taps;
    for (int o = o_start; o < o_end; o++) {
        const int16_t *w = p->w_q14 + (size_t)o * (size_t)mt;
        const int *idx   = p->indices + (size_t)o * (size_t)mt;
        int cnt = p->count[o];
        int32_t acc = h_round;
        for (int k = 0; k < cnt; k++)
            acc += (int32_t)src[idx[k]] * (int32_t)w[k];
        dst[o] = (int16_t)av_clip_int16(acc >> h_shift);
    }
}

#if defined(SILO_HAVE_X86_SIMD)
static SILO_TARGET_AVX2 void mitchell_h_row_avx2(const SiloMitchell1D *restrict p,
                                                 const int16_t *restrict src,
                                                 int16_t *restrict dst,
                                                 int h_shift, int h_round)
{
    const int mt = p->max_taps;
    const __m128i v_rnd = _mm_set1_epi32(h_round);
    mitchell_h_edge_scalar(p, src, dst, 0, p->safe_start, h_shift, h_round);

    int o = p->safe_start;
    if (mt == 8) {
        for (; o + 4 <= p->safe_end; o += 4) {
            const int16_t *wp = p->w_q14 + (size_t)o * 8;
            __m128i p0 = _mm_madd_epi16(_mm_loadu_si128((const __m128i *)(src + p->start[o + 0])), _mm_loadu_si128((const __m128i *)(wp +  0)));
            __m128i p1 = _mm_madd_epi16(_mm_loadu_si128((const __m128i *)(src + p->start[o + 1])), _mm_loadu_si128((const __m128i *)(wp +  8)));
            __m128i p2 = _mm_madd_epi16(_mm_loadu_si128((const __m128i *)(src + p->start[o + 2])), _mm_loadu_si128((const __m128i *)(wp + 16)));
            __m128i p3 = _mm_madd_epi16(_mm_loadu_si128((const __m128i *)(src + p->start[o + 3])), _mm_loadu_si128((const __m128i *)(wp + 24)));
            __m128i s01 = _mm_hadd_epi32(p0, p1);
            __m128i s23 = _mm_hadd_epi32(p2, p3);
            __m128i sum = _mm_hadd_epi32(s01, s23);
            sum = _mm_sra_epi32(_mm_add_epi32(sum, v_rnd), _mm_cvtsi32_si128(h_shift));
            _mm_storel_epi64((__m128i *)(dst + o), _mm_packs_epi32(sum, sum));
        }
        for (; o < p->safe_end; o++) {
            const int16_t *sp = src + p->start[o];
            const int16_t *wp = p->w_q14 + (size_t)o * 8;
            __m128i pr = _mm_madd_epi16(_mm_loadu_si128((const __m128i *)sp), _mm_loadu_si128((const __m128i *)wp));
            __m128i s2 = _mm_add_epi32(pr, _mm_unpackhi_epi64(pr, pr));
            int32_t acc = _mm_cvtsi128_si32(s2) + _mm_extract_epi32(s2, 1) + h_round;
            dst[o] = (int16_t)(acc >> h_shift);
        }
    } else if (mt == 16) {
        for (; o + 4 <= p->safe_end; o += 4) {
            const int16_t *wp = p->w_q14 + (size_t)o * 16;
            __m256i p0 = _mm256_madd_epi16(_mm256_loadu_si256((const __m256i *)(src + p->start[o + 0])), _mm256_loadu_si256((const __m256i *)(wp +  0)));
            __m256i p1 = _mm256_madd_epi16(_mm256_loadu_si256((const __m256i *)(src + p->start[o + 1])), _mm256_loadu_si256((const __m256i *)(wp + 16)));
            __m256i p2 = _mm256_madd_epi16(_mm256_loadu_si256((const __m256i *)(src + p->start[o + 2])), _mm256_loadu_si256((const __m256i *)(wp + 32)));
            __m256i p3 = _mm256_madd_epi16(_mm256_loadu_si256((const __m256i *)(src + p->start[o + 3])), _mm256_loadu_si256((const __m256i *)(wp + 48)));
            __m256i s01 = _mm256_hadd_epi32(p0, p1);
            __m256i s23 = _mm256_hadd_epi32(p2, p3);
            __m256i s4  = _mm256_hadd_epi32(s01, s23);
            __m128i sum = _mm_add_epi32(_mm256_castsi256_si128(s4), _mm256_extracti128_si256(s4, 1));
            sum = _mm_sra_epi32(_mm_add_epi32(sum, v_rnd), _mm_cvtsi32_si128(h_shift));
            _mm_storel_epi64((__m128i *)(dst + o), _mm_packs_epi32(sum, sum));
        }
        for (; o < p->safe_end; o++) {
            const int16_t *sp = src + p->start[o];
            const int16_t *wp = p->w_q14 + (size_t)o * 16;
            __m256i pr = _mm256_madd_epi16(_mm256_loadu_si256((const __m256i *)sp), _mm256_loadu_si256((const __m256i *)wp));
            __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(pr), _mm256_extracti128_si256(pr, 1));
            __m128i s2 = _mm_add_epi32(s4, _mm_unpackhi_epi64(s4, s4));
            int32_t acc = _mm_cvtsi128_si32(s2) + _mm_extract_epi32(s2, 1) + h_round;
            dst[o] = (int16_t)(acc >> h_shift);
        }
    } else {
        for (; o < p->safe_end; o++) {
            const int16_t *sp = src + p->start[o];
            const int16_t *wp = p->w_q14 + (size_t)o * (size_t)mt;
            __m256i accv = _mm256_setzero_si256();
            int k = 0;
            for (; k + 16 <= mt; k += 16) {
                __m256i sv = _mm256_loadu_si256((const __m256i *)(sp + k));
                __m256i wv = _mm256_loadu_si256((const __m256i *)(wp + k));
                accv = _mm256_add_epi32(accv, _mm256_madd_epi16(sv, wv));
            }
            __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(accv), _mm256_extracti128_si256(accv, 1));
            for (; k + 8 <= mt; k += 8) {
                __m128i sv = _mm_loadu_si128((const __m128i *)(sp + k));
                __m128i wv = _mm_loadu_si128((const __m128i *)(wp + k));
                s4 = _mm_add_epi32(s4, _mm_madd_epi16(sv, wv));
            }
            __m128i s2 = _mm_add_epi32(s4, _mm_unpackhi_epi64(s4, s4));
            int32_t acc = _mm_cvtsi128_si32(s2) + _mm_extract_epi32(s2, 1) + h_round;
            dst[o] = (int16_t)(acc >> h_shift);
        }
    }

    mitchell_h_edge_scalar(p, src, dst, p->safe_end, p->out_len, h_shift, h_round);
}
#endif

#if defined(SILO_HAVE_NEON_SIMD)
static void mitchell_h_row_neon(const SiloMitchell1D *restrict p,
                                const int16_t *restrict src,
                                int16_t *restrict dst,
                                int h_shift, int h_round)
{
    const int mt = p->max_taps;
    const int32x4_t v_rnd = vdupq_n_s32(h_round);
    const int32x4_t v_neg_sh = vdupq_n_s32(-h_shift);
    mitchell_h_edge_scalar(p, src, dst, 0, p->safe_start, h_shift, h_round);

    int o = p->safe_start;
    for (; o + 4 <= p->safe_end; o += 4) {
        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
        const int16_t *s0 = src + p->start[o + 0];
        const int16_t *s1 = src + p->start[o + 1];
        const int16_t *s2 = src + p->start[o + 2];
        const int16_t *s3 = src + p->start[o + 3];
        const int16_t *w0 = p->w_q14 + (size_t)(o + 0) * (size_t)mt;
        const int16_t *w1 = p->w_q14 + (size_t)(o + 1) * (size_t)mt;
        const int16_t *w2 = p->w_q14 + (size_t)(o + 2) * (size_t)mt;
        const int16_t *w3 = p->w_q14 + (size_t)(o + 3) * (size_t)mt;
        for (int k = 0; k < mt; k += 8) {
            int16x8_t sv0 = vld1q_s16(s0 + k), wv0 = vld1q_s16(w0 + k);
            int16x8_t sv1 = vld1q_s16(s1 + k), wv1 = vld1q_s16(w1 + k);
            int16x8_t sv2 = vld1q_s16(s2 + k), wv2 = vld1q_s16(w2 + k);
            int16x8_t sv3 = vld1q_s16(s3 + k), wv3 = vld1q_s16(w3 + k);
            a0 = vmlal_s16(a0, vget_low_s16(sv0), vget_low_s16(wv0));
            a0 = vmlal_high_s16(a0, sv0, wv0);
            a1 = vmlal_s16(a1, vget_low_s16(sv1), vget_low_s16(wv1));
            a1 = vmlal_high_s16(a1, sv1, wv1);
            a2 = vmlal_s16(a2, vget_low_s16(sv2), vget_low_s16(wv2));
            a2 = vmlal_high_s16(a2, sv2, wv2);
            a3 = vmlal_s16(a3, vget_low_s16(sv3), vget_low_s16(wv3));
            a3 = vmlal_high_s16(a3, sv3, wv3);
        }
        int32x4_t s01 = vpaddq_s32(a0, a1);
        int32x4_t s23 = vpaddq_s32(a2, a3);
        int32x4_t sum = vpaddq_s32(s01, s23);
        sum = vshlq_s32(vaddq_s32(sum, v_rnd), v_neg_sh);
        vst1_s16(dst + o, vqmovn_s32(sum));
    }
    for (; o < p->safe_end; o++) {
        const int16_t *sp = src + p->start[o];
        const int16_t *wp = p->w_q14 + (size_t)o * (size_t)mt;
        int32x4_t acc = vdupq_n_s32(0);
        for (int k = 0; k < mt; k += 8) {
            int16x8_t sv = vld1q_s16(sp + k);
            int16x8_t wv = vld1q_s16(wp + k);
            acc = vmlal_s16(acc, vget_low_s16(sv), vget_low_s16(wv));
            acc = vmlal_high_s16(acc, sv, wv);
        }
        dst[o] = (int16_t)((vaddvq_s32(acc) + h_round) >> h_shift);
    }

    mitchell_h_edge_scalar(p, src, dst, p->safe_end, p->out_len, h_shift, h_round);
}
#endif

static inline void mitchell_h_row_dispatch(enum SiloSimdBackend simd,
                                           const SiloMitchell1D *restrict p,
                                           const int16_t *restrict src,
                                           int16_t *restrict dst,
                                           int h_shift, int h_round)
{
#if defined(SILO_HAVE_X86_SIMD)
    if (simd == SILO_SIMD_AVX512 || simd == SILO_SIMD_AVX2) {
        mitchell_h_row_avx2(p, src, dst, h_shift, h_round);
        return;
    }
#elif defined(SILO_HAVE_NEON_SIMD)
    if (simd == SILO_SIMD_NEON) {
        mitchell_h_row_neon(p, src, dst, h_shift, h_round);
        return;
    }
#endif
    mitchell_h_edge_scalar(p, src, dst, 0, p->out_len, h_shift, h_round);
}

/* ---- SIMD Vertical Mitchell (Q12 signed int16_t rows -> clamped uint16_t Q12 row) ---- */

static inline void mitchell_v_row_scalar(const SiloMitchell1D *restrict p,
                                         const int16_t *restrict src,
                                         int width, int oy, int max_q12,
                                         uint16_t *restrict dst,
                                         int ox_start)
{
    const int mt = p->max_taps;
    const int cnt = p->count[oy];
    const int16_t *w = p->w_q14 + (size_t)oy * (size_t)mt;
    const int *idx   = p->indices + (size_t)oy * (size_t)mt;
    for (int ox = ox_start; ox < width; ox++) {
        int32_t acc = 8192;
        for (int k = 0; k < cnt; k++)
            acc += (int32_t)src[(size_t)idx[k] * (size_t)width + (size_t)ox] * (int32_t)w[k];
        int v = acc >> 14;
        if (v < 0) v = 0; else if (v > max_q12) v = max_q12;
        dst[ox] = (uint16_t)v;
    }
}

#if defined(SILO_HAVE_X86_SIMD)
static SILO_TARGET_AVX512 void mitchell_v_row_avx512(const SiloMitchell1D *restrict p,
                                                     const int16_t *restrict src,
                                                     int width, int oy, int max_q12,
                                                     uint16_t *restrict dst)
{
    const int mt = p->max_taps;
    const int cnt = p->count[oy];
    const int16_t *w = p->w_q14 + (size_t)oy * (size_t)mt;
    const int *idx   = p->indices + (size_t)oy * (size_t)mt;
    const __m512i v_rnd  = _mm512_set1_epi32(8192);
    const __m512i v_zero = _mm512_setzero_si512();
    const __m512i v_max  = _mm512_set1_epi32(max_q12);

    int ox = 0;
    for (; ox + 16 <= width; ox += 16) {
        __m512i acc = v_rnd;
        for (int k = 0; k < cnt; k++) {
            __m256i s16 = _mm256_loadu_si256((const __m256i *)(src + (size_t)idx[k] * (size_t)width + (size_t)ox));
            __m512i s32 = _mm512_cvtepi16_epi32(s16);
            __m512i wk  = _mm512_set1_epi32((int32_t)w[k]);
            acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(s32, wk));
        }
        acc = _mm512_srai_epi32(acc, 14);
        acc = _mm512_min_epi32(_mm512_max_epi32(acc, v_zero), v_max);
        _mm256_storeu_si256((__m256i *)(dst + ox), _mm512_cvtepi32_epi16(acc));
    }
    if (ox < width)
        mitchell_v_row_scalar(p, src, width, oy, max_q12, dst, ox);
}

static SILO_TARGET_AVX2 void mitchell_v_row_avx2(const SiloMitchell1D *restrict p,
                                                 const int16_t *restrict src,
                                                 int width, int oy, int max_q12,
                                                 uint16_t *restrict dst)
{
    const int mt = p->max_taps;
    const int cnt = p->count[oy];
    const int16_t *w = p->w_q14 + (size_t)oy * (size_t)mt;
    const int *idx   = p->indices + (size_t)oy * (size_t)mt;
    const __m256i v_rnd  = _mm256_set1_epi32(8192);
    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_max  = _mm256_set1_epi32(max_q12);

    int ox = 0;
    for (; ox + 8 <= width; ox += 8) {
        __m256i acc = v_rnd;
        for (int k = 0; k < cnt; k++) {
            __m128i s16 = _mm_loadu_si128((const __m128i *)(src + (size_t)idx[k] * (size_t)width + (size_t)ox));
            __m256i s32 = _mm256_cvtepi16_epi32(s16);
            __m256i wk  = _mm256_set1_epi32((int32_t)w[k]);
            acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(s32, wk));
        }
        acc = _mm256_srai_epi32(acc, 14);
        acc = _mm256_min_epi32(_mm256_max_epi32(acc, v_zero), v_max);
        __m128i lo = _mm256_castsi256_si128(acc);
        __m128i hi = _mm256_extracti128_si256(acc, 1);
        _mm_storeu_si128((__m128i *)(dst + ox), _mm_packus_epi32(lo, hi));
    }
    if (ox < width)
        mitchell_v_row_scalar(p, src, width, oy, max_q12, dst, ox);
}
#endif

#if defined(SILO_HAVE_NEON_SIMD)
static void mitchell_v_row_neon(const SiloMitchell1D *restrict p,
                                const int16_t *restrict src,
                                int width, int oy, int max_q12,
                                uint16_t *restrict dst)
{
    const int mt = p->max_taps;
    const int cnt = p->count[oy];
    const int16_t *w = p->w_q14 + (size_t)oy * (size_t)mt;
    const int *idx   = p->indices + (size_t)oy * (size_t)mt;
    const int32x4_t v_rnd  = vdupq_n_s32(8192);
    const int32x4_t v_zero = vdupq_n_s32(0);
    const int32x4_t v_max  = vdupq_n_s32(max_q12);

    int ox = 0;
    for (; ox + 8 <= width; ox += 8) {
        int32x4_t lo = v_rnd;
        int32x4_t hi = v_rnd;
        for (int k = 0; k < cnt; k++) {
            int16x8_t sv = vld1q_s16(src + (size_t)idx[k] * (size_t)width + (size_t)ox);
            int16x4_t wk = vdup_n_s16(w[k]);
            lo = vmlal_s16(lo, vget_low_s16(sv), wk);
            hi = vmlal_s16(hi, vget_high_s16(sv), wk);
        }
        lo = vminq_s32(vmaxq_s32(vshrq_n_s32(lo, 14), v_zero), v_max);
        hi = vminq_s32(vmaxq_s32(vshrq_n_s32(hi, 14), v_zero), v_max);
        uint16x8_t out = vcombine_u16(vqmovun_s32(lo), vqmovun_s32(hi));
        vst1q_u16(dst + ox, out);
    }
    if (ox < width)
        mitchell_v_row_scalar(p, src, width, oy, max_q12, dst, ox);
}
#endif

static inline void mitchell_v_row_dispatch(enum SiloSimdBackend simd,
                                           const SiloMitchell1D *restrict p,
                                           const int16_t *restrict src,
                                           int width, int oy, int max_q12,
                                           uint16_t *restrict dst)
{
#if defined(SILO_HAVE_X86_SIMD)
    if (simd == SILO_SIMD_AVX512) {
        mitchell_v_row_avx512(p, src, width, oy, max_q12, dst);
        return;
    }
    if (simd == SILO_SIMD_AVX2) {
        mitchell_v_row_avx2(p, src, width, oy, max_q12, dst);
        return;
    }
#elif defined(SILO_HAVE_NEON_SIMD)
    if (simd == SILO_SIMD_NEON) {
        mitchell_v_row_neon(p, src, width, oy, max_q12, dst);
        return;
    }
#endif
    mitchell_v_row_scalar(p, src, width, oy, max_q12, dst, 0);
}

/* ---- Vertical Mitchell over int16 rows addressed by pointer (pairwise multiply-add) ----
 * dst[x] = clamp(sat16((round + sum_k rows[k][x] * w[k]) >> shift), lo, hi)
 * n is even; padded taps carry weight 0 and a valid row pointer. */

#define SILO_MITCHELL_MAX_VTAPS 64
#ifndef SILO_VFIRST_BAND
#define SILO_VFIRST_BAND 8   /* output rows per band in the vertical-first path */
#endif

/* Truncate a positive Q14 value to the precision a half float has at that magnitude:
 * 1 Q14 unit below 0.125, then 2, 4, 8 and 16 units per binade. This is what a renderer that stores
 * its scaled image in a 16-bit float target keeps, and it decides how flat areas round in 8 bits. */
static inline int mitchell_trunc_half_q14(int v)
{
    return v > 16383 ? (v & ~15) : v > 8191 ? (v & ~7) : v > 4095 ? (v & ~3) : v > 2047 ? (v & ~1) : v;
}

static inline void mitchell_vrows_scalar(const int16_t *const *restrict rows, const int16_t *restrict w, int n,
                                         int x0, int width, int shift, int lo, int hi, int16_t *restrict dst, int trunc)
{
    const int32_t rnd = trunc ? 0 : (1 << (shift - 1));
    for (int x = x0; x < width; x++) {
        int32_t acc = rnd;
        for (int k = 0; k < n; k++)
            acc += (int32_t)rows[k][x] * (int32_t)w[k];
        int v = acc >> shift;
        if (v < -32768) v = -32768; else if (v > 32767) v = 32767;
        if (v < lo) v = lo; else if (v > hi) v = hi;
        dst[x] = (int16_t)(trunc ? mitchell_trunc_half_q14(v) : v);
    }
}

#if defined(SILO_HAVE_X86_SIMD)
static SILO_TARGET_AVX512 SILO_ALWAYS_INLINE __m512i mitchell_trunc_half_avx512(__m512i r)
{
    __m512i low = _mm512_maskz_set1_epi16(_mm512_cmpgt_epi16_mask(r, _mm512_set1_epi16(2047)), 1);
    low = _mm512_mask_set1_epi16(low, _mm512_cmpgt_epi16_mask(r, _mm512_set1_epi16(4095)), 3);
    low = _mm512_mask_set1_epi16(low, _mm512_cmpgt_epi16_mask(r, _mm512_set1_epi16(8191)), 7);
    low = _mm512_mask_set1_epi16(low, _mm512_cmpgt_epi16_mask(r, _mm512_set1_epi16(16383)), 15);
    return _mm512_andnot_si512(low, r);
}

static SILO_TARGET_AVX512 void mitchell_vrows_avx512(const int16_t *const *restrict rows, const int16_t *restrict w, int n,
                                                     int width, int shift, int lo, int hi, int16_t *restrict dst, int trunc)
{
    __m512i wp[SILO_MITCHELL_MAX_VTAPS / 2];
    const int np = n >> 1;
    for (int k = 0; k < np; k++)
        wp[k] = _mm512_set1_epi32((int32_t)((uint32_t)(uint16_t)w[2 * k] | ((uint32_t)(uint16_t)w[2 * k + 1] << 16)));
    const __m512i v_rnd = _mm512_set1_epi32(trunc ? 0 : (1 << (shift - 1)));
    const __m128i v_sh  = _mm_cvtsi32_si128(shift);
    const __m512i v_lo  = _mm512_set1_epi16((int16_t)lo);
    const __m512i v_hi  = _mm512_set1_epi16((int16_t)hi);

    int x = 0;
    for (; x + 32 <= width; x += 32) {
        __m512i alo = v_rnd, ahi = v_rnd;
        for (int k = 0; k < np; k++) {
            __m512i a = _mm512_loadu_si512((const void *)(rows[2 * k] + x));
            __m512i b = _mm512_loadu_si512((const void *)(rows[2 * k + 1] + x));
            alo = _mm512_add_epi32(alo, _mm512_madd_epi16(_mm512_unpacklo_epi16(a, b), wp[k]));
            ahi = _mm512_add_epi32(ahi, _mm512_madd_epi16(_mm512_unpackhi_epi16(a, b), wp[k]));
        }
        __m512i r = _mm512_packs_epi32(_mm512_sra_epi32(alo, v_sh), _mm512_sra_epi32(ahi, v_sh));
        r = _mm512_min_epi16(_mm512_max_epi16(r, v_lo), v_hi);
        if (trunc)
            r = mitchell_trunc_half_avx512(r);
        _mm512_storeu_si512((void *)(dst + x), r);
    }
    if (x < width) {
        const __mmask32 m = (__mmask32)((1u << (width - x)) - 1u);
        __m512i alo = v_rnd, ahi = v_rnd;
        for (int k = 0; k < np; k++) {
            __m512i a = _mm512_maskz_loadu_epi16(m, (const void *)(rows[2 * k] + x));
            __m512i b = _mm512_maskz_loadu_epi16(m, (const void *)(rows[2 * k + 1] + x));
            alo = _mm512_add_epi32(alo, _mm512_madd_epi16(_mm512_unpacklo_epi16(a, b), wp[k]));
            ahi = _mm512_add_epi32(ahi, _mm512_madd_epi16(_mm512_unpackhi_epi16(a, b), wp[k]));
        }
        __m512i r = _mm512_packs_epi32(_mm512_sra_epi32(alo, v_sh), _mm512_sra_epi32(ahi, v_sh));
        r = _mm512_min_epi16(_mm512_max_epi16(r, v_lo), v_hi);
        if (trunc)
            r = mitchell_trunc_half_avx512(r);
        _mm512_mask_storeu_epi16((void *)(dst + x), m, r);
    }
}

static SILO_TARGET_AVX2 void mitchell_vrows_avx2(const int16_t *const *restrict rows, const int16_t *restrict w, int n,
                                                 int width, int shift, int lo, int hi, int16_t *restrict dst, int trunc)
{
    __m256i wp[SILO_MITCHELL_MAX_VTAPS / 2];
    const int np = n >> 1;
    for (int k = 0; k < np; k++)
        wp[k] = _mm256_set1_epi32((int32_t)((uint32_t)(uint16_t)w[2 * k] | ((uint32_t)(uint16_t)w[2 * k + 1] << 16)));
    const __m256i v_rnd = _mm256_set1_epi32(trunc ? 0 : (1 << (shift - 1)));
    const __m128i v_sh  = _mm_cvtsi32_si128(shift);
    const __m256i v_lo  = _mm256_set1_epi16((int16_t)lo);
    const __m256i v_hi  = _mm256_set1_epi16((int16_t)hi);

    int x = 0;
    for (; x + 16 <= width; x += 16) {
        __m256i alo = v_rnd, ahi = v_rnd;
        for (int k = 0; k < np; k++) {
            __m256i a = _mm256_loadu_si256((const __m256i *)(rows[2 * k] + x));
            __m256i b = _mm256_loadu_si256((const __m256i *)(rows[2 * k + 1] + x));
            alo = _mm256_add_epi32(alo, _mm256_madd_epi16(_mm256_unpacklo_epi16(a, b), wp[k]));
            ahi = _mm256_add_epi32(ahi, _mm256_madd_epi16(_mm256_unpackhi_epi16(a, b), wp[k]));
        }
        __m256i r = _mm256_packs_epi32(_mm256_sra_epi32(alo, v_sh), _mm256_sra_epi32(ahi, v_sh));
        r = _mm256_min_epi16(_mm256_max_epi16(r, v_lo), v_hi);
        if (trunc) {
            __m256i low = _mm256_and_si256(_mm256_cmpgt_epi16(r, _mm256_set1_epi16(2047)), _mm256_set1_epi16(1));
            low = _mm256_or_si256(low, _mm256_and_si256(_mm256_cmpgt_epi16(r, _mm256_set1_epi16(4095)), _mm256_set1_epi16(2)));
            low = _mm256_or_si256(low, _mm256_and_si256(_mm256_cmpgt_epi16(r, _mm256_set1_epi16(8191)), _mm256_set1_epi16(4)));
            low = _mm256_or_si256(low, _mm256_and_si256(_mm256_cmpgt_epi16(r, _mm256_set1_epi16(16383)), _mm256_set1_epi16(8)));
            r = _mm256_andnot_si256(low, r);
        }
        _mm256_storeu_si256((__m256i *)(dst + x), r);
    }
    if (x < width)
        mitchell_vrows_scalar(rows, w, n, x, width, shift, lo, hi, dst, trunc);
}
#endif

#if defined(SILO_HAVE_NEON_SIMD)
static inline int16x8_t mitchell_trunc_half_neon(int16x8_t r)
{
    int16x8_t low = vandq_s16(vreinterpretq_s16_u16(vcgtq_s16(r, vdupq_n_s16(2047))), vdupq_n_s16(1));
    low = vorrq_s16(low, vandq_s16(vreinterpretq_s16_u16(vcgtq_s16(r, vdupq_n_s16(4095))), vdupq_n_s16(2)));
    low = vorrq_s16(low, vandq_s16(vreinterpretq_s16_u16(vcgtq_s16(r, vdupq_n_s16(8191))), vdupq_n_s16(4)));
    low = vorrq_s16(low, vandq_s16(vreinterpretq_s16_u16(vcgtq_s16(r, vdupq_n_s16(16383))), vdupq_n_s16(8)));
    return vbicq_s16(r, low);
}

/* Mirror-symmetric tap weights (integer-centred phases such as 3:1 and 2:1) let two rows share one
 * multiply. pair16 says the sum of any two input samples fits in int16 (source samples of at most
 * 12 bits, Q12 intermediates); without it the pair sums are widened to 32 bits first, because Q14
 * samples reach 16384 and beyond. */
static void mitchell_vrows_neon(const int16_t *const *restrict rows, const int16_t *restrict w, int n,
                                int width, int shift, int lo, int hi, int16_t *restrict dst, int trunc, int pair16)
{
    const int32x4_t v_rnd = vdupq_n_s32(trunc ? 0 : (1 << (shift - 1)));
    const int32x4_t v_nsh = vdupq_n_s32(-shift);
    const int16x8_t v_lo  = vdupq_n_s16((int16_t)lo);
    const int16x8_t v_hi  = vdupq_n_s16((int16_t)hi);
    int16x4_t wv[SILO_MITCHELL_MAX_VTAPS];
    int sym = 1;
    for (int k = 0; k < n; k++) {
        wv[k] = vdup_n_s16(w[k]);
        if (w[k] != w[n - 1 - k])
            sym = 0;
    }

    int x = 0;
    if (sym && !pair16) {
        const int h = n >> 1;
        for (; x + 16 <= width; x += 16) {
            int32x4_t a0 = v_rnd, a1 = v_rnd, a2 = v_rnd, a3 = v_rnd;
            for (int k = 0; k < h; k++) {
                const int32x4_t wk = vdupq_n_s32(w[k]);
                const int16x8_t p0 = vld1q_s16(rows[k] + x),     q0 = vld1q_s16(rows[n - 1 - k] + x);
                const int16x8_t p1 = vld1q_s16(rows[k] + x + 8), q1 = vld1q_s16(rows[n - 1 - k] + x + 8);
                a0 = vmlaq_s32(a0, vaddl_s16(vget_low_s16(p0), vget_low_s16(q0)), wk);
                a1 = vmlaq_s32(a1, vaddl_high_s16(p0, q0), wk);
                a2 = vmlaq_s32(a2, vaddl_s16(vget_low_s16(p1), vget_low_s16(q1)), wk);
                a3 = vmlaq_s32(a3, vaddl_high_s16(p1, q1), wk);
            }
            int16x8_t r0 = vcombine_s16(vqmovn_s32(vshlq_s32(a0, v_nsh)), vqmovn_s32(vshlq_s32(a1, v_nsh)));
            int16x8_t r1 = vcombine_s16(vqmovn_s32(vshlq_s32(a2, v_nsh)), vqmovn_s32(vshlq_s32(a3, v_nsh)));
            r0 = vminq_s16(vmaxq_s16(r0, v_lo), v_hi);
            r1 = vminq_s16(vmaxq_s16(r1, v_lo), v_hi);
            if (trunc) {
                r0 = mitchell_trunc_half_neon(r0);
                r1 = mitchell_trunc_half_neon(r1);
            }
            vst1q_s16(dst + x,     r0);
            vst1q_s16(dst + x + 8, r1);
        }
    } else if (sym) {
        const int h = n >> 1;
        for (; x + 16 <= width; x += 16) {
            int32x4_t a0 = v_rnd, a1 = v_rnd, a2 = v_rnd, a3 = v_rnd;
            for (int k = 0; k < h; k++) {
                const int16x8_t s0 = vaddq_s16(vld1q_s16(rows[k] + x),     vld1q_s16(rows[n - 1 - k] + x));
                const int16x8_t s1 = vaddq_s16(vld1q_s16(rows[k] + x + 8), vld1q_s16(rows[n - 1 - k] + x + 8));
                a0 = vmlal_s16(a0, vget_low_s16(s0),  wv[k]);
                a1 = vmlal_s16(a1, vget_high_s16(s0), wv[k]);
                a2 = vmlal_s16(a2, vget_low_s16(s1),  wv[k]);
                a3 = vmlal_s16(a3, vget_high_s16(s1), wv[k]);
            }
            int16x8_t r0 = vcombine_s16(vqmovn_s32(vshlq_s32(a0, v_nsh)), vqmovn_s32(vshlq_s32(a1, v_nsh)));
            int16x8_t r1 = vcombine_s16(vqmovn_s32(vshlq_s32(a2, v_nsh)), vqmovn_s32(vshlq_s32(a3, v_nsh)));
            r0 = vminq_s16(vmaxq_s16(r0, v_lo), v_hi);
            r1 = vminq_s16(vmaxq_s16(r1, v_lo), v_hi);
            if (trunc) {
                r0 = mitchell_trunc_half_neon(r0);
                r1 = mitchell_trunc_half_neon(r1);
            }
            vst1q_s16(dst + x,     r0);
            vst1q_s16(dst + x + 8, r1);
        }
    } else {
        for (; x + 16 <= width; x += 16) {
            int32x4_t a0 = v_rnd, a1 = v_rnd, a2 = v_rnd, a3 = v_rnd;
            for (int k = 0; k < n; k++) {
                const int16x8_t s0 = vld1q_s16(rows[k] + x);
                const int16x8_t s1 = vld1q_s16(rows[k] + x + 8);
                a0 = vmlal_s16(a0, vget_low_s16(s0),  wv[k]);
                a1 = vmlal_s16(a1, vget_high_s16(s0), wv[k]);
                a2 = vmlal_s16(a2, vget_low_s16(s1),  wv[k]);
                a3 = vmlal_s16(a3, vget_high_s16(s1), wv[k]);
            }
            int16x8_t r0 = vcombine_s16(vqmovn_s32(vshlq_s32(a0, v_nsh)), vqmovn_s32(vshlq_s32(a1, v_nsh)));
            int16x8_t r1 = vcombine_s16(vqmovn_s32(vshlq_s32(a2, v_nsh)), vqmovn_s32(vshlq_s32(a3, v_nsh)));
            r0 = vminq_s16(vmaxq_s16(r0, v_lo), v_hi);
            r1 = vminq_s16(vmaxq_s16(r1, v_lo), v_hi);
            if (trunc) {
                r0 = mitchell_trunc_half_neon(r0);
                r1 = mitchell_trunc_half_neon(r1);
            }
            vst1q_s16(dst + x,     r0);
            vst1q_s16(dst + x + 8, r1);
        }
    }
    if (x < width)
        mitchell_vrows_scalar(rows, w, n, x, width, shift, lo, hi, dst, trunc);
}
#endif

/* Vertical Mitchell for output row oy over a plane of int16 samples (source frame or intermediate). */
static inline void mitchell_vplane_row(enum SiloSimdBackend simd, const SiloMitchell1D *restrict p,
                                       const uint8_t *restrict plane, ptrdiff_t linesize,
                                       int width, int oy, int shift, int lo, int hi, int16_t *restrict dst, int trunc)
{
    const int16_t *rows[SILO_MITCHELL_MAX_VTAPS];
    const int mt = p->max_taps;
    const int n  = (p->count[oy] + 1) & ~1;
    const int16_t *w = p->w_q14 + (size_t)oy * (size_t)mt;
    const int *idx   = p->indices + (size_t)oy * (size_t)mt;
    for (int k = 0; k < n; k++)
        rows[k] = (const int16_t *)(plane + (ptrdiff_t)idx[k] * linesize);
#if defined(SILO_HAVE_X86_SIMD)
    if (simd == SILO_SIMD_AVX512) {
        mitchell_vrows_avx512(rows, w, n, width, shift, lo, hi, dst, trunc);
        return;
    }
    if (simd == SILO_SIMD_AVX2) {
        mitchell_vrows_avx2(rows, w, n, width, shift, lo, hi, dst, trunc);
        return;
    }
#elif defined(SILO_HAVE_NEON_SIMD)
    if (simd == SILO_SIMD_NEON) {
        mitchell_vrows_neon(rows, w, n, width, shift, lo, hi, dst, trunc, 1);
        return;
    }
#endif
    mitchell_vrows_scalar(rows, w, n, 0, width, shift, lo, hi, dst, trunc);
}

/* Clamp a signed Q12 row to [0, max_q12] in place (the tone-map LUT stage expects unsigned Q12). */
#if defined(SILO_HAVE_X86_SIMD)
static SILO_TARGET_AVX2 void clamp_q12_row_avx2(int16_t *restrict row, int n, int max_q12)
{
    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_max  = _mm256_set1_epi16((int16_t)max_q12);
    int x = 0;
    for (; x + 16 <= n; x += 16) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(row + x));
        _mm256_storeu_si256((__m256i *)(row + x), _mm256_min_epi16(_mm256_max_epi16(v, v_zero), v_max));
    }
    for (; x < n; x++)
        row[x] = (int16_t)av_clip(row[x], 0, max_q12);
}
#endif

static inline void clamp_q12_row(enum SiloSimdBackend simd, int16_t *restrict row, int n, int max_q12)
{
#if defined(SILO_HAVE_X86_SIMD)
    if (simd == SILO_SIMD_AVX512 || simd == SILO_SIMD_AVX2) {
        clamp_q12_row_avx2(row, n, max_q12);
        return;
    }
#elif defined(SILO_HAVE_NEON_SIMD)
    if (simd == SILO_SIMD_NEON) {
        const int16x8_t v_zero = vdupq_n_s16(0);
        const int16x8_t v_max  = vdupq_n_s16((int16_t)max_q12);
        int x = 0;
        for (; x + 8 <= n; x += 8)
            vst1q_s16(row + x, vminq_s16(vmaxq_s16(vld1q_s16(row + x), v_zero), v_max));
        for (; x < n; x++)
            row[x] = (int16_t)av_clip(row[x], 0, max_q12);
        return;
    }
#endif
    for (int x = 0; x < n; x++)
        row[x] = (int16_t)av_clip(row[x], 0, max_q12);
}

/* ---- Horizontal Mitchell with output clamp; AVX-512 uses the 16-output permute kernel ---- */

static inline void mitchell_h_range_clamped_scalar(const SiloMitchell1D *restrict p,
                                                   const int16_t *restrict src, int16_t *restrict dst,
                                                   int o_start, int o_end,
                                                   int shift, int round, int lo, int hi)
{
    const int mt = p->max_taps;
    for (int o = o_start; o < o_end; o++) {
        const int16_t *w = p->w_q14 + (size_t)o * (size_t)mt;
        const int *idx   = p->indices + (size_t)o * (size_t)mt;
        int cnt = p->count[o];
        int32_t acc = round;
        for (int k = 0; k < cnt; k++)
            acc += (int32_t)src[idx[k]] * (int32_t)w[k];
        dst[o] = (int16_t)av_clip(acc >> shift, lo, hi);
    }
}

#if defined(SILO_HAVE_X86_SIMD)
static SILO_TARGET_AVX512 void mitchell_h_blocks_avx512(const SiloMitchell1D *restrict p,
                                                        const int16_t *restrict src, int16_t *restrict dst,
                                                        int shift, int round, int lo, int hi)
{
    const __m512i v_rnd = _mm512_set1_epi32(round);
    const __m128i v_sh  = _mm_cvtsi32_si128(shift);
    const __m512i v_lo  = _mm512_set1_epi32(lo);
    const __m512i v_hi  = _mm512_set1_epi32(hi);
    const __m512i v_two = _mm512_set1_epi16(2);
    const int pairs = p->blk_pairs;
    int b = 0;

    if (p->blk_uniform) {
        /* Every regular block uses the same indices and weights: keep them in registers. */
        __m512i ix[8], wv[8];
        __m512i idx = _mm512_loadu_si512((const void *)p->blk_idx);
        for (int j = 0; j < pairs; j++) {
            ix[j] = idx;
            wv[j] = _mm512_loadu_si512((const void *)(p->blk_w + (size_t)j * 32));
            idx = _mm512_add_epi16(idx, v_two);
        }
        const int16_t *sp = src + p->blk_base[0];
        const ptrdiff_t step = (p->blk_reg > 1) ? (p->blk_base[1] - p->blk_base[0]) : 0;
        int16_t *out = dst + p->blk_o[0];
        for (; b < p->blk_reg; b++) {
            const __m512i a = _mm512_loadu_si512((const void *)sp);
            const __m512i c = _mm512_loadu_si512((const void *)(sp + 32));
            __m512i acc = v_rnd;
            for (int j = 0; j < pairs; j++)
                acc = _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_permutex2var_epi16(a, ix[j], c), wv[j]));
            acc = _mm512_sra_epi32(acc, v_sh);
            acc = _mm512_min_epi32(_mm512_max_epi32(acc, v_lo), v_hi);
            _mm256_storeu_si256((__m256i *)out, _mm512_cvtepi32_epi16(acc));
            sp  += step;
            out += 16;
        }
    }
    for (; b < p->blk_n; b++) {
        const int16_t *sp = src + p->blk_base[b];
        const int16_t *w  = p->blk_w + (size_t)b * (size_t)pairs * 32;
        const __m512i a = _mm512_loadu_si512((const void *)sp);
        const __m512i c = _mm512_loadu_si512((const void *)(sp + 32));
        __m512i idx = _mm512_loadu_si512((const void *)(p->blk_idx + (size_t)b * 32));
        __m512i acc = v_rnd;
        for (int j = 0; j < pairs; j++) {
            acc = _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_permutex2var_epi16(a, idx, c),
                                                          _mm512_loadu_si512((const void *)(w + (size_t)j * 32))));
            idx = _mm512_add_epi16(idx, v_two);
        }
        acc = _mm512_sra_epi32(acc, v_sh);
        acc = _mm512_min_epi32(_mm512_max_epi32(acc, v_lo), v_hi);
        _mm256_storeu_si256((__m256i *)(dst + p->blk_o[b]), _mm512_cvtepi32_epi16(acc));
    }
}
#endif

/* ---- Phase-split horizontal Mitchell (AVX2 / NEON) ----
 * When p source samples advance per q outputs (3:1, 2:1, 3:2, 1:1 ...), the row is deinterleaved
 * into p phase rows. Each output phase is then a fixed-weight sum of shifted phase rows, i.e. the
 * same shape as the vertical filter, so it runs through the pairwise multiply-add row kernel. */

static inline void mitchell_vrows_dispatch(enum SiloSimdBackend simd,
                                           const int16_t *const *restrict rows, const int16_t *restrict w, int n,
                                           int width, int shift, int lo, int hi, int16_t *restrict dst)
{
#if defined(SILO_HAVE_X86_SIMD)
    if (simd == SILO_SIMD_AVX512) {
        mitchell_vrows_avx512(rows, w, n, width, shift, lo, hi, dst, 0);
        return;
    }
    if (simd == SILO_SIMD_AVX2) {
        mitchell_vrows_avx2(rows, w, n, width, shift, lo, hi, dst, 0);
        return;
    }
#elif defined(SILO_HAVE_NEON_SIMD)
    if (simd == SILO_SIMD_NEON) {
        mitchell_vrows_neon(rows, w, n, width, shift, lo, hi, dst, 0, 0);
        return;
    }
#endif
    mitchell_vrows_scalar(rows, w, n, 0, width, shift, lo, hi, dst, 0);
}

#if defined(SILO_HAVE_X86_SIMD)
/* pshufb masks: k_deint3[r][v] selects, from source vector v (8 words), the words that land in phase row r */
static const uint8_t k_deint3[3][3][16] = {
    {
        { 0x00, 0x01, 0x06, 0x07, 0x0c, 0x0d, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80 },
        { 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x02, 0x03, 0x08, 0x09, 0x0e, 0x0f, 0x80, 0x80, 0x80, 0x80 },
        { 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x04, 0x05, 0x0a, 0x0b },
    },
    {
        { 0x02, 0x03, 0x08, 0x09, 0x0e, 0x0f, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80 },
        { 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x04, 0x05, 0x0a, 0x0b, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80 },
        { 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x00, 0x01, 0x06, 0x07, 0x0c, 0x0d },
    },
    {
        { 0x04, 0x05, 0x0a, 0x0b, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80 },
        { 0x80, 0x80, 0x80, 0x80, 0x00, 0x01, 0x06, 0x07, 0x0c, 0x0d, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80 },
        { 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x02, 0x03, 0x08, 0x09, 0x0e, 0x0f },
    },
};
static SILO_TARGET_AVX2 int deinterleave_avx2(const int16_t *restrict src, int avail, int p, int n,
                                              int16_t *const *restrict rows)
{
    int i = 0;
    if (p == 2) {
        const __m256i m_even = _mm256_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1,
                                                0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1);
        const __m256i m_odd  = _mm256_setr_epi8(2, 3, 6, 7, 10, 11, 14, 15, -1, -1, -1, -1, -1, -1, -1, -1,
                                                2, 3, 6, 7, 10, 11, 14, 15, -1, -1, -1, -1, -1, -1, -1, -1);
        for (; i + 8 <= n && 2 * i + 16 <= avail; i += 8) {
            const __m256i v = _mm256_loadu_si256((const __m256i *)(src + 2 * i));
            const __m256i e = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(v, m_even), 0x08);
            const __m256i o = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(v, m_odd), 0x08);
            _mm_storeu_si128((__m128i *)(rows[0] + i), _mm256_castsi256_si128(e));
            _mm_storeu_si128((__m128i *)(rows[1] + i), _mm256_castsi256_si128(o));
        }
    } else if (p == 3) {
        __m256i m[3][3];
        for (int r = 0; r < 3; r++)
            for (int v = 0; v < 3; v++)
                m[r][v] = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)k_deint3[r][v]));
        for (; i + 16 <= n && 3 * i + 48 <= avail; i += 16) {
            const int16_t *s = src + 3 * i;
            const __m256i v0 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(s +  0))),
                                                       _mm_loadu_si128((const __m128i *)(s + 24)), 1);
            const __m256i v1 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(s +  8))),
                                                       _mm_loadu_si128((const __m128i *)(s + 32)), 1);
            const __m256i v2 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(s + 16))),
                                                       _mm_loadu_si128((const __m128i *)(s + 40)), 1);
            for (int r = 0; r < 3; r++) {
                const __m256i o = _mm256_or_si256(_mm256_or_si256(_mm256_shuffle_epi8(v0, m[r][0]),
                                                                  _mm256_shuffle_epi8(v1, m[r][1])),
                                                  _mm256_shuffle_epi8(v2, m[r][2]));
                _mm256_storeu_si256((__m256i *)(rows[r] + i), o);
            }
        }
    }
    return i;
}
#endif

#if defined(SILO_HAVE_NEON_SIMD)
static int deinterleave_neon(const int16_t *restrict src, int avail, int p, int n,
                             int16_t *const *restrict rows)
{
    int i = 0;
    if (p == 2) {
        for (; i + 8 <= n && 2 * i + 16 <= avail; i += 8) {
            const int16x8x2_t v = vld2q_s16(src + 2 * i);
            vst1q_s16(rows[0] + i, v.val[0]);
            vst1q_s16(rows[1] + i, v.val[1]);
        }
    } else if (p == 3) {
        for (; i + 8 <= n && 3 * i + 24 <= avail; i += 8) {
            const int16x8x3_t v = vld3q_s16(src + 3 * i);
            vst1q_s16(rows[0] + i, v.val[0]);
            vst1q_s16(rows[1] + i, v.val[1]);
            vst1q_s16(rows[2] + i, v.val[2]);
        }
    } else if (p == 4) {
        for (; i + 8 <= n && 4 * i + 32 <= avail; i += 8) {
            const int16x8x4_t v = vld4q_s16(src + 4 * i);
            vst1q_s16(rows[0] + i, v.val[0]);
            vst1q_s16(rows[1] + i, v.val[1]);
            vst1q_s16(rows[2] + i, v.val[2]);
            vst1q_s16(rows[3] + i, v.val[3]);
        }
    }
    return i;
}
#endif

/* rows[r][i] = src[p * i + r] for i < n; samples past `avail` read as 0 (only zero-weight taps reach them). */
static inline void deinterleave_rows(enum SiloSimdBackend simd, const int16_t *restrict src, int avail,
                                     int p, int n, int16_t *const *restrict rows)
{
    int i = 0;
#if defined(SILO_HAVE_X86_SIMD)
    if (simd == SILO_SIMD_AVX512 || simd == SILO_SIMD_AVX2)
        i = deinterleave_avx2(src, avail, p, n, rows);
#elif defined(SILO_HAVE_NEON_SIMD)
    if (simd == SILO_SIMD_NEON)
        i = deinterleave_neon(src, avail, p, n, rows);
#endif
    for (; i < n; i++)
        for (int r = 0; r < p; r++) {
            const int x = p * i + r;
            rows[r][i] = (x < avail) ? src[x] : 0;
        }
}

#if defined(SILO_HAVE_X86_SIMD)
static SILO_TARGET_AVX2 int interleave2_avx2(const int16_t *restrict a, const int16_t *restrict b, int nb, int16_t *restrict dst)
{
    int i = 0;
    for (; i + 16 <= nb; i += 16) {
        const __m256i va = _mm256_loadu_si256((const __m256i *)(a + i));
        const __m256i vb = _mm256_loadu_si256((const __m256i *)(b + i));
        const __m256i lo = _mm256_unpacklo_epi16(va, vb);
        const __m256i hi = _mm256_unpackhi_epi16(va, vb);
        _mm256_storeu_si256((__m256i *)(dst + 2 * i),      _mm256_permute2x128_si256(lo, hi, 0x20));
        _mm256_storeu_si256((__m256i *)(dst + 2 * i + 16), _mm256_permute2x128_si256(lo, hi, 0x31));
    }
    return i;
}
#endif

static inline void interleave2_rows(enum SiloSimdBackend simd, const int16_t *restrict a, const int16_t *restrict b,
                                    int na, int nb, int16_t *restrict dst)
{
    int i = 0;
#if defined(SILO_HAVE_X86_SIMD)
    if (simd == SILO_SIMD_AVX512 || simd == SILO_SIMD_AVX2)
        i = interleave2_avx2(a, b, nb, dst);
#endif
#if defined(SILO_HAVE_NEON_SIMD)
    if (simd == SILO_SIMD_NEON) {
        for (; i + 8 <= nb; i += 8) {
            int16x8x2_t v;
            v.val[0] = vld1q_s16(a + i);
            v.val[1] = vld1q_s16(b + i);
            vst2q_s16(dst + 2 * i, v);
        }
    }
#else
    (void)simd;
#endif
    for (; i < nb; i++) {
        dst[2 * i + 0] = a[i];
        dst[2 * i + 1] = b[i];
    }
    if (na > nb)
        dst[2 * nb] = a[nb];
}

/* scratch must hold ps_p * ps_stride + 2 * ps_stride int16 samples. */
static inline void mitchell_h_row_phase(enum SiloSimdBackend simd, const SiloMitchell1D *restrict p,
                                        const int16_t *restrict src, int16_t *restrict dst,
                                        int shift, int round, int lo, int hi, int16_t *restrict scratch)
{
    int16_t *prow[4];
    const int16_t *rows[16];
    const int pp = p->ps_p, T = p->ps_taps;

    if (pp == 1) {
        prow[0] = (int16_t *)(src + p->ps_base);
    } else {
        for (int r = 0; r < pp; r++)
            prow[r] = scratch + (size_t)r * (size_t)p->ps_stride;
        deinterleave_rows(simd, src + p->ps_base, p->in_len - p->ps_base, pp, p->ps_n, prow);
    }

    mitchell_h_range_clamped_scalar(p, src, dst, 0, p->ps_o0, shift, round, lo, hi);
    if (p->ps_q == 1) {
        for (int k = 0; k < T; k++)
            rows[k] = prow[p->ps_rsel[0][k]] + p->ps_roff[0][k];
        mitchell_vrows_dispatch(simd, rows, p->ps_w[0], T, p->ps_m[0], shift, lo, hi, dst + p->ps_o0);
    } else {
        int16_t *t0 = scratch + (size_t)pp * (size_t)p->ps_stride;
        int16_t *t1 = t0 + p->ps_stride;
        for (int k = 0; k < T; k++)
            rows[k] = prow[p->ps_rsel[0][k]] + p->ps_roff[0][k];
        mitchell_vrows_dispatch(simd, rows, p->ps_w[0], T, p->ps_m[0], shift, lo, hi, t0);
        for (int k = 0; k < T; k++)
            rows[k] = prow[p->ps_rsel[1][k]] + p->ps_roff[1][k];
        mitchell_vrows_dispatch(simd, rows, p->ps_w[1], T, p->ps_m[1], shift, lo, hi, t1);
        interleave2_rows(simd, t0, t1, p->ps_m[0], p->ps_m[1], dst + p->ps_o0);
    }
    mitchell_h_range_clamped_scalar(p, src, dst, p->ps_o0 + p->ps_m[0] + p->ps_m[1], p->out_len, shift, round, lo, hi);
}

/* max_q12 < 0 leaves the result as signed 16-bit (saturated); otherwise it is clamped to [0, max_q12]. */
static inline void mitchell_h_row_clamped(enum SiloSimdBackend simd, const SiloMitchell1D *restrict p,
                                          const int16_t *restrict src, int16_t *restrict dst,
                                          int shift, int round, int max_q12, int16_t *restrict scratch)
{
    const int lo = (max_q12 < 0) ? -32768 : 0;
    const int hi = (max_q12 < 0) ?  32767 : max_q12;
#if defined(SILO_HAVE_X86_SIMD)
    if (simd == SILO_SIMD_AVX512 && p->blk_n > 0) {
        mitchell_h_range_clamped_scalar(p, src, dst, 0, p->blk_o[0], shift, round, lo, hi);
        mitchell_h_blocks_avx512(p, src, dst, shift, round, lo, hi);
        mitchell_h_range_clamped_scalar(p, src, dst, p->blk_end, p->out_len, shift, round, lo, hi);
        return;
    }
#endif
    if (p->ps_p && scratch && simd != SILO_SIMD_SCALAR && round == (1 << (shift - 1))) {
        mitchell_h_row_phase(simd, p, src, dst, shift, round, lo, hi, scratch);
        return;
    }
    mitchell_h_row_dispatch(simd, p, src, dst, shift, round);
    if (max_q12 >= 0)
        clamp_q12_row(simd, dst, p->out_len, max_q12);
}

/* ---- SIMD 4:4:4 Tetrahedral 3D LUT row evaluation (Q12 -> dst_y u8 + tm_u/tm_v Q7) ---- */

static inline void eval_444_row_scalar(const RowParams *restrict p,
                                       const uint16_t *restrict ry,
                                       const uint16_t *restrict ru,
                                       const uint16_t *restrict rv,
                                       uint8_t *restrict dst_y,
                                       int16_t *restrict tm_u,
                                       int16_t *restrict tm_v,
                                       int ox_start, int width, int oy)
{
    const int y_idx = oy & 3;
    for (int ox = ox_start; ox < width; ox++) {
        int out_y, out_u, out_v;
        eval_tetra_scalar(p->lut64, p->sy, p->scr, p->map,
                          ry[ox], ru[ox], rv[ox], &out_y, &out_u, &out_v);
        int dy = p->dither ? k_bayer4x4_q7[y_idx][ox & 3] : 64;
        dst_y[ox] = (uint8_t)av_clip_uint8((out_y + dy) >> 7);
        tm_u[ox]  = (int16_t)out_u;
        tm_v[ox]  = (int16_t)out_v;
    }
}

#if defined(SILO_HAVE_X86_SIMD)
static SILO_TARGET_AVX512 void eval_444_row_avx512(const RowParams *restrict p,
                                                   const uint16_t *restrict ry,
                                                   const uint16_t *restrict ru,
                                                   const uint16_t *restrict rv,
                                                   uint8_t *restrict dst_y,
                                                   int16_t *restrict tm_u,
                                                   int16_t *restrict tm_v,
                                                   int width, int oy)
{
    const uint64_t *restrict lut64     = (const uint64_t *)p->lut64;
    const uint64_t *restrict lut64_all = lut64 + (size_t)(p->sy + p->scr + 1);
    const int shift_bits = (int)p->map[0].shift_u16;

    const __m512i y_k16   = _mm512_set1_epi16((short)p->map[0].k_u16);
    const __m512i y_off16 = _mm512_set1_epi16((short)p->map[0].neg_off16);
    const __m512i y_max16 = _mm512_set1_epi16((short)p->map[0].max_q9);
    const __m512i u_k16   = _mm512_set1_epi16((short)p->map[1].k_u16);
    const __m512i u_off16 = _mm512_set1_epi16((short)p->map[1].neg_off16);
    const __m512i u_max16 = _mm512_set1_epi16((short)p->map[1].max_q9);
    const __m512i v_k16   = _mm512_set1_epi16((short)p->map[2].k_u16);
    const __m512i v_off16 = _mm512_set1_epi16((short)p->map[2].neg_off16);
    const __m512i v_max16 = _mm512_set1_epi16((short)p->map[2].max_q9);

    const __m512i mask_1ff    = _mm512_set1_epi16(0x01FF);
    const __m512i bc0         = _mm512_load_si512((const __m512i *)k_avx512_bcast0);
    const __m512i bc1         = _mm512_load_si512((const __m512i *)k_avx512_bcast1);
    const __m512i bc2         = _mm512_load_si512((const __m512i *)k_avx512_bcast2);
    const __m512i bc3         = _mm512_load_si512((const __m512i *)k_avx512_bcast3);
    const __m512i v_sy32      = _mm512_set1_epi32(p->sy);
    const __m512i v_scr32     = _mm512_set1_epi32(p->scr);
    const __m512i v_scb32     = _mm512_set1_epi32(1);
    const __m512i v_sy_scb32  = _mm512_set1_epi32(p->sy + 1);
    const __m512i v_sy_scr32  = _mm512_set1_epi32(p->sy + p->scr);
    const __m512i v_scb_scr32 = _mm512_set1_epi32(1 + p->scr);

    const __m512i perm_y_ch = _mm512_load_si512((const __m512i *)k_avx512_perm_y16);
    const __m512i perm_u_ch = _mm512_load_si512((const __m512i *)k_avx512_perm_u16);
    const __m512i perm_v_ch = _mm512_load_si512((const __m512i *)k_avx512_perm_v16);

    __m256i dither_y = _mm256_set1_epi16(64);
    if (p->dither) {
        const int16_t *b = k_bayer4x4_q7[oy & 3];
        dither_y = _mm256_setr_epi16(
            b[0],b[1],b[2],b[3], b[0],b[1],b[2],b[3],
            b[0],b[1],b[2],b[3], b[0],b[1],b[2],b[3]);
    }

    int ox = 0;
    for (; ox + 32 <= width; ox += 32) {
        __m512i sy = avx512_map32_q9(_mm512_loadu_si512((const __m512i *)(ry + ox)), shift_bits, y_k16, y_off16, y_max16);
        __m512i su = avx512_map32_q9(_mm512_loadu_si512((const __m512i *)(ru + ox)), shift_bits, u_k16, u_off16, u_max16);
        __m512i sv = avx512_map32_q9(_mm512_loadu_si512((const __m512i *)(rv + ox)), shift_bits, v_k16, v_off16, v_max16);

        __m512i iy  = _mm512_srli_epi16(sy, 9);
        __m512i icb = _mm512_srli_epi16(su, 9);
        __m512i icr = _mm512_srli_epi16(sv, 9);

        __m512i fy  = _mm512_slli_epi16(_mm512_and_si512(sy, mask_1ff), 6);
        __m512i fcb = _mm512_slli_epi16(_mm512_and_si512(su, mask_1ff), 6);
        __m512i fcr = _mm512_slli_epi16(_mm512_and_si512(sv, mask_1ff), 6);

        __mmask32 k_yb = _mm512_cmpge_epi16_mask(fy, fcb);
        __mmask32 k_bc = _mm512_cmpge_epi16_mask(fcb, fcr);
        __mmask32 k_yc = _mm512_cmpge_epi16_mask(fy, fcr);
        __mmask32 k_ymax = k_yb & k_yc;
        __mmask32 k_bmax = (~k_yb) & k_bc;
        __mmask32 k_ymin = (~k_yb) & (~k_yc);
        __mmask32 k_bmin = k_yb & (~k_bc);

        __m512i tmax = _mm512_max_epi16(fy, fcb);
        __m512i tmin = _mm512_min_epi16(fy, fcb);
        __m512i f1 = _mm512_max_epi16(tmax, fcr);
        __m512i f3 = _mm512_min_epi16(tmin, fcr);
        __m512i f2 = _mm512_min_epi16(tmax, _mm512_max_epi16(tmin, fcr));

        uint32_t b0[32] __attribute__((aligned(64)));
        uint32_t b1[32] __attribute__((aligned(64)));
        uint32_t b2[32] __attribute__((aligned(64)));

        /* Lower 16 pixels */
        {
            __m512i iy32  = _mm512_cvtepu16_epi32(_mm512_castsi512_si256(iy));
            __m512i icb32 = _mm512_cvtepu16_epi32(_mm512_castsi512_si256(icb));
            __m512i icr32 = _mm512_cvtepu16_epi32(_mm512_castsi512_si256(icr));
            __m512i base  = _mm512_add_epi32(_mm512_mullo_epi32(iy32, v_sy32),
                                             _mm512_add_epi32(_mm512_mullo_epi32(icr32, v_scr32), icb32));
            __m512i d1  = _mm512_mask_mov_epi32(_mm512_mask_mov_epi32(v_scr32, (__mmask16)k_bmax, v_scb32),
                                                (__mmask16)k_ymax, v_sy32);
            __m512i d12 = _mm512_mask_mov_epi32(_mm512_mask_mov_epi32(v_sy_scb32, (__mmask16)k_bmin, v_sy_scr32),
                                                (__mmask16)k_ymin, v_scb_scr32);
            _mm512_store_si512((__m512i *)(b0 + 0), base);
            _mm512_store_si512((__m512i *)(b1 + 0), _mm512_add_epi32(base, d1));
            _mm512_store_si512((__m512i *)(b2 + 0), _mm512_add_epi32(base, d12));
        }
        /* Upper 16 pixels */
        {
            __m512i iy32  = _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(iy, 1));
            __m512i icb32 = _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(icb, 1));
            __m512i icr32 = _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(icr, 1));
            __m512i base  = _mm512_add_epi32(_mm512_mullo_epi32(iy32, v_sy32),
                                             _mm512_add_epi32(_mm512_mullo_epi32(icr32, v_scr32), icb32));
            __m512i d1  = _mm512_mask_mov_epi32(_mm512_mask_mov_epi32(v_scr32, (__mmask16)(k_bmax >> 16), v_scb32),
                                                (__mmask16)(k_ymax >> 16), v_sy32);
            __m512i d12 = _mm512_mask_mov_epi32(_mm512_mask_mov_epi32(v_sy_scb32, (__mmask16)(k_bmin >> 16), v_sy_scr32),
                                                (__mmask16)(k_ymin >> 16), v_scb_scr32);
            _mm512_store_si512((__m512i *)(b0 + 16), base);
            _mm512_store_si512((__m512i *)(b1 + 16), _mm512_add_epi32(base, d1));
            _mm512_store_si512((__m512i *)(b2 + 16), _mm512_add_epi32(base, d12));
        }

        __m512i r0 = avx512_interp8_u32(lut64, lut64_all, b0 +  0, b1 +  0, b2 +  0, f1, f2, f3, bc0);
        __m512i r1 = avx512_interp8_u32(lut64, lut64_all, b0 +  8, b1 +  8, b2 +  8, f1, f2, f3, bc1);
        __m512i r2 = avx512_interp8_u32(lut64, lut64_all, b0 + 16, b1 + 16, b2 + 16, f1, f2, f3, bc2);
        __m512i r3 = avx512_interp8_u32(lut64, lut64_all, b0 + 24, b1 + 24, b2 + 24, f1, f2, f3, bc3);

        __m256i y_lo = _mm512_castsi512_si256(_mm512_permutex2var_epi16(r0, perm_y_ch, r1));
        __m256i y_hi = _mm512_castsi512_si256(_mm512_permutex2var_epi16(r2, perm_y_ch, r3));
        y_lo = _mm256_srli_epi16(_mm256_add_epi16(y_lo, dither_y), 7);
        y_hi = _mm256_srli_epi16(_mm256_add_epi16(y_hi, dither_y), 7);
        __m256i y8 = _mm256_permute4x64_epi64(_mm256_packus_epi16(y_lo, y_hi), 0xD8);
        _mm256_storeu_si256((__m256i *)(dst_y + ox), y8);

        _mm256_storeu_si256((__m256i *)(tm_u + ox),      _mm512_castsi512_si256(_mm512_permutex2var_epi16(r0, perm_u_ch, r1)));
        _mm256_storeu_si256((__m256i *)(tm_u + ox + 16), _mm512_castsi512_si256(_mm512_permutex2var_epi16(r2, perm_u_ch, r3)));
        _mm256_storeu_si256((__m256i *)(tm_v + ox),      _mm512_castsi512_si256(_mm512_permutex2var_epi16(r0, perm_v_ch, r1)));
        _mm256_storeu_si256((__m256i *)(tm_v + ox + 16), _mm512_castsi512_si256(_mm512_permutex2var_epi16(r2, perm_v_ch, r3)));
    }

    if (ox < width)
        eval_444_row_scalar(p, ry, ru, rv, dst_y, tm_u, tm_v, ox, width, oy);
}

static SILO_TARGET_AVX2 void eval_444_row_avx2(const RowParams *restrict p,
                                               const uint16_t *restrict ry,
                                               const uint16_t *restrict ru,
                                               const uint16_t *restrict rv,
                                               uint8_t *restrict dst_y,
                                               int16_t *restrict tm_u,
                                               int16_t *restrict tm_v,
                                               int width, int oy)
{
    const uint64_t *restrict lut64     = (const uint64_t *)p->lut64;
    const uint64_t *restrict lut64_all = lut64 + (size_t)(p->sy + p->scr + 1);
    const __m256i y_sc = _mm256_set1_epi32(p->map[0].scale_fx);
    const __m256i y_of = _mm256_set1_epi32(p->map[0].offset_fx);
    const __m256i y_mx = _mm256_set1_epi32(p->map[0].max_fx);
    const __m256i u_sc = _mm256_set1_epi32(p->map[1].scale_fx);
    const __m256i u_of = _mm256_set1_epi32(p->map[1].offset_fx);
    const __m256i u_mx = _mm256_set1_epi32(p->map[1].max_fx);
    const __m256i v_sc = _mm256_set1_epi32(p->map[2].scale_fx);
    const __m256i v_of = _mm256_set1_epi32(p->map[2].offset_fx);
    const __m256i v_mx = _mm256_set1_epi32(p->map[2].max_fx);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i mask = _mm256_set1_epi32(0x7FFF);
    const __m256i v_sy = _mm256_set1_epi32(p->sy);
    const __m256i v_scr = _mm256_set1_epi32(p->scr);
    const __m256i v_scb = _mm256_set1_epi32(1);
    const __m256i v_sy_scb = _mm256_set1_epi32(p->sy + 1);
    const __m256i v_sy_scr = _mm256_set1_epi32(p->sy + p->scr);
    const __m256i v_scb_scr = _mm256_set1_epi32(1 + p->scr);
    const __m256i shuf_y = _mm256_setr_epi8(
        0,1, 8,9, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        0,1, 8,9, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
    const __m256i shuf_u = _mm256_setr_epi8(
        2,3, 10,11, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        2,3, 10,11, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
    const __m256i shuf_v = _mm256_setr_epi8(
        4,5, 12,13, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        4,5, 12,13, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);

    __m128i dither_y = _mm_set1_epi16(64);
    if (p->dither) {
        const int16_t *b = k_bayer4x4_q7[oy & 3];
        dither_y = _mm_setr_epi16(b[0],b[1],b[2],b[3], b[0],b[1],b[2],b[3]);
    }

    int ox = 0;
    for (; ox + 8 <= width; ox += 8) {
        __m256i py = _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(ry + ox))), y_sc), y_of), SILO_AXIS_SHIFT);
        __m256i pu = _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(ru + ox))), u_sc), u_of), SILO_AXIS_SHIFT);
        __m256i pv = _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(rv + ox))), v_sc), v_of), SILO_AXIS_SHIFT);
        py = _mm256_min_epi32(_mm256_max_epi32(py, zero), y_mx);
        pu = _mm256_min_epi32(_mm256_max_epi32(pu, zero), u_mx);
        pv = _mm256_min_epi32(_mm256_max_epi32(pv, zero), v_mx);

        __m256i iy  = _mm256_srai_epi32(py, 15);
        __m256i icb = _mm256_srai_epi32(pu, 15);
        __m256i icr = _mm256_srai_epi32(pv, 15);
        __m256i fy  = _mm256_and_si256(py, mask);
        __m256i fcb = _mm256_and_si256(pu, mask);
        __m256i fcr = _mm256_and_si256(pv, mask);

        __m256i base = _mm256_add_epi32(_mm256_mullo_epi32(iy, v_sy),
                                        _mm256_add_epi32(_mm256_mullo_epi32(icr, v_scr), icb));

        __m256i gt_by = _mm256_cmpgt_epi32(fcb, fy);
        __m256i gt_cb = _mm256_cmpgt_epi32(fcr, fcb);
        __m256i gt_cy = _mm256_cmpgt_epi32(fcr, fy);
        __m256i ge_yb = _mm256_xor_si256(gt_by, _mm256_set1_epi32(-1));
        __m256i ge_bc = _mm256_xor_si256(gt_cb, _mm256_set1_epi32(-1));
        __m256i ge_yc = _mm256_xor_si256(gt_cy, _mm256_set1_epi32(-1));

        __m256i ymax = _mm256_and_si256(ge_yb, ge_yc);
        __m256i bmax = _mm256_and_si256(gt_by, ge_bc);
        __m256i ymin = _mm256_and_si256(gt_by, gt_cy);
        __m256i bmin = _mm256_and_si256(ge_yb, gt_cb);

        __m256i d1  = _mm256_blendv_epi8(_mm256_blendv_epi8(v_scr, v_scb, bmax), v_sy, ymax);
        __m256i d12 = _mm256_blendv_epi8(_mm256_blendv_epi8(v_sy_scb, v_sy_scr, bmin), v_scb_scr, ymin);

        __m256i tmax = _mm256_max_epi32(fy, fcb);
        __m256i tmin = _mm256_min_epi32(fy, fcb);
        __m256i f1 = _mm256_max_epi32(tmax, fcr);
        __m256i f3 = _mm256_min_epi32(tmin, fcr);
        __m256i f2 = _mm256_min_epi32(tmax, _mm256_max_epi32(tmin, fcr));

        uint32_t b0[8] __attribute__((aligned(32)));
        uint32_t b1[8] __attribute__((aligned(32)));
        uint32_t b2[8] __attribute__((aligned(32)));
        int32_t af1[8] __attribute__((aligned(32)));
        int32_t af2[8] __attribute__((aligned(32)));
        int32_t af3[8] __attribute__((aligned(32)));
        _mm256_store_si256((__m256i *)b0, base);
        _mm256_store_si256((__m256i *)b1, _mm256_add_epi32(base, d1));
        _mm256_store_si256((__m256i *)b2, _mm256_add_epi32(base, d12));
        _mm256_store_si256((__m256i *)af1, f1);
        _mm256_store_si256((__m256i *)af2, f2);
        _mm256_store_si256((__m256i *)af3, f3);

        __m256i c0a, c3a, c0b, c3b;
        avx2_load4_pair_u32(lut64, lut64_all, b0 + 0, &c0a, &c3a);
        __m256i c1a = avx2_load4_one_u32(lut64, b1 + 0);
        __m256i c2a = avx2_load4_one_u32(lut64, b2 + 0);
        __m256i vf1a = _mm256_setr_epi16(af1[0],af1[0],af1[0],af1[0], af1[1],af1[1],af1[1],af1[1],
                                         af1[2],af1[2],af1[2],af1[2], af1[3],af1[3],af1[3],af1[3]);
        __m256i vf2a = _mm256_setr_epi16(af2[0],af2[0],af2[0],af2[0], af2[1],af2[1],af2[1],af2[1],
                                         af2[2],af2[2],af2[2],af2[2], af2[3],af2[3],af2[3],af2[3]);
        __m256i vf3a = _mm256_setr_epi16(af3[0],af3[0],af3[0],af3[0], af3[1],af3[1],af3[1],af3[1],
                                         af3[2],af3[2],af3[2],af3[2], af3[3],af3[3],af3[3],af3[3]);
        __m256i ra = _mm256_add_epi16(c0a, _mm256_mulhrs_epi16(_mm256_sub_epi16(c1a, c0a), vf1a));
        ra = _mm256_add_epi16(ra, _mm256_mulhrs_epi16(_mm256_sub_epi16(c2a, c1a), vf2a));
        ra = _mm256_add_epi16(ra, _mm256_mulhrs_epi16(_mm256_sub_epi16(c3a, c2a), vf3a));

        avx2_load4_pair_u32(lut64, lut64_all, b0 + 4, &c0b, &c3b);
        __m256i c1b = avx2_load4_one_u32(lut64, b1 + 4);
        __m256i c2b = avx2_load4_one_u32(lut64, b2 + 4);
        __m256i vf1b = _mm256_setr_epi16(af1[4],af1[4],af1[4],af1[4], af1[5],af1[5],af1[5],af1[5],
                                         af1[6],af1[6],af1[6],af1[6], af1[7],af1[7],af1[7],af1[7]);
        __m256i vf2b = _mm256_setr_epi16(af2[4],af2[4],af2[4],af2[4], af2[5],af2[5],af2[5],af2[5],
                                         af2[6],af2[6],af2[6],af2[6], af2[7],af2[7],af2[7],af2[7]);
        __m256i vf3b = _mm256_setr_epi16(af3[4],af3[4],af3[4],af3[4], af3[5],af3[5],af3[5],af3[5],
                                         af3[6],af3[6],af3[6],af3[6], af3[7],af3[7],af3[7],af3[7]);
        __m256i rb = _mm256_add_epi16(c0b, _mm256_mulhrs_epi16(_mm256_sub_epi16(c1b, c0b), vf1b));
        rb = _mm256_add_epi16(rb, _mm256_mulhrs_epi16(_mm256_sub_epi16(c2b, c1b), vf2b));
        rb = _mm256_add_epi16(rb, _mm256_mulhrs_epi16(_mm256_sub_epi16(c3b, c2b), vf3b));

        __m256i ya = _mm256_shuffle_epi8(ra, shuf_y);
        __m256i yb = _mm256_shuffle_epi8(rb, shuf_y);
        __m128i y4a = _mm_unpacklo_epi32(_mm256_castsi256_si128(ya), _mm256_extracti128_si256(ya, 1));
        __m128i y4b = _mm_unpacklo_epi32(_mm256_castsi256_si128(yb), _mm256_extracti128_si256(yb, 1));
        __m128i y8  = _mm_unpacklo_epi64(y4a, y4b);
        y8 = _mm_srli_epi16(_mm_add_epi16(y8, dither_y), 7);
        _mm_storel_epi64((__m128i *)(dst_y + ox), _mm_packus_epi16(y8, y8));

        __m256i ua = _mm256_shuffle_epi8(ra, shuf_u);
        __m256i ub = _mm256_shuffle_epi8(rb, shuf_u);
        __m128i u4a = _mm_unpacklo_epi32(_mm256_castsi256_si128(ua), _mm256_extracti128_si256(ua, 1));
        __m128i u4b = _mm_unpacklo_epi32(_mm256_castsi256_si128(ub), _mm256_extracti128_si256(ub, 1));
        _mm_storeu_si128((__m128i *)(tm_u + ox), _mm_unpacklo_epi64(u4a, u4b));

        __m256i va = _mm256_shuffle_epi8(ra, shuf_v);
        __m256i vb = _mm256_shuffle_epi8(rb, shuf_v);
        __m128i v4a = _mm_unpacklo_epi32(_mm256_castsi256_si128(va), _mm256_extracti128_si256(va, 1));
        __m128i v4b = _mm_unpacklo_epi32(_mm256_castsi256_si128(vb), _mm256_extracti128_si256(vb, 1));
        _mm_storeu_si128((__m128i *)(tm_v + ox), _mm_unpacklo_epi64(v4a, v4b));
    }

    if (ox < width)
        eval_444_row_scalar(p, ry, ru, rv, dst_y, tm_u, tm_v, ox, width, oy);
}
#endif

#if defined(SILO_HAVE_NEON_SIMD)
static void eval_444_row_neon(const RowParams *restrict p,
                              const uint16_t *restrict ry,
                              const uint16_t *restrict ru,
                              const uint16_t *restrict rv,
                              uint8_t *restrict dst_y,
                              int16_t *restrict tm_u,
                              int16_t *restrict tm_v,
                              int width, int oy)
{
    const int32x4_t y_sc = vdupq_n_s32(p->map[0].scale_fx);
    const int32x4_t y_of = vdupq_n_s32(p->map[0].offset_fx);
    const int32x4_t y_mx = vdupq_n_s32(p->map[0].max_fx);
    const int32x4_t u_sc = vdupq_n_s32(p->map[1].scale_fx);
    const int32x4_t u_of = vdupq_n_s32(p->map[1].offset_fx);
    const int32x4_t u_mx = vdupq_n_s32(p->map[1].max_fx);
    const int32x4_t v_sc = vdupq_n_s32(p->map[2].scale_fx);
    const int32x4_t v_of = vdupq_n_s32(p->map[2].offset_fx);
    const int32x4_t v_mx = vdupq_n_s32(p->map[2].max_fx);
    const int32x4_t mask = vdupq_n_s32(0x7FFF);
    const int32x4_t v_scr = vdupq_n_s32(p->scr);
    const int y_idx = oy & 3;

    int ox = 0;
    for (; ox + 4 <= width; ox += 4) {
        int32x4_t py = neon_map_axis_4(vld1_u16(ry + ox), y_sc, y_of, y_mx);
        int32x4_t pu = neon_map_axis_4(vld1_u16(ru + ox), u_sc, u_of, u_mx);
        int32x4_t pv = neon_map_axis_4(vld1_u16(rv + ox), v_sc, v_of, v_mx);
        int32x4_t cb = vmlaq_s32(vshrq_n_s32(pu, 15), vshrq_n_s32(pv, 15), v_scr);
        int16x8_t r01, r23;
        neon_eval_4(p->lut64, py, cb, vandq_s32(pu, mask), vandq_s32(pv, mask), p->sy, p->scr, &r01, &r23);
        int16_t a[8], b[8];
        vst1q_s16(a, r01);
        vst1q_s16(b, r23);
        int d0 = p->dither ? k_bayer4x4_q7[y_idx][(ox + 0) & 3] : 64;
        int d1 = p->dither ? k_bayer4x4_q7[y_idx][(ox + 1) & 3] : 64;
        int d2 = p->dither ? k_bayer4x4_q7[y_idx][(ox + 2) & 3] : 64;
        int d3 = p->dither ? k_bayer4x4_q7[y_idx][(ox + 3) & 3] : 64;
        dst_y[ox + 0] = (uint8_t)av_clip_uint8((a[0] + d0) >> 7);
        dst_y[ox + 1] = (uint8_t)av_clip_uint8((a[4] + d1) >> 7);
        dst_y[ox + 2] = (uint8_t)av_clip_uint8((b[0] + d2) >> 7);
        dst_y[ox + 3] = (uint8_t)av_clip_uint8((b[4] + d3) >> 7);
        tm_u[ox + 0] = a[1]; tm_u[ox + 1] = a[5]; tm_u[ox + 2] = b[1]; tm_u[ox + 3] = b[5];
        tm_v[ox + 0] = a[2]; tm_v[ox + 1] = a[6]; tm_v[ox + 2] = b[2]; tm_v[ox + 3] = b[6];
    }

    if (ox < width)
        eval_444_row_scalar(p, ry, ru, rv, dst_y, tm_u, tm_v, ox, width, oy);
}
#endif

static inline void eval_444_row_dispatch(enum SiloSimdBackend simd,
                                         const RowParams *restrict p,
                                         const uint16_t *restrict ry,
                                         const uint16_t *restrict ru,
                                         const uint16_t *restrict rv,
                                         uint8_t *restrict dst_y,
                                         int16_t *restrict tm_u,
                                         int16_t *restrict tm_v,
                                         int width, int oy)
{
#if defined(SILO_HAVE_X86_SIMD)
    if (simd == SILO_SIMD_AVX512 &&
        p->map[0].k_u16 < 65535 && p->map[1].k_u16 < 65535 && p->map[2].k_u16 < 65535) {
        eval_444_row_avx512(p, ry, ru, rv, dst_y, tm_u, tm_v, width, oy);
        return;
    }
    if (simd == SILO_SIMD_AVX512 || simd == SILO_SIMD_AVX2) {
        eval_444_row_avx2(p, ry, ru, rv, dst_y, tm_u, tm_v, width, oy);
        return;
    }
#elif defined(SILO_HAVE_NEON_SIMD)
    if (simd == SILO_SIMD_NEON) {
        eval_444_row_neon(p, ry, ru, rv, dst_y, tm_u, tm_v, width, oy);
        return;
    }
#endif
    eval_444_row_scalar(p, ry, ru, rv, dst_y, tm_u, tm_v, 0, width, oy);
}

/* ---- SIMD 4:4:4 Tetrahedral 3D LUT -> 3x int16_t Q12 [0..4095] (for DV P5 PQ-RGB) ---- */

static inline void eval_444_q12_row_scalar(const RowParams *restrict p,
                                           const uint16_t *restrict ry,
                                           const uint16_t *restrict ru,
                                           const uint16_t *restrict rv,
                                           int16_t *restrict dr,
                                           int16_t *restrict dg,
                                           int16_t *restrict db,
                                           int ox_start, int width)
{
    for (int ox = ox_start; ox < width; ox++) {
        int r, g, b;
        eval_tetra_scalar(p->lut64, p->sy, p->scr, p->map, ry[ox], ru[ox], rv[ox], &r, &g, &b);
        dr[ox] = (int16_t)((r + 4) >> 3);
        dg[ox] = (int16_t)((g + 4) >> 3);
        db[ox] = (int16_t)((b + 4) >> 3);
    }
}

#if defined(SILO_HAVE_X86_SIMD)
static SILO_TARGET_AVX512 void eval_444_q12_row_avx512(const RowParams *restrict p,
                                                       const uint16_t *restrict ry,
                                                       const uint16_t *restrict ru,
                                                       const uint16_t *restrict rv,
                                                       int16_t *restrict dr,
                                                       int16_t *restrict dg,
                                                       int16_t *restrict db,
                                                       int width)
{
    const uint64_t *restrict lut64     = (const uint64_t *)p->lut64;
    const uint64_t *restrict lut64_all = lut64 + (size_t)(p->sy + p->scr + 1);
    const int shift_bits = (int)p->map[0].shift_u16;

    const __m512i y_k16   = _mm512_set1_epi16((short)p->map[0].k_u16);
    const __m512i y_off16 = _mm512_set1_epi16((short)p->map[0].neg_off16);
    const __m512i y_max16 = _mm512_set1_epi16((short)p->map[0].max_q9);
    const __m512i u_k16   = _mm512_set1_epi16((short)p->map[1].k_u16);
    const __m512i u_off16 = _mm512_set1_epi16((short)p->map[1].neg_off16);
    const __m512i u_max16 = _mm512_set1_epi16((short)p->map[1].max_q9);
    const __m512i v_k16   = _mm512_set1_epi16((short)p->map[2].k_u16);
    const __m512i v_off16 = _mm512_set1_epi16((short)p->map[2].neg_off16);
    const __m512i v_max16 = _mm512_set1_epi16((short)p->map[2].max_q9);

    const __m512i mask_1ff    = _mm512_set1_epi16(0x01FF);
    const __m512i bc0         = _mm512_load_si512((const __m512i *)k_avx512_bcast0);
    const __m512i bc1         = _mm512_load_si512((const __m512i *)k_avx512_bcast1);
    const __m512i bc2         = _mm512_load_si512((const __m512i *)k_avx512_bcast2);
    const __m512i bc3         = _mm512_load_si512((const __m512i *)k_avx512_bcast3);
    const __m512i v_sy32      = _mm512_set1_epi32(p->sy);
    const __m512i v_scr32     = _mm512_set1_epi32(p->scr);
    const __m512i v_scb32     = _mm512_set1_epi32(1);
    const __m512i v_sy_scb32  = _mm512_set1_epi32(p->sy + 1);
    const __m512i v_sy_scr32  = _mm512_set1_epi32(p->sy + p->scr);
    const __m512i v_scb_scr32 = _mm512_set1_epi32(1 + p->scr);

    const __m512i perm_r = _mm512_load_si512((const __m512i *)k_avx512_perm_y16);
    const __m512i perm_g = _mm512_load_si512((const __m512i *)k_avx512_perm_u16);
    const __m512i perm_b = _mm512_load_si512((const __m512i *)k_avx512_perm_v16);
    const __m256i rnd4   = _mm256_set1_epi16(4);

    int ox = 0;
    for (; ox + 32 <= width; ox += 32) {
        __m512i sy = avx512_map32_q9(_mm512_loadu_si512((const __m512i *)(ry + ox)), shift_bits, y_k16, y_off16, y_max16);
        __m512i su = avx512_map32_q9(_mm512_loadu_si512((const __m512i *)(ru + ox)), shift_bits, u_k16, u_off16, u_max16);
        __m512i sv = avx512_map32_q9(_mm512_loadu_si512((const __m512i *)(rv + ox)), shift_bits, v_k16, v_off16, v_max16);

        __m512i iy  = _mm512_srli_epi16(sy, 9);
        __m512i icb = _mm512_srli_epi16(su, 9);
        __m512i icr = _mm512_srli_epi16(sv, 9);

        __m512i fy  = _mm512_slli_epi16(_mm512_and_si512(sy, mask_1ff), 6);
        __m512i fcb = _mm512_slli_epi16(_mm512_and_si512(su, mask_1ff), 6);
        __m512i fcr = _mm512_slli_epi16(_mm512_and_si512(sv, mask_1ff), 6);

        __mmask32 k_yb   = _mm512_cmpge_epi16_mask(fy, fcb);
        __mmask32 k_bc   = _mm512_cmpge_epi16_mask(fcb, fcr);
        __mmask32 k_yc   = _mm512_cmpge_epi16_mask(fy, fcr);
        __mmask32 k_ymax = k_yb & k_yc;
        __mmask32 k_bmax = (~k_yb) & k_bc;
        __mmask32 k_ymin = (~k_yb) & (~k_yc);
        __mmask32 k_bmin = k_yb & (~k_bc);

        __m512i tmax = _mm512_max_epi16(fy, fcb);
        __m512i tmin = _mm512_min_epi16(fy, fcb);
        __m512i f1 = _mm512_max_epi16(tmax, fcr);
        __m512i f3 = _mm512_min_epi16(tmin, fcr);
        __m512i f2 = _mm512_min_epi16(tmax, _mm512_max_epi16(tmin, fcr));

        uint32_t b0[32] __attribute__((aligned(64)));
        uint32_t b1[32] __attribute__((aligned(64)));
        uint32_t b2[32] __attribute__((aligned(64)));
        {
            __m512i iy32  = _mm512_cvtepu16_epi32(_mm512_castsi512_si256(iy));
            __m512i icb32 = _mm512_cvtepu16_epi32(_mm512_castsi512_si256(icb));
            __m512i icr32 = _mm512_cvtepu16_epi32(_mm512_castsi512_si256(icr));
            __m512i base  = _mm512_add_epi32(_mm512_mullo_epi32(iy32, v_sy32),
                                             _mm512_add_epi32(_mm512_mullo_epi32(icr32, v_scr32), icb32));
            __m512i d1  = _mm512_mask_mov_epi32(_mm512_mask_mov_epi32(v_scr32, (__mmask16)k_bmax, v_scb32),
                                                (__mmask16)k_ymax, v_sy32);
            __m512i d12 = _mm512_mask_mov_epi32(_mm512_mask_mov_epi32(v_sy_scb32, (__mmask16)k_bmin, v_sy_scr32),
                                                (__mmask16)k_ymin, v_scb_scr32);
            _mm512_store_si512((__m512i *)(b0 + 0), base);
            _mm512_store_si512((__m512i *)(b1 + 0), _mm512_add_epi32(base, d1));
            _mm512_store_si512((__m512i *)(b2 + 0), _mm512_add_epi32(base, d12));
        }
        {
            __m512i iy32  = _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(iy, 1));
            __m512i icb32 = _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(icb, 1));
            __m512i icr32 = _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(icr, 1));
            __m512i base  = _mm512_add_epi32(_mm512_mullo_epi32(iy32, v_sy32),
                                             _mm512_add_epi32(_mm512_mullo_epi32(icr32, v_scr32), icb32));
            __m512i d1  = _mm512_mask_mov_epi32(_mm512_mask_mov_epi32(v_scr32, (__mmask16)(k_bmax >> 16), v_scb32),
                                                (__mmask16)(k_ymax >> 16), v_sy32);
            __m512i d12 = _mm512_mask_mov_epi32(_mm512_mask_mov_epi32(v_sy_scb32, (__mmask16)(k_bmin >> 16), v_sy_scr32),
                                                (__mmask16)(k_ymin >> 16), v_scb_scr32);
            _mm512_store_si512((__m512i *)(b0 + 16), base);
            _mm512_store_si512((__m512i *)(b1 + 16), _mm512_add_epi32(base, d1));
            _mm512_store_si512((__m512i *)(b2 + 16), _mm512_add_epi32(base, d12));
        }

        __m512i r0 = avx512_interp8_u32(lut64, lut64_all, b0 +  0, b1 +  0, b2 +  0, f1, f2, f3, bc0);
        __m512i r1 = avx512_interp8_u32(lut64, lut64_all, b0 +  8, b1 +  8, b2 +  8, f1, f2, f3, bc1);
        __m512i r2 = avx512_interp8_u32(lut64, lut64_all, b0 + 16, b1 + 16, b2 + 16, f1, f2, f3, bc2);
        __m512i r3 = avx512_interp8_u32(lut64, lut64_all, b0 + 24, b1 + 24, b2 + 24, f1, f2, f3, bc3);

        _mm256_storeu_si256((__m256i *)(dr + ox),      _mm256_srli_epi16(_mm256_add_epi16(_mm512_castsi512_si256(_mm512_permutex2var_epi16(r0, perm_r, r1)), rnd4), 3));
        _mm256_storeu_si256((__m256i *)(dr + ox + 16), _mm256_srli_epi16(_mm256_add_epi16(_mm512_castsi512_si256(_mm512_permutex2var_epi16(r2, perm_r, r3)), rnd4), 3));
        _mm256_storeu_si256((__m256i *)(dg + ox),      _mm256_srli_epi16(_mm256_add_epi16(_mm512_castsi512_si256(_mm512_permutex2var_epi16(r0, perm_g, r1)), rnd4), 3));
        _mm256_storeu_si256((__m256i *)(dg + ox + 16), _mm256_srli_epi16(_mm256_add_epi16(_mm512_castsi512_si256(_mm512_permutex2var_epi16(r2, perm_g, r3)), rnd4), 3));
        _mm256_storeu_si256((__m256i *)(db + ox),      _mm256_srli_epi16(_mm256_add_epi16(_mm512_castsi512_si256(_mm512_permutex2var_epi16(r0, perm_b, r1)), rnd4), 3));
        _mm256_storeu_si256((__m256i *)(db + ox + 16), _mm256_srli_epi16(_mm256_add_epi16(_mm512_castsi512_si256(_mm512_permutex2var_epi16(r2, perm_b, r3)), rnd4), 3));
    }
    if (ox < width)
        eval_444_q12_row_scalar(p, ry, ru, rv, dr, dg, db, ox, width);
}

static SILO_TARGET_AVX2 void eval_444_q12_row_avx2(const RowParams *restrict p,
                                                   const uint16_t *restrict ry,
                                                   const uint16_t *restrict ru,
                                                   const uint16_t *restrict rv,
                                                   int16_t *restrict dr,
                                                   int16_t *restrict dg,
                                                   int16_t *restrict db,
                                                   int width)
{
    const uint64_t *restrict lut64     = (const uint64_t *)p->lut64;
    const uint64_t *restrict lut64_all = lut64 + (size_t)(p->sy + p->scr + 1);
    const __m256i y_sc = _mm256_set1_epi32(p->map[0].scale_fx);
    const __m256i y_of = _mm256_set1_epi32(p->map[0].offset_fx);
    const __m256i y_mx = _mm256_set1_epi32(p->map[0].max_fx);
    const __m256i u_sc = _mm256_set1_epi32(p->map[1].scale_fx);
    const __m256i u_of = _mm256_set1_epi32(p->map[1].offset_fx);
    const __m256i u_mx = _mm256_set1_epi32(p->map[1].max_fx);
    const __m256i v_sc = _mm256_set1_epi32(p->map[2].scale_fx);
    const __m256i v_of = _mm256_set1_epi32(p->map[2].offset_fx);
    const __m256i v_mx = _mm256_set1_epi32(p->map[2].max_fx);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i mask = _mm256_set1_epi32(0x7FFF);
    const __m256i v_sy = _mm256_set1_epi32(p->sy);
    const __m256i v_scr = _mm256_set1_epi32(p->scr);
    const __m256i v_scb = _mm256_set1_epi32(1);
    const __m256i v_sy_scb = _mm256_set1_epi32(p->sy + 1);
    const __m256i v_sy_scr = _mm256_set1_epi32(p->sy + p->scr);
    const __m256i v_scb_scr = _mm256_set1_epi32(1 + p->scr);
    const __m256i shuf_y = _mm256_setr_epi8(
        0,1, 8,9, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        0,1, 8,9, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
    const __m256i shuf_u = _mm256_setr_epi8(
        2,3, 10,11, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        2,3, 10,11, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
    const __m256i shuf_v = _mm256_setr_epi8(
        4,5, 12,13, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        4,5, 12,13, -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1);
    const __m128i rnd4 = _mm_set1_epi16(4);

    int ox = 0;
    for (; ox + 8 <= width; ox += 8) {
        __m256i py = _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(ry + ox))), y_sc), y_of), SILO_AXIS_SHIFT);
        __m256i pu = _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(ru + ox))), u_sc), u_of), SILO_AXIS_SHIFT);
        __m256i pv = _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(rv + ox))), v_sc), v_of), SILO_AXIS_SHIFT);
        py = _mm256_min_epi32(_mm256_max_epi32(py, zero), y_mx);
        pu = _mm256_min_epi32(_mm256_max_epi32(pu, zero), u_mx);
        pv = _mm256_min_epi32(_mm256_max_epi32(pv, zero), v_mx);

        __m256i iy  = _mm256_srai_epi32(py, 15);
        __m256i icb = _mm256_srai_epi32(pu, 15);
        __m256i icr = _mm256_srai_epi32(pv, 15);
        __m256i fy  = _mm256_and_si256(py, mask);
        __m256i fcb = _mm256_and_si256(pu, mask);
        __m256i fcr = _mm256_and_si256(pv, mask);

        __m256i base = _mm256_add_epi32(_mm256_mullo_epi32(iy, v_sy),
                                        _mm256_add_epi32(_mm256_mullo_epi32(icr, v_scr), icb));
        __m256i gt_by = _mm256_cmpgt_epi32(fcb, fy);
        __m256i gt_cb = _mm256_cmpgt_epi32(fcr, fcb);
        __m256i gt_cy = _mm256_cmpgt_epi32(fcr, fy);
        __m256i ge_yb = _mm256_xor_si256(gt_by, _mm256_set1_epi32(-1));
        __m256i ge_bc = _mm256_xor_si256(gt_cb, _mm256_set1_epi32(-1));
        __m256i ge_yc = _mm256_xor_si256(gt_cy, _mm256_set1_epi32(-1));
        __m256i ymax = _mm256_and_si256(ge_yb, ge_yc);
        __m256i bmax = _mm256_and_si256(gt_by, ge_bc);
        __m256i ymin = _mm256_and_si256(gt_by, gt_cy);
        __m256i bmin = _mm256_and_si256(ge_yb, gt_cb);
        __m256i d1  = _mm256_blendv_epi8(_mm256_blendv_epi8(v_scr, v_scb, bmax), v_sy, ymax);
        __m256i d12 = _mm256_blendv_epi8(_mm256_blendv_epi8(v_sy_scb, v_sy_scr, bmin), v_scb_scr, ymin);
        __m256i tmax = _mm256_max_epi32(fy, fcb);
        __m256i tmin = _mm256_min_epi32(fy, fcb);
        __m256i f1 = _mm256_max_epi32(tmax, fcr);
        __m256i f3 = _mm256_min_epi32(tmin, fcr);
        __m256i f2 = _mm256_min_epi32(tmax, _mm256_max_epi32(tmin, fcr));

        uint32_t b0[8] __attribute__((aligned(32))), b1[8] __attribute__((aligned(32))), b2[8] __attribute__((aligned(32)));
        int32_t af1[8] __attribute__((aligned(32))), af2[8] __attribute__((aligned(32))), af3[8] __attribute__((aligned(32)));
        _mm256_store_si256((__m256i *)b0, base);
        _mm256_store_si256((__m256i *)b1, _mm256_add_epi32(base, d1));
        _mm256_store_si256((__m256i *)b2, _mm256_add_epi32(base, d12));
        _mm256_store_si256((__m256i *)af1, f1);
        _mm256_store_si256((__m256i *)af2, f2);
        _mm256_store_si256((__m256i *)af3, f3);

        __m256i c0a, c3a, c0b, c3b;
        avx2_load4_pair_u32(lut64, lut64_all, b0 + 0, &c0a, &c3a);
        __m256i c1a = avx2_load4_one_u32(lut64, b1 + 0);
        __m256i c2a = avx2_load4_one_u32(lut64, b2 + 0);
        __m256i vf1a = _mm256_setr_epi16(af1[0],af1[0],af1[0],af1[0], af1[1],af1[1],af1[1],af1[1], af1[2],af1[2],af1[2],af1[2], af1[3],af1[3],af1[3],af1[3]);
        __m256i vf2a = _mm256_setr_epi16(af2[0],af2[0],af2[0],af2[0], af2[1],af2[1],af2[1],af2[1], af2[2],af2[2],af2[2],af2[2], af2[3],af2[3],af2[3],af2[3]);
        __m256i vf3a = _mm256_setr_epi16(af3[0],af3[0],af3[0],af3[0], af3[1],af3[1],af3[1],af3[1], af3[2],af3[2],af3[2],af3[2], af3[3],af3[3],af3[3],af3[3]);
        __m256i ra = _mm256_add_epi16(c0a, _mm256_mulhrs_epi16(_mm256_sub_epi16(c1a, c0a), vf1a));
        ra = _mm256_add_epi16(ra, _mm256_mulhrs_epi16(_mm256_sub_epi16(c2a, c1a), vf2a));
        ra = _mm256_add_epi16(ra, _mm256_mulhrs_epi16(_mm256_sub_epi16(c3a, c2a), vf3a));

        avx2_load4_pair_u32(lut64, lut64_all, b0 + 4, &c0b, &c3b);
        __m256i c1b = avx2_load4_one_u32(lut64, b1 + 4);
        __m256i c2b = avx2_load4_one_u32(lut64, b2 + 4);
        __m256i vf1b = _mm256_setr_epi16(af1[4],af1[4],af1[4],af1[4], af1[5],af1[5],af1[5],af1[5], af1[6],af1[6],af1[6],af1[6], af1[7],af1[7],af1[7],af1[7]);
        __m256i vf2b = _mm256_setr_epi16(af2[4],af2[4],af2[4],af2[4], af2[5],af2[5],af2[5],af2[5], af2[6],af2[6],af2[6],af2[6], af2[7],af2[7],af2[7],af2[7]);
        __m256i vf3b = _mm256_setr_epi16(af3[4],af3[4],af3[4],af3[4], af3[5],af3[5],af3[5],af3[5], af3[6],af3[6],af3[6],af3[6], af3[7],af3[7],af3[7],af3[7]);
        __m256i rb = _mm256_add_epi16(c0b, _mm256_mulhrs_epi16(_mm256_sub_epi16(c1b, c0b), vf1b));
        rb = _mm256_add_epi16(rb, _mm256_mulhrs_epi16(_mm256_sub_epi16(c2b, c1b), vf2b));
        rb = _mm256_add_epi16(rb, _mm256_mulhrs_epi16(_mm256_sub_epi16(c3b, c2b), vf3b));

        __m256i ya = _mm256_shuffle_epi8(ra, shuf_y), yb = _mm256_shuffle_epi8(rb, shuf_y);
        __m128i r8 = _mm_unpacklo_epi64(_mm_unpacklo_epi32(_mm256_castsi256_si128(ya), _mm256_extracti128_si256(ya, 1)),
                                        _mm_unpacklo_epi32(_mm256_castsi256_si128(yb), _mm256_extracti128_si256(yb, 1)));
        _mm_storeu_si128((__m128i *)(dr + ox), _mm_srli_epi16(_mm_add_epi16(r8, rnd4), 3));

        __m256i ua = _mm256_shuffle_epi8(ra, shuf_u), ub = _mm256_shuffle_epi8(rb, shuf_u);
        __m128i g8 = _mm_unpacklo_epi64(_mm_unpacklo_epi32(_mm256_castsi256_si128(ua), _mm256_extracti128_si256(ua, 1)),
                                        _mm_unpacklo_epi32(_mm256_castsi256_si128(ub), _mm256_extracti128_si256(ub, 1)));
        _mm_storeu_si128((__m128i *)(dg + ox), _mm_srli_epi16(_mm_add_epi16(g8, rnd4), 3));

        __m256i va = _mm256_shuffle_epi8(ra, shuf_v), vb = _mm256_shuffle_epi8(rb, shuf_v);
        __m128i b8 = _mm_unpacklo_epi64(_mm_unpacklo_epi32(_mm256_castsi256_si128(va), _mm256_extracti128_si256(va, 1)),
                                        _mm_unpacklo_epi32(_mm256_castsi256_si128(vb), _mm256_extracti128_si256(vb, 1)));
        _mm_storeu_si128((__m128i *)(db + ox), _mm_srli_epi16(_mm_add_epi16(b8, rnd4), 3));
    }
    if (ox < width)
        eval_444_q12_row_scalar(p, ry, ru, rv, dr, dg, db, ox, width);
}
#endif

#if defined(SILO_HAVE_NEON_SIMD)
static void eval_444_q12_row_neon(const RowParams *restrict p,
                                  const uint16_t *restrict ry,
                                  const uint16_t *restrict ru,
                                  const uint16_t *restrict rv,
                                  int16_t *restrict dr,
                                  int16_t *restrict dg,
                                  int16_t *restrict db,
                                  int width)
{
    const int32x4_t y_sc = vdupq_n_s32(p->map[0].scale_fx);
    const int32x4_t y_of = vdupq_n_s32(p->map[0].offset_fx);
    const int32x4_t y_mx = vdupq_n_s32(p->map[0].max_fx);
    const int32x4_t u_sc = vdupq_n_s32(p->map[1].scale_fx);
    const int32x4_t u_of = vdupq_n_s32(p->map[1].offset_fx);
    const int32x4_t u_mx = vdupq_n_s32(p->map[1].max_fx);
    const int32x4_t v_sc = vdupq_n_s32(p->map[2].scale_fx);
    const int32x4_t v_of = vdupq_n_s32(p->map[2].offset_fx);
    const int32x4_t v_mx = vdupq_n_s32(p->map[2].max_fx);
    const int32x4_t mask = vdupq_n_s32(0x7FFF);
    const int32x4_t v_scr = vdupq_n_s32(p->scr);

    int ox = 0;
    for (; ox + 4 <= width; ox += 4) {
        int32x4_t py = neon_map_axis_4(vld1_u16(ry + ox), y_sc, y_of, y_mx);
        int32x4_t pu = neon_map_axis_4(vld1_u16(ru + ox), u_sc, u_of, u_mx);
        int32x4_t pv = neon_map_axis_4(vld1_u16(rv + ox), v_sc, v_of, v_mx);
        int32x4_t cb = vmlaq_s32(vshrq_n_s32(pu, 15), vshrq_n_s32(pv, 15), v_scr);
        int16x8_t r01, r23;
        neon_eval_4(p->lut64, py, cb, vandq_s32(pu, mask), vandq_s32(pv, mask), p->sy, p->scr, &r01, &r23);
        int16_t a[8], b[8];
        vst1q_s16(a, r01);
        vst1q_s16(b, r23);
        dr[ox + 0] = (int16_t)((a[0] + 4) >> 3); dr[ox + 1] = (int16_t)((a[4] + 4) >> 3);
        dr[ox + 2] = (int16_t)((b[0] + 4) >> 3); dr[ox + 3] = (int16_t)((b[4] + 4) >> 3);
        dg[ox + 0] = (int16_t)((a[1] + 4) >> 3); dg[ox + 1] = (int16_t)((a[5] + 4) >> 3);
        dg[ox + 2] = (int16_t)((b[1] + 4) >> 3); dg[ox + 3] = (int16_t)((b[5] + 4) >> 3);
        db[ox + 0] = (int16_t)((a[2] + 4) >> 3); db[ox + 1] = (int16_t)((a[6] + 4) >> 3);
        db[ox + 2] = (int16_t)((b[2] + 4) >> 3); db[ox + 3] = (int16_t)((b[6] + 4) >> 3);
    }
    if (ox < width)
        eval_444_q12_row_scalar(p, ry, ru, rv, dr, dg, db, ox, width);
}
#endif

static inline void eval_444_q12_row_dispatch(enum SiloSimdBackend simd,
                                             const RowParams *restrict p,
                                             const uint16_t *restrict ry,
                                             const uint16_t *restrict ru,
                                             const uint16_t *restrict rv,
                                             int16_t *restrict dr,
                                             int16_t *restrict dg,
                                             int16_t *restrict db,
                                             int width)
{
#if defined(SILO_HAVE_X86_SIMD)
    if (simd == SILO_SIMD_AVX512 &&
        p->map[0].k_u16 < 65535 && p->map[1].k_u16 < 65535 && p->map[2].k_u16 < 65535) {
        eval_444_q12_row_avx512(p, ry, ru, rv, dr, dg, db, width);
        return;
    }
    if (simd == SILO_SIMD_AVX512 || simd == SILO_SIMD_AVX2) {
        eval_444_q12_row_avx2(p, ry, ru, rv, dr, dg, db, width);
        return;
    }
#elif defined(SILO_HAVE_NEON_SIMD)
    if (simd == SILO_SIMD_NEON) {
        eval_444_q12_row_neon(p, ry, ru, rv, dr, dg, db, width);
        return;
    }
#endif
    eval_444_q12_row_scalar(p, ry, ru, rv, dr, dg, db, 0, width);
}

/* ---- Slice-threaded Mitchell-444 pipeline tasks ---- */

typedef struct MitchellScaleTask {
    SiloTonemapContext *s;
    const AVFrame *in;
    AVFrame *out;
    const SiloLutCacheEntry *lut;
    const SiloDoviPqLutEntry *dovi_pq_lut;
    SiloAxisMap map[3];
    SiloAxisMap tm_map[3];
    enum AVPixelFormat in_fmt;
    enum AVPixelFormat out_fmt;
    enum AVChromaLocation chroma_loc;
    int src_bit_depth;
    int h_shift;
    int h_round;
    int max_q12;
    float chroma_shift_x;
    float chroma_shift_y;
} MitchellScaleTask;

static inline void unpack_y_row_i16(const uint8_t *src, int in_w, enum AVPixelFormat fmt, int16_t *dst)
{
    if (fmt == AV_PIX_FMT_P010LE) {
        const uint16_t *p = (const uint16_t *)src;
        for (int x = 0; x < in_w; x++)
            dst[x] = (int16_t)(p[x] >> 6);
    } else {
        for (int x = 0; x < in_w; x++)
            dst[x] = (int16_t)src[x];
    }
}

static inline void unpack_uv_row_i16(const uint8_t *src_u, const uint8_t *src_v,
                                     int in_cw, enum AVPixelFormat fmt,
                                     int16_t *dst_u, int16_t *dst_v)
{
    if (fmt == AV_PIX_FMT_P010LE) {
        const uint16_t *p = (const uint16_t *)src_u;
        for (int x = 0; x < in_cw; x++) {
            dst_u[x] = (int16_t)(p[x * 2 + 0] >> 6);
            dst_v[x] = (int16_t)(p[x * 2 + 1] >> 6);
        }
    } else if (fmt == AV_PIX_FMT_NV12) {
        for (int x = 0; x < in_cw; x++) {
            dst_u[x] = (int16_t)src_u[x * 2 + 0];
            dst_v[x] = (int16_t)src_u[x * 2 + 1];
        }
    } else {
        for (int x = 0; x < in_cw; x++) {
            dst_u[x] = (int16_t)src_u[x];
            dst_v[x] = (int16_t)src_v[x];
        }
    }
}

static int mitchell_pass1_h_slice(AVFilterContext *ctx, void *arg, int jobnr, int nb_jobs)
{
    const MitchellScaleTask *t = (const MitchellScaleTask *)arg;
    SiloTonemapContext *s = t->s;
    const AVFrame *in = t->in;
    const int in_w = s->in_w, in_h = s->in_h, out_w = s->out_w;
    const int in_cw = (in_w + 1) >> 1, in_ch = (in_h + 1) >> 1;
    const int direct_16 = (t->in_fmt == AV_PIX_FMT_YUV420P10LE || t->in_fmt == AV_PIX_FMT_YUV420P12LE);
    int16_t *tmp_row = (int16_t *)(s->scale_buf + (size_t)jobnr * s->scale_buf_stride);
    int16_t *tmp_v   = tmp_row + (size_t)FFALIGN(in_w, 32);

    int y0 = (in_h * jobnr) / nb_jobs;
    int y1 = (in_h * (jobnr + 1)) / nb_jobs;
    for (int y = y0; y < y1; y++) {
        const uint8_t *row = in->data[0] + (size_t)y * (size_t)in->linesize[0];
        const int16_t *src_i16 = direct_16 ? (const int16_t *)row : tmp_row;
        if (!direct_16)
            unpack_y_row_i16(row, in_w, t->in_fmt, tmp_row);
        mitchell_h_row_dispatch(s->simd, s->m_hy, src_i16,
                                s->m_horiz_y + (size_t)y * (size_t)out_w,
                                t->h_shift, t->h_round);
    }

    int cy0 = (in_ch * jobnr) / nb_jobs;
    int cy1 = (in_ch * (jobnr + 1)) / nb_jobs;
    for (int cy = cy0; cy < cy1; cy++) {
        const uint8_t *ru = in->data[1] + (size_t)cy * (size_t)in->linesize[1];
        const uint8_t *rv = in->data[2] ? (in->data[2] + (size_t)cy * (size_t)in->linesize[2]) : NULL;
        const int16_t *su = direct_16 ? (const int16_t *)ru : tmp_row;
        const int16_t *sv = direct_16 ? (const int16_t *)rv : tmp_v;
        if (!direct_16)
            unpack_uv_row_i16(ru, rv, in_cw, t->in_fmt, tmp_row, tmp_v);
        mitchell_h_row_dispatch(s->simd, s->m_hc, su,
                                s->m_horiz_u + (size_t)cy * (size_t)out_w,
                                t->h_shift, t->h_round);
        mitchell_h_row_dispatch(s->simd, s->m_hc, sv,
                                s->m_horiz_v + (size_t)cy * (size_t)out_w,
                                t->h_shift, t->h_round);
    }
    return 0;
}

/* Row-level 7-tap Mitchell horizontal chroma downsampler (L1-resident, fused into Pass 2) */
static inline void chroma_h_mitchell_edge(const int16_t *restrict src, int16_t *restrict dst,
                                          int cx0, int cx1, int max_x)
{
    for (int cx = cx0; cx < cx1; cx++) {
        int x = cx * 2;
        int32_t a = 7282 * src[x] + 4380 * (src[av_clip(x-1,0,max_x)] + src[av_clip(x+1,0,max_x)])
                  +  455 * (src[av_clip(x-2,0,max_x)] + src[av_clip(x+2,0,max_x)])
                  -  284 * (src[av_clip(x-3,0,max_x)] + src[av_clip(x+3,0,max_x)]);
        dst[cx] = (int16_t)av_clip_int16((a + 8192) >> 14);
    }
}

#if defined(SILO_HAVE_X86_SIMD)
/* Each 32-bit lane holds the pair (src[2cx + off], src[2cx + off + 1]); four pairs cover taps -3..+3. */
static SILO_TARGET_AVX512 int chroma_h_mitchell_avx512(const int16_t *restrict src, int16_t *restrict dst,
                                                       int cx, int cx_end, int out_w)
{
    const __m512i wa  = _mm512_set1_epi32((int32_t)((uint32_t)(uint16_t)(int16_t)-284 | (455u << 16)));
    const __m512i wb  = _mm512_set1_epi32((int32_t)(4380u | (7282u << 16)));
    const __m512i wc  = _mm512_set1_epi32((int32_t)(4380u | (455u << 16)));
    const __m512i wd  = _mm512_set1_epi32((int32_t)(uint32_t)(uint16_t)(int16_t)-284);
    const __m512i rnd = _mm512_set1_epi32(8192);
    for (; cx + 16 <= cx_end && 2 * cx + 34 < out_w; cx += 16) {
        const int16_t *s = src + 2 * cx;
        __m512i acc = _mm512_madd_epi16(_mm512_loadu_si512((const void *)(s - 3)), wa);
        acc = _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_loadu_si512((const void *)(s - 1)), wb));
        acc = _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_loadu_si512((const void *)(s + 1)), wc));
        acc = _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_loadu_si512((const void *)(s + 3)), wd));
        acc = _mm512_srai_epi32(_mm512_add_epi32(acc, rnd), 14);
        _mm256_storeu_si256((__m256i *)(dst + cx), _mm512_cvtsepi32_epi16(acc));
    }
    return cx;
}

static SILO_TARGET_AVX2 int chroma_h_mitchell_avx2(const int16_t *restrict src, int16_t *restrict dst,
                                                   int cx, int cx_end, int out_w)
{
    const __m256i wa  = _mm256_set1_epi32((int32_t)((uint32_t)(uint16_t)(int16_t)-284 | (455u << 16)));
    const __m256i wb  = _mm256_set1_epi32((int32_t)(4380u | (7282u << 16)));
    const __m256i wc  = _mm256_set1_epi32((int32_t)(4380u | (455u << 16)));
    const __m256i wd  = _mm256_set1_epi32((int32_t)(uint32_t)(uint16_t)(int16_t)-284);
    const __m256i rnd = _mm256_set1_epi32(8192);
    for (; cx + 8 <= cx_end && 2 * cx + 18 < out_w; cx += 8) {
        const int16_t *s = src + 2 * cx;
        __m256i acc = _mm256_madd_epi16(_mm256_loadu_si256((const __m256i *)(s - 3)), wa);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_loadu_si256((const __m256i *)(s - 1)), wb));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_loadu_si256((const __m256i *)(s + 1)), wc));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_loadu_si256((const __m256i *)(s + 3)), wd));
        acc = _mm256_srai_epi32(_mm256_add_epi32(acc, rnd), 14);
        _mm_storeu_si128((__m128i *)(dst + cx),
                         _mm_packs_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1)));
    }
    return cx;
}
#endif

#if defined(SILO_HAVE_NEON_SIMD)
static int chroma_h_mitchell_neon(const int16_t *restrict src, int16_t *restrict dst,
                                  int cx, int cx_end, int out_w)
{
    const int32x4_t rnd = vdupq_n_s32(8192);
    for (; cx + 8 <= cx_end && 2 * cx + 20 < out_w; cx += 8) {
        const int16_t *s = src + 2 * cx;
        const int16x8x2_t a = vld2q_s16(s - 3);   /* x-3, x-2 */
        const int16x8x2_t b = vld2q_s16(s - 1);   /* x-1, x   */
        const int16x8x2_t c = vld2q_s16(s + 1);   /* x+1, x+2 */
        const int16x8x2_t d = vld2q_s16(s + 3);   /* x+3, x+4 */
        int32x4_t lo = rnd, hi = rnd;
        lo = vmlal_n_s16(lo, vget_low_s16(a.val[0]), -284);  hi = vmlal_high_n_s16(hi, a.val[0], -284);
        lo = vmlal_n_s16(lo, vget_low_s16(a.val[1]),  455);  hi = vmlal_high_n_s16(hi, a.val[1],  455);
        lo = vmlal_n_s16(lo, vget_low_s16(b.val[0]), 4380);  hi = vmlal_high_n_s16(hi, b.val[0], 4380);
        lo = vmlal_n_s16(lo, vget_low_s16(b.val[1]), 7282);  hi = vmlal_high_n_s16(hi, b.val[1], 7282);
        lo = vmlal_n_s16(lo, vget_low_s16(c.val[0]), 4380);  hi = vmlal_high_n_s16(hi, c.val[0], 4380);
        lo = vmlal_n_s16(lo, vget_low_s16(c.val[1]),  455);  hi = vmlal_high_n_s16(hi, c.val[1],  455);
        lo = vmlal_n_s16(lo, vget_low_s16(d.val[0]), -284);  hi = vmlal_high_n_s16(hi, d.val[0], -284);
        vst1q_s16(dst + cx, vcombine_s16(vqmovn_s32(vshrq_n_s32(lo, 14)), vqmovn_s32(vshrq_n_s32(hi, 14))));
    }
    return cx;
}
#endif

static inline void chroma_h_mitchell_row(enum SiloSimdBackend simd,
                                         const int16_t *restrict src, int16_t *restrict dst,
                                         int out_w, int out_cw)
{
    const int max_x = out_w - 1;
    int cx = FFMIN(2, out_cw);
    chroma_h_mitchell_edge(src, dst, 0, cx, max_x);
    int cx_safe_end = out_cw - 2;
#if defined(SILO_HAVE_X86_SIMD)
    if (simd == SILO_SIMD_AVX512)
        cx = chroma_h_mitchell_avx512(src, dst, cx, cx_safe_end, out_w);
    else if (simd == SILO_SIMD_AVX2)
        cx = chroma_h_mitchell_avx2(src, dst, cx, cx_safe_end, out_w);
#elif defined(SILO_HAVE_NEON_SIMD)
    if (simd == SILO_SIMD_NEON)
        cx = chroma_h_mitchell_neon(src, dst, cx, cx_safe_end, out_w);
#endif
    for (; cx < cx_safe_end; cx++) {
        int x = cx * 2;
        int32_t a = 7282 * src[x] + 4380 * (src[x-1] + src[x+1])
                  +  455 * (src[x-2] + src[x+2]) - 284 * (src[x-3] + src[x+3]);
        dst[cx] = (int16_t)av_clip_int16((a + 8192) >> 14);
    }
    chroma_h_mitchell_edge(src, dst, FFMAX(cx, 0), out_cw, max_x);
}

/* 8-tap Mitchell vertical chroma downsampler for one plane row: Q7 int16 rows -> 8-bit.
 * dc4 holds the four dither/rounding offsets indexed by (cx & 3). */
static inline void chroma_v_mitchell_scalar(const int16_t *const *restrict r, int cx0, int width,
                                            const int16_t *restrict dc4, uint8_t *restrict dst)
{
    for (int cx = cx0; cx < width; cx++) {
        int32_t a = 6407 * (r[3][cx] + r[4][cx]) + 2098 * (r[2][cx] + r[5][cx])
                  -  192 * (r[1][cx] + r[6][cx]) -  121 * (r[0][cx] + r[7][cx]);
        int q7 = (a + 8192) >> 14;
        dst[cx] = av_clip_uint8((q7 + dc4[cx & 3]) >> 7);
    }
}

#if defined(SILO_HAVE_X86_SIMD)
static SILO_TARGET_AVX512 void chroma_v_mitchell_avx512(const int16_t *const *restrict r, int width,
                                                        const int16_t *restrict dc4, uint8_t *restrict dst)
{
    const __m512i w0 = _mm512_set1_epi16(6407), w1 = _mm512_set1_epi16(2098);
    const __m512i w2 = _mm512_set1_epi16(-192), w3 = _mm512_set1_epi16(-121);
    const __m512i rnd = _mm512_set1_epi32(8192);
    const __m512i dc  = _mm512_broadcast_i32x4(_mm_setr_epi32(dc4[0], dc4[1], dc4[2], dc4[3]));
    const __m512i zero = _mm512_setzero_si512();
    int cx = 0;
    for (; cx + 32 <= width; cx += 32) {
        const __m512i a0 = _mm512_loadu_si512((const void *)(r[0] + cx)), a1 = _mm512_loadu_si512((const void *)(r[1] + cx));
        const __m512i a2 = _mm512_loadu_si512((const void *)(r[2] + cx)), a3 = _mm512_loadu_si512((const void *)(r[3] + cx));
        const __m512i a4 = _mm512_loadu_si512((const void *)(r[4] + cx)), a5 = _mm512_loadu_si512((const void *)(r[5] + cx));
        const __m512i a6 = _mm512_loadu_si512((const void *)(r[6] + cx)), a7 = _mm512_loadu_si512((const void *)(r[7] + cx));
        __m512i lo = _mm512_madd_epi16(_mm512_unpacklo_epi16(a3, a4), w0);
        __m512i hi = _mm512_madd_epi16(_mm512_unpackhi_epi16(a3, a4), w0);
        lo = _mm512_add_epi32(lo, _mm512_madd_epi16(_mm512_unpacklo_epi16(a2, a5), w1));
        hi = _mm512_add_epi32(hi, _mm512_madd_epi16(_mm512_unpackhi_epi16(a2, a5), w1));
        lo = _mm512_add_epi32(lo, _mm512_madd_epi16(_mm512_unpacklo_epi16(a1, a6), w2));
        hi = _mm512_add_epi32(hi, _mm512_madd_epi16(_mm512_unpackhi_epi16(a1, a6), w2));
        lo = _mm512_add_epi32(lo, _mm512_madd_epi16(_mm512_unpacklo_epi16(a0, a7), w3));
        hi = _mm512_add_epi32(hi, _mm512_madd_epi16(_mm512_unpackhi_epi16(a0, a7), w3));
        lo = _mm512_srai_epi32(_mm512_add_epi32(_mm512_srai_epi32(_mm512_add_epi32(lo, rnd), 14), dc), 7);
        hi = _mm512_srai_epi32(_mm512_add_epi32(_mm512_srai_epi32(_mm512_add_epi32(hi, rnd), 14), dc), 7);
        const __m512i v = _mm512_max_epi16(_mm512_packs_epi32(lo, hi), zero);
        _mm256_storeu_si256((__m256i *)(dst + cx), _mm512_cvtusepi16_epi8(v));
    }
    if (cx < width)
        chroma_v_mitchell_scalar(r, cx, width, dc4, dst);
}

static SILO_TARGET_AVX2 void chroma_v_mitchell_avx2(const int16_t *const *restrict r, int width,
                                                    const int16_t *restrict dc4, uint8_t *restrict dst)
{
    const __m256i w0 = _mm256_set1_epi16(6407), w1 = _mm256_set1_epi16(2098);
    const __m256i w2 = _mm256_set1_epi16(-192), w3 = _mm256_set1_epi16(-121);
    const __m256i rnd = _mm256_set1_epi32(8192);
    const __m256i dc  = _mm256_setr_epi32(dc4[0], dc4[1], dc4[2], dc4[3], dc4[0], dc4[1], dc4[2], dc4[3]);
    int cx = 0;
    for (; cx + 16 <= width; cx += 16) {
        const __m256i a0 = _mm256_loadu_si256((const __m256i *)(r[0] + cx)), a1 = _mm256_loadu_si256((const __m256i *)(r[1] + cx));
        const __m256i a2 = _mm256_loadu_si256((const __m256i *)(r[2] + cx)), a3 = _mm256_loadu_si256((const __m256i *)(r[3] + cx));
        const __m256i a4 = _mm256_loadu_si256((const __m256i *)(r[4] + cx)), a5 = _mm256_loadu_si256((const __m256i *)(r[5] + cx));
        const __m256i a6 = _mm256_loadu_si256((const __m256i *)(r[6] + cx)), a7 = _mm256_loadu_si256((const __m256i *)(r[7] + cx));
        __m256i lo = _mm256_madd_epi16(_mm256_unpacklo_epi16(a3, a4), w0);
        __m256i hi = _mm256_madd_epi16(_mm256_unpackhi_epi16(a3, a4), w0);
        lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(a2, a5), w1));
        hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(a2, a5), w1));
        lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(a1, a6), w2));
        hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(a1, a6), w2));
        lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(a0, a7), w3));
        hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(a0, a7), w3));
        lo = _mm256_srai_epi32(_mm256_add_epi32(_mm256_srai_epi32(_mm256_add_epi32(lo, rnd), 14), dc), 7);
        hi = _mm256_srai_epi32(_mm256_add_epi32(_mm256_srai_epi32(_mm256_add_epi32(hi, rnd), 14), dc), 7);
        const __m256i v16 = _mm256_packs_epi32(lo, hi);
        const __m256i v8  = _mm256_permute4x64_epi64(_mm256_packus_epi16(v16, v16), 0x08);
        _mm_storeu_si128((__m128i *)(dst + cx), _mm256_castsi256_si128(v8));
    }
    if (cx < width)
        chroma_v_mitchell_scalar(r, cx, width, dc4, dst);
}
#endif

#if defined(SILO_HAVE_NEON_SIMD)
static void chroma_v_mitchell_neon(const int16_t *const *restrict r, int width,
                                   const int16_t *restrict dc4, uint8_t *restrict dst)
{
    const int32x4_t rnd = vdupq_n_s32(8192);
    const int32_t dcv[4] = { dc4[0], dc4[1], dc4[2], dc4[3] };
    const int32x4_t dc = vld1q_s32(dcv);
    int cx = 0;
    for (; cx + 8 <= width; cx += 8) {
        const int16x8_t a0 = vld1q_s16(r[0] + cx), a1 = vld1q_s16(r[1] + cx), a2 = vld1q_s16(r[2] + cx), a3 = vld1q_s16(r[3] + cx);
        const int16x8_t a4 = vld1q_s16(r[4] + cx), a5 = vld1q_s16(r[5] + cx), a6 = vld1q_s16(r[6] + cx), a7 = vld1q_s16(r[7] + cx);
        int32x4_t lo = rnd, hi = rnd;
        lo = vmlal_n_s16(lo, vget_low_s16(a3), 6407);  hi = vmlal_high_n_s16(hi, a3, 6407);
        lo = vmlal_n_s16(lo, vget_low_s16(a4), 6407);  hi = vmlal_high_n_s16(hi, a4, 6407);
        lo = vmlal_n_s16(lo, vget_low_s16(a2), 2098);  hi = vmlal_high_n_s16(hi, a2, 2098);
        lo = vmlal_n_s16(lo, vget_low_s16(a5), 2098);  hi = vmlal_high_n_s16(hi, a5, 2098);
        lo = vmlal_n_s16(lo, vget_low_s16(a1), -192);  hi = vmlal_high_n_s16(hi, a1, -192);
        lo = vmlal_n_s16(lo, vget_low_s16(a6), -192);  hi = vmlal_high_n_s16(hi, a6, -192);
        lo = vmlal_n_s16(lo, vget_low_s16(a0), -121);  hi = vmlal_high_n_s16(hi, a0, -121);
        lo = vmlal_n_s16(lo, vget_low_s16(a7), -121);  hi = vmlal_high_n_s16(hi, a7, -121);
        lo = vshrq_n_s32(vaddq_s32(vshrq_n_s32(lo, 14), dc), 7);
        hi = vshrq_n_s32(vaddq_s32(vshrq_n_s32(hi, 14), dc), 7);
        vst1_u8(dst + cx, vqmovun_s16(vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi))));
    }
    if (cx < width)
        chroma_v_mitchell_scalar(r, cx, width, dc4, dst);
}
#endif

static inline void chroma_v_mitchell_row(enum SiloSimdBackend simd, const int16_t *const *restrict r, int width,
                                         const int16_t *restrict dc4, uint8_t *restrict dst)
{
#if defined(SILO_HAVE_X86_SIMD)
    if (simd == SILO_SIMD_AVX512) {
        chroma_v_mitchell_avx512(r, width, dc4, dst);
        return;
    }
    if (simd == SILO_SIMD_AVX2) {
        chroma_v_mitchell_avx2(r, width, dc4, dst);
        return;
    }
#elif defined(SILO_HAVE_NEON_SIMD)
    if (simd == SILO_SIMD_NEON) {
        chroma_v_mitchell_neon(r, width, dc4, dst);
        return;
    }
#endif
    chroma_v_mitchell_scalar(r, 0, width, dc4, dst);
}

static int mitchell_pass2_v_tm_slice(AVFilterContext *ctx, void *arg, int jobnr, int nb_jobs)
{
    const MitchellScaleTask *t = (const MitchellScaleTask *)arg;
    SiloTonemapContext *s = t->s;
    const int out_w = s->out_w, out_h = s->out_h, out_cw = out_w >> 1;
    int oy0 = (out_h * jobnr) / nb_jobs;
    int oy1 = (out_h * (jobnr + 1)) / nb_jobs;
    if (oy0 >= oy1)
        return 0;

    uint16_t *tbuf = s->scale_buf + (size_t)jobnr * s->scale_buf_stride;
    size_t row_pad = (size_t)FFALIGN(out_w, 32);
    uint16_t *ry   = tbuf;
    uint16_t *ru   = ry + row_pad;
    uint16_t *rv   = ru + row_pad;
    int16_t  *tm_u = (int16_t *)(rv + row_pad);
    int16_t  *tm_v = tm_u + row_pad;

    RowParams rp;
    memset(&rp, 0, sizeof(rp));
    rp.lut64     = t->lut->lut64;
    rp.sy        = t->lut->nc * t->lut->nc;
    rp.scr       = t->lut->nc;
    rp.lut_total = t->lut->ny * t->lut->nc * t->lut->nc;
    rp.map[0]    = t->map[0];
    rp.map[1]    = t->map[1];
    rp.map[2]    = t->map[2];
    rp.out_fmt   = t->out_fmt;
    rp.dither    = s->opt.dither;
    rp.width     = out_w;

    for (int oy = oy0; oy < oy1; oy++) {
        mitchell_v_row_dispatch(s->simd, s->m_vy, s->m_horiz_y, out_w, oy, t->max_q12, ry);
        mitchell_v_row_dispatch(s->simd, s->m_vc, s->m_horiz_u, out_w, oy, t->max_q12, ru);
        mitchell_v_row_dispatch(s->simd, s->m_vc, s->m_horiz_v, out_w, oy, t->max_q12, rv);
        eval_444_row_dispatch(s->simd, &rp, ry, ru, rv,
                              t->out->data[0] + (size_t)oy * (size_t)t->out->linesize[0],
                              tm_u, tm_v, out_w, oy);
        chroma_h_mitchell_row(s->simd, tm_u, s->m_tm_u_h + (size_t)oy * (size_t)out_cw, out_w, out_cw);
        chroma_h_mitchell_row(s->simd, tm_v, s->m_tm_v_h + (size_t)oy * (size_t)out_cw, out_w, out_cw);
    }
    return 0;
}

/* Vertical-first fused path for planar 16-bit input: each output row is filtered vertically straight
 * from the source frame into an L1-resident row, then horizontally, tone-mapped and chroma-filtered.
 * The horizontal pass runs over out_h rows instead of in_h, and no full-frame intermediate is written. */
static int mitchell_vfirst_tm_slice(AVFilterContext *ctx, void *arg, int jobnr, int nb_jobs)
{
    const MitchellScaleTask *t = (const MitchellScaleTask *)arg;
    SiloTonemapContext *s = t->s;
    const AVFrame *in = t->in;
    const int in_w = s->in_w, in_cw = (in_w + 1) >> 1;
    const int out_w = s->out_w, out_h = s->out_h, out_cw = out_w >> 1;
    int oy0 = (out_h * jobnr) / nb_jobs;
    int oy1 = (out_h * (jobnr + 1)) / nb_jobs;
    if (oy0 >= oy1)
        return 0;

    /* Rows are produced in bands, one plane at a time, so the source rows shared by neighbouring
     * output rows are reused while still cached instead of being evicted by the tone-map LUT. */
    uint16_t *tbuf = s->scale_buf + (size_t)jobnr * s->scale_buf_stride;
    const size_t row_pad = (size_t)FFALIGN(out_w, 32);
    const int band = SILO_VFIRST_BAND;
    int16_t  *tm_u = (int16_t *)tbuf;
    int16_t  *tm_v = tm_u + row_pad;
    uint16_t *hy   = (uint16_t *)(tm_v + row_pad);
    uint16_t *hu   = hy + row_pad * (size_t)band;
    uint16_t *hv   = hu + row_pad * (size_t)band;
    int16_t  *vtmp = (int16_t *)(hv + row_pad * (size_t)band);
    int16_t  *hscr = vtmp + FFALIGN(in_w, 32) + 32;

    RowParams rp;
    memset(&rp, 0, sizeof(rp));
    rp.lut64     = t->lut->lut64;
    rp.sy        = t->lut->nc * t->lut->nc;
    rp.scr       = t->lut->nc;
    rp.lut_total = t->lut->ny * t->lut->nc * t->lut->nc;
    rp.map[0]    = t->map[0];
    rp.map[1]    = t->map[1];
    rp.map[2]    = t->map[2];
    rp.out_fmt   = t->out_fmt;
    rp.dither    = s->opt.dither;
    rp.width     = out_w;

    for (int ob = oy0; ob < oy1; ob += band) {
        const int nb = FFMIN(band, oy1 - ob);
        for (int i = 0; i < nb; i++) {
            mitchell_vplane_row(s->simd, s->m_vy_t, in->data[0], in->linesize[0], in_w, ob + i,
                                s->in_depth, -32768, 32767, vtmp, 1);
            mitchell_h_row_clamped(s->simd, s->m_hy_t, vtmp, (int16_t *)(hy + (size_t)i * row_pad),
                                   14, 8192, 4 * t->max_q12, hscr);
        }
        for (int pl = 1; pl <= 2; pl++) {
            uint16_t *hc = (pl == 1) ? hu : hv;
            for (int i = 0; i < nb; i++) {
                mitchell_vplane_row(s->simd, s->m_vc_t, in->data[pl], in->linesize[pl], in_cw, ob + i,
                                    s->in_depth, -32768, 32767, vtmp, 1);
                mitchell_h_row_clamped(s->simd, s->m_hc_t, vtmp, (int16_t *)(hc + (size_t)i * row_pad),
                                       14, 8192, 4 * t->max_q12, hscr);
            }
        }
        for (int i = 0; i < nb; i++) {
            const int oy = ob + i;
            eval_444_row_dispatch(s->simd, &rp, hy + (size_t)i * row_pad, hu + (size_t)i * row_pad, hv + (size_t)i * row_pad,
                                  t->out->data[0] + (size_t)oy * (size_t)t->out->linesize[0],
                                  tm_u, tm_v, out_w, oy);
            chroma_h_mitchell_row(s->simd, tm_u, s->m_tm_u_h + (size_t)oy * (size_t)out_cw, out_w, out_cw);
            chroma_h_mitchell_row(s->simd, tm_v, s->m_tm_v_h + (size_t)oy * (size_t)out_cw, out_w, out_cw);
        }
    }
    return 0;
}

/* Separable 4:4:4 -> 4:2:0 exact Mitchell vertical chroma downsampling (LEFT siting) */
static int mitchell_pass3b_chroma_v_slice(AVFilterContext *ctx, void *arg, int jobnr, int nb_jobs)
{
    const MitchellScaleTask *t = (const MitchellScaleTask *)arg;
    SiloTonemapContext *s = t->s;
    const int out_h = s->out_h, out_cw = s->out_w >> 1, out_ch = out_h >> 1;
    const int max_y = out_h - 1;
    int cy0 = (out_ch * jobnr) / nb_jobs;
    int cy1 = (out_ch * (jobnr + 1)) / nb_jobs;

    static const int16_t k_dc_flat[4] = { 64, 64, 64, 64 };
    uint8_t *tmp8 = (uint8_t *)(s->scale_buf + (size_t)jobnr * s->scale_buf_stride);

    for (int cy = cy0; cy < cy1; cy++) {
        const int y = cy * 2;
        const int16_t *ur[8], *vr[8];
        for (int k = 0; k < 8; k++) {
            const int ry = av_clip(y - 3 + k, 0, max_y);
            ur[k] = s->m_tm_u_h + (size_t)ry * (size_t)out_cw;
            vr[k] = s->m_tm_v_h + (size_t)ry * (size_t)out_cw;
        }
        uint8_t *dst_u = t->out->data[1] + (size_t)cy * (size_t)t->out->linesize[1];
        uint8_t *dst_v = t->out->data[2] ? (t->out->data[2] + (size_t)cy * (size_t)t->out->linesize[2]) : NULL;
        const int16_t *dc4 = s->opt.dither ? k_bayer4x4_q7[cy & 3] : k_dc_flat;

        if (t->out_fmt == AV_PIX_FMT_NV12) {
            uint8_t *tu = tmp8, *tv = tmp8 + FFALIGN(out_cw, 64);
            chroma_v_mitchell_row(s->simd, ur, out_cw, dc4, tu);
            chroma_v_mitchell_row(s->simd, vr, out_cw, dc4, tv);
            for (int cx = 0; cx < out_cw; cx++) {
                dst_u[cx * 2 + 0] = tu[cx];
                dst_u[cx * 2 + 1] = tv[cx];
            }
        } else {
            chroma_v_mitchell_row(s->simd, ur, out_cw, dc4, dst_u);
            chroma_v_mitchell_row(s->simd, vr, out_cw, dc4, dst_v);
        }
    }
    return 0;
}

/* ---- 2x chroma upsampling of one plane row for the Dolby Vision reshaping pass ----
 * c[i] is the vertically interpolated chroma sample: mode 0 = s0[i], 1 = (s0[i] + s1[i] + 1) >> 1,
 * 2 = (3 * s0[i] + s1[i] + 2) >> 2. Output: dst[2i] = c[i], dst[2i + 1] = (c[i] + c[i + 1] + 1) >> 1,
 * with the last sample replicated. */

static inline unsigned upsample_c_scalar(const uint16_t *restrict s0, const uint16_t *restrict s1, int i, int mode)
{
    if (mode == 0)
        return s0[i];
    if (mode == 1)
        return (unsigned)(s0[i] + s1[i] + 1) >> 1;
    return (3u * s0[i] + s1[i] + 2u) >> 2;
}

#if defined(SILO_HAVE_X86_SIMD)
static SILO_TARGET_AVX512 int upsample_chroma_row_avx512(const uint16_t *restrict s0, const uint16_t *restrict s1,
                                                        int mode, int in_cw, uint16_t *restrict dst)
{
    const __m512i two = _mm512_set1_epi16(2);
    const __m512i ia  = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
    const __m512i ib  = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);
    int cx = 0;
    for (; cx + 33 <= in_cw; cx += 32) {
        __m512i a0 = _mm512_loadu_si512((const void *)(s0 + cx));
        __m512i a1 = _mm512_loadu_si512((const void *)(s0 + cx + 1));
        __m512i c0, c1;
        if (mode == 0) {
            c0 = a0;
            c1 = a1;
        } else {
            __m512i b0 = _mm512_loadu_si512((const void *)(s1 + cx));
            __m512i b1 = _mm512_loadu_si512((const void *)(s1 + cx + 1));
            if (mode == 1) {
                c0 = _mm512_avg_epu16(a0, b0);
                c1 = _mm512_avg_epu16(a1, b1);
            } else {
                c0 = _mm512_srli_epi16(_mm512_add_epi16(_mm512_add_epi16(_mm512_add_epi16(a0, _mm512_slli_epi16(a0, 1)), b0), two), 2);
                c1 = _mm512_srli_epi16(_mm512_add_epi16(_mm512_add_epi16(_mm512_add_epi16(a1, _mm512_slli_epi16(a1, 1)), b1), two), 2);
            }
        }
        const __m512i av = _mm512_avg_epu16(c0, c1);
        const __m512i lo = _mm512_unpacklo_epi16(c0, av);
        const __m512i hi = _mm512_unpackhi_epi16(c0, av);
        _mm512_storeu_si512((void *)(dst + 2 * cx),      _mm512_permutex2var_epi64(lo, ia, hi));
        _mm512_storeu_si512((void *)(dst + 2 * cx + 32), _mm512_permutex2var_epi64(lo, ib, hi));
    }
    return cx;
}

static SILO_TARGET_AVX2 int upsample_chroma_row_avx2(const uint16_t *restrict s0, const uint16_t *restrict s1,
                                                    int mode, int in_cw, uint16_t *restrict dst)
{
    const __m256i two = _mm256_set1_epi16(2);
    int cx = 0;
    for (; cx + 17 <= in_cw; cx += 16) {
        __m256i a0 = _mm256_loadu_si256((const __m256i *)(s0 + cx));
        __m256i a1 = _mm256_loadu_si256((const __m256i *)(s0 + cx + 1));
        __m256i c0, c1;
        if (mode == 0) {
            c0 = a0;
            c1 = a1;
        } else {
            __m256i b0 = _mm256_loadu_si256((const __m256i *)(s1 + cx));
            __m256i b1 = _mm256_loadu_si256((const __m256i *)(s1 + cx + 1));
            if (mode == 1) {
                c0 = _mm256_avg_epu16(a0, b0);
                c1 = _mm256_avg_epu16(a1, b1);
            } else {
                c0 = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(a0, _mm256_slli_epi16(a0, 1)), b0), two), 2);
                c1 = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(a1, _mm256_slli_epi16(a1, 1)), b1), two), 2);
            }
        }
        const __m256i av = _mm256_avg_epu16(c0, c1);
        const __m256i lo = _mm256_unpacklo_epi16(c0, av);
        const __m256i hi = _mm256_unpackhi_epi16(c0, av);
        _mm256_storeu_si256((__m256i *)(dst + 2 * cx),      _mm256_permute2x128_si256(lo, hi, 0x20));
        _mm256_storeu_si256((__m256i *)(dst + 2 * cx + 16), _mm256_permute2x128_si256(lo, hi, 0x31));
    }
    return cx;
}
#endif

#if defined(SILO_HAVE_NEON_SIMD)
static int upsample_chroma_row_neon(const uint16_t *restrict s0, const uint16_t *restrict s1,
                                    int mode, int in_cw, uint16_t *restrict dst)
{
    int cx = 0;
    for (; cx + 9 <= in_cw; cx += 8) {
        uint16x8_t a0 = vld1q_u16(s0 + cx), a1 = vld1q_u16(s0 + cx + 1);
        uint16x8_t c0, c1;
        if (mode == 0) {
            c0 = a0;
            c1 = a1;
        } else {
            uint16x8_t b0 = vld1q_u16(s1 + cx), b1 = vld1q_u16(s1 + cx + 1);
            if (mode == 1) {
                c0 = vrhaddq_u16(a0, b0);
                c1 = vrhaddq_u16(a1, b1);
            } else {
                c0 = vrshrq_n_u16(vaddq_u16(vaddq_u16(a0, vshlq_n_u16(a0, 1)), b0), 2);
                c1 = vrshrq_n_u16(vaddq_u16(vaddq_u16(a1, vshlq_n_u16(a1, 1)), b1), 2);
            }
        }
        uint16x8x2_t o;
        o.val[0] = c0;
        o.val[1] = vrhaddq_u16(c0, c1);
        vst2q_u16(dst + 2 * cx, o);
    }
    return cx;
}
#endif

static inline void upsample_chroma_plane_row(enum SiloSimdBackend simd,
                                             const uint16_t *restrict s0, const uint16_t *restrict s1,
                                             int mode, int in_cw, int in_w, uint16_t *restrict dst)
{
    int cx = 0;
#if defined(SILO_HAVE_X86_SIMD)
    if (simd == SILO_SIMD_AVX512)
        cx = upsample_chroma_row_avx512(s0, s1, mode, in_cw, dst);
    else if (simd == SILO_SIMD_AVX2)
        cx = upsample_chroma_row_avx2(s0, s1, mode, in_cw, dst);
#elif defined(SILO_HAVE_NEON_SIMD)
    if (simd == SILO_SIMD_NEON)
        cx = upsample_chroma_row_neon(s0, s1, mode, in_cw, dst);
#endif
    unsigned prev = upsample_c_scalar(s0, s1, cx, mode);
    for (; cx < in_cw - 1; cx++) {
        unsigned next = upsample_c_scalar(s0, s1, cx + 1, mode);
        dst[cx * 2 + 0] = (uint16_t)prev;
        dst[cx * 2 + 1] = (uint16_t)((prev + next + 1) >> 1);
        prev = next;
    }
    dst[in_w - 2] = dst[in_w - 1] = (uint16_t)prev;
}

/* ---- Fast L1-resident SIMD CPU Dolby Vision P5 PQ-domain Mitchell scaling ---- */

static inline void upsample_chroma_row_fast(enum SiloSimdBackend simd,
                                            const AVFrame *in, enum AVPixelFormat fmt,
                                            enum AVChromaLocation loc,
                                            int in_w, int in_cw, int in_ch, int y,
                                            float shift_x, float shift_y,
                                            uint16_t *restrict dst_u, uint16_t *restrict dst_v)
{
    int is_left_or_tl = (loc == AVCHROMA_LOC_LEFT || loc == AVCHROMA_LOC_UNSPECIFIED ||
                         loc == AVCHROMA_LOC_TOPLEFT);
    if (is_left_or_tl && (in_w & 1) == 0 && in_cw == (in_w >> 1) && in_cw >= 2 &&
        (fmt == AV_PIX_FMT_YUV420P10LE || fmt == AV_PIX_FMT_YUV420P12LE)) {
        int cy = y >> 1;
        int is_odd_y = y & 1;
        int cy_n, mode;
        if (loc == AVCHROMA_LOC_TOPLEFT) {
            /* even rows are co-sited; odd rows sit halfway to the next chroma row */
            mode = is_odd_y ? 1 : 0;
            cy_n = (cy + 1 < in_ch) ? (cy + 1) : cy;
        } else {
            /* AVCHROMA_LOC_LEFT: vertical 3/4 current + 1/4 neighbor */
            mode = 2;
            cy_n = is_odd_y ? ((cy + 1 < in_ch) ? (cy + 1) : cy) : ((cy > 0) ? (cy - 1) : 0);
        }
        const uint16_t *su0 = (const uint16_t *)(in->data[1] + (size_t)cy   * (size_t)in->linesize[1]);
        const uint16_t *su1 = (const uint16_t *)(in->data[1] + (size_t)cy_n * (size_t)in->linesize[1]);
        const uint16_t *sv0 = (const uint16_t *)(in->data[2] + (size_t)cy   * (size_t)in->linesize[2]);
        const uint16_t *sv1 = (const uint16_t *)(in->data[2] + (size_t)cy_n * (size_t)in->linesize[2]);
        upsample_chroma_plane_row(simd, su0, su1, mode, in_cw, in_w, dst_u);
        upsample_chroma_plane_row(simd, sv0, sv1, mode, in_cw, in_w, dst_v);
        return;
    }

    float csy = av_clipf(((float)y + 0.5f) * 0.5f - 0.5f + shift_y, 0.0f, (float)(in_ch - 1));
    int cy0 = (int)floorf(csy);
    int cy1 = (cy0 + 1 < in_ch) ? (cy0 + 1) : cy0;
    float fy = csy - (float)cy0;
    const uint8_t *ru0 = in->data[1] + (size_t)cy0 * (size_t)in->linesize[1];
    const uint8_t *ru1 = in->data[1] + (size_t)cy1 * (size_t)in->linesize[1];
    const uint8_t *rv0 = in->data[2] ? (in->data[2] + (size_t)cy0 * (size_t)in->linesize[2]) : NULL;
    const uint8_t *rv1 = in->data[2] ? (in->data[2] + (size_t)cy1 * (size_t)in->linesize[2]) : NULL;
    for (int x = 0; x < in_w; x++) {
        float csx = av_clipf(((float)x + 0.5f) * 0.5f - 0.5f + shift_x, 0.0f, (float)(in_cw - 1));
        int cx0 = (int)floorf(csx);
        int cx1 = (cx0 + 1 < in_cw) ? (cx0 + 1) : cx0;
        float fx = csx - (float)cx0;
        int u00, v00, u10, v10, u01, v01, u11, v11;
        read_uv_sample(ru0, rv0, cx0, fmt, &u00, &v00);
        read_uv_sample(ru0, rv0, cx1, fmt, &u10, &v10);
        read_uv_sample(ru1, rv1, cx0, fmt, &u01, &v01);
        read_uv_sample(ru1, rv1, cx1, fmt, &u11, &v11);
        float uf = (u00 + (u10 - u00) * fx) * (1.0f - fy) + (u01 + (u11 - u01) * fx) * fy;
        float vf = (v00 + (v10 - v00) * fx) * (1.0f - fy) + (v01 + (v11 - v01) * fx) * fy;
        dst_u[x] = (uint16_t)(uf + 0.5f);
        dst_v[x] = (uint16_t)(vf + 0.5f);
    }
}

static int mitchell_dovi_pass1_lut_h_slice(AVFilterContext *ctx, void *arg, int jobnr, int nb_jobs)
{
    const MitchellScaleTask *t = (const MitchellScaleTask *)arg;
    SiloTonemapContext *s = t->s;
    const AVFrame *in = t->in;
    const int in_w = s->in_w, in_h = s->in_h, out_w = s->out_w;
    const int in_cw = (in_w + 1) >> 1, in_ch = (in_h + 1) >> 1;
    const int direct_y16 = (t->in_fmt == AV_PIX_FMT_YUV420P10LE || t->in_fmt == AV_PIX_FMT_YUV420P12LE);

    int y0 = (in_h * jobnr) / nb_jobs;
    int y1 = (in_h * (jobnr + 1)) / nb_jobs;
    if (y0 >= y1)
        return 0;

    uint16_t *tbuf  = s->scale_buf + (size_t)jobnr * s->scale_buf_stride;
    size_t in_pad   = (size_t)FFALIGN(in_w, 32);
    uint16_t *y_tmp = tbuf;
    uint16_t *u_row = y_tmp + in_pad;
    uint16_t *v_row = u_row + in_pad;
    int16_t  *r_row = (int16_t *)(v_row + in_pad);
    int16_t  *g_row = r_row + in_pad;
    int16_t  *b_row = g_row + in_pad;
    int16_t  *hscr  = b_row + in_pad;

    RowParams rp;
    memset(&rp, 0, sizeof(rp));
    rp.lut64     = t->dovi_pq_lut->lut64;
    rp.sy        = t->dovi_pq_lut->n * t->dovi_pq_lut->n;
    rp.scr       = t->dovi_pq_lut->n;
    rp.lut_total = t->dovi_pq_lut->n * t->dovi_pq_lut->n * t->dovi_pq_lut->n;
    rp.map[0]    = t->map[0];
    rp.map[1]    = t->map[1];
    rp.map[2]    = t->map[2];
    rp.width     = in_w;

    for (int y = y0; y < y1; y++) {
        const uint8_t *src_y_bytes = in->data[0] + (size_t)y * (size_t)in->linesize[0];
        const uint16_t *y_row = direct_y16 ? (const uint16_t *)src_y_bytes : y_tmp;
        if (!direct_y16) {
            for (int x = 0; x < in_w; x++)
                y_tmp[x] = (uint16_t)read_y_sample(src_y_bytes, x, t->in_fmt);
        }
        upsample_chroma_row_fast(s->simd, in, t->in_fmt, t->chroma_loc,
                                 in_w, in_cw, in_ch, y,
                                 t->chroma_shift_x, t->chroma_shift_y,
                                 u_row, v_row);

        /* Fused L1-resident SIMD 4K DV-RPU->PQ-BT.2020 LUT + SIMD H-Mitchell */
        eval_444_q12_row_dispatch(s->simd, &rp, y_row, u_row, v_row, r_row, g_row, b_row, in_w);
        mitchell_h_row_clamped(s->simd, s->m_hy, r_row, s->m_horiz_y  + (size_t)y * (size_t)out_w, 14, 8192, -1, hscr);
        mitchell_h_row_clamped(s->simd, s->m_hy, g_row, s->m_dovi_h_g + (size_t)y * (size_t)out_w, 14, 8192, -1, hscr);
        mitchell_h_row_clamped(s->simd, s->m_hy, b_row, s->m_dovi_h_b + (size_t)y * (size_t)out_w, 14, 8192, -1, hscr);
    }
    return 0;
}

static int mitchell_dovi_pass2_v_tm_slice(AVFilterContext *ctx, void *arg, int jobnr, int nb_jobs)
{
    const MitchellScaleTask *t = (const MitchellScaleTask *)arg;
    SiloTonemapContext *s = t->s;
    const int out_w = s->out_w, out_h = s->out_h, out_cw = out_w >> 1;

    int oy0 = (out_h * jobnr) / nb_jobs;
    int oy1 = (out_h * (jobnr + 1)) / nb_jobs;
    if (oy0 >= oy1)
        return 0;

    uint16_t *tbuf = s->scale_buf + (size_t)jobnr * s->scale_buf_stride;
    size_t row_pad = (size_t)FFALIGN(out_w, 32);
    uint16_t *rq   = tbuf;
    uint16_t *gq   = rq + row_pad;
    uint16_t *bq   = gq + row_pad;
    int16_t  *tm_u = (int16_t *)(bq + row_pad);
    int16_t  *tm_v = tm_u + row_pad;

    RowParams rp_tm;
    memset(&rp_tm, 0, sizeof(rp_tm));
    rp_tm.lut64     = t->lut->lut64;
    rp_tm.sy        = t->lut->nc * t->lut->nc;
    rp_tm.scr       = t->lut->nc;
    rp_tm.lut_total = t->lut->ny * t->lut->nc * t->lut->nc;
    rp_tm.map[0]    = t->tm_map[0];
    rp_tm.map[1]    = t->tm_map[1];
    rp_tm.map[2]    = t->tm_map[2];
    rp_tm.out_fmt   = t->out_fmt;
    rp_tm.dither    = s->opt.dither;
    rp_tm.width     = out_w;

    for (int oy = oy0; oy < oy1; oy++) {
        if (s->m_vy->max_taps <= SILO_MITCHELL_MAX_VTAPS) {
            const ptrdiff_t hstride = (ptrdiff_t)out_w * (ptrdiff_t)sizeof(int16_t);
            mitchell_vplane_row(s->simd, s->m_vy, (const uint8_t *)s->m_horiz_y,  hstride, out_w, oy, 14, 0, 4095, (int16_t *)rq, 0);
            mitchell_vplane_row(s->simd, s->m_vy, (const uint8_t *)s->m_dovi_h_g, hstride, out_w, oy, 14, 0, 4095, (int16_t *)gq, 0);
            mitchell_vplane_row(s->simd, s->m_vy, (const uint8_t *)s->m_dovi_h_b, hstride, out_w, oy, 14, 0, 4095, (int16_t *)bq, 0);
        } else {
            mitchell_v_row_dispatch(s->simd, s->m_vy, s->m_horiz_y,  out_w, oy, 4095, rq);
            mitchell_v_row_dispatch(s->simd, s->m_vy, s->m_dovi_h_g, out_w, oy, 4095, gq);
            mitchell_v_row_dispatch(s->simd, s->m_vy, s->m_dovi_h_b, out_w, oy, 4095, bq);
        }

        eval_444_row_dispatch(s->simd, &rp_tm, rq, gq, bq,
                              t->out->data[0] + (size_t)oy * (size_t)t->out->linesize[0],
                              tm_u, tm_v, out_w, oy);
        chroma_h_mitchell_row(s->simd, tm_u, s->m_tm_u_h + (size_t)oy * (size_t)out_cw, out_w, out_cw);
        chroma_h_mitchell_row(s->simd, tm_v, s->m_tm_v_h + (size_t)oy * (size_t)out_cw, out_w, out_cw);
    }
    return 0;
}

/* ---- Fused area/bilinear pre-scaler into per-thread row buffers ---- */

static void resample_luma_row(const AVFrame *in, enum AVPixelFormat ifmt,
                              int in_w, int in_h, int out_w, int out_h,
                              int oy, uint16_t *dst_row)
{
    if (in_h > out_h && in_w > out_w) {
        int y0 = (int)((int64_t)oy * in_h / out_h);
        int y1 = (int)((int64_t)(oy + 1) * in_h / out_h);
        if (y1 <= y0) y1 = y0 + 1;
        if (y1 > in_h) y1 = in_h;

        for (int ox = 0; ox < out_w; ox++) {
            int x0 = (int)((int64_t)ox * in_w / out_w);
            int x1 = (int)((int64_t)(ox + 1) * in_w / out_w);
            if (x1 <= x0) x1 = x0 + 1;
            if (x1 > in_w) x1 = in_w;

            uint32_t acc = 0;
            uint32_t cnt = (uint32_t)((y1 - y0) * (x1 - x0));
            for (int y = y0; y < y1; y++) {
                const uint8_t *r = in->data[0] + (size_t)y * in->linesize[0];
                for (int x = x0; x < x1; x++)
                    acc += (uint32_t)read_y_sample(r, x, ifmt);
            }
            dst_row[ox] = (uint16_t)((acc + (cnt >> 1)) / cnt);
        }
    } else {
        double sy = ((oy + 0.5) * in_h / out_h) - 0.5;
        if (sy < 0.0) sy = 0.0;
        int y0 = (int)sy;
        int y1 = y0 + 1;
        if (y0 >= in_h - 1) { y0 = y1 = in_h - 1; }
        int wy = (int)llround((sy - y0) * 256.0);
        const uint8_t *r0 = in->data[0] + (size_t)y0 * in->linesize[0];
        const uint8_t *r1 = in->data[0] + (size_t)y1 * in->linesize[0];

        for (int ox = 0; ox < out_w; ox++) {
            double sx = ((ox + 0.5) * in_w / out_w) - 0.5;
            if (sx < 0.0) sx = 0.0;
            int x0 = (int)sx;
            int x1 = x0 + 1;
            if (x0 >= in_w - 1) { x0 = x1 = in_w - 1; }
            int wx = (int)llround((sx - x0) * 256.0);
            int v00 = read_y_sample(r0, x0, ifmt);
            int v01 = read_y_sample(r0, x1, ifmt);
            int v10 = read_y_sample(r1, x0, ifmt);
            int v11 = read_y_sample(r1, x1, ifmt);
            int top = (v00 * (256 - wx) + v01 * wx + 128) >> 8;
            int bot = (v10 * (256 - wx) + v11 * wx + 128) >> 8;
            dst_row[ox] = (uint16_t)((top * (256 - wy) + bot * wy + 128) >> 8);
        }
    }
}

static void resample_chroma_row(const AVFrame *in, enum AVPixelFormat ifmt,
                                int in_cw, int in_ch, int out_cw, int out_ch,
                                int ocy, uint16_t *dst_u, uint16_t *dst_v)
{
    if (in_ch > out_ch && in_cw > out_cw) {
        int y0 = (int)((int64_t)ocy * in_ch / out_ch);
        int y1 = (int)((int64_t)(ocy + 1) * in_ch / out_ch);
        if (y1 <= y0) y1 = y0 + 1;
        if (y1 > in_ch) y1 = in_ch;

        for (int ocx = 0; ocx < out_cw; ocx++) {
            int x0 = (int)((int64_t)ocx * in_cw / out_cw);
            int x1 = (int)((int64_t)(ocx + 1) * in_cw / out_cw);
            if (x1 <= x0) x1 = x0 + 1;
            if (x1 > in_cw) x1 = in_cw;

            uint32_t accu = 0, accv = 0;
            uint32_t cnt = (uint32_t)((y1 - y0) * (x1 - x0));
            for (int y = y0; y < y1; y++) {
                const uint8_t *ru = in->data[1] + (size_t)y * in->linesize[1];
                const uint8_t *rv = in->data[2] ? (in->data[2] + (size_t)y * in->linesize[2]) : NULL;
                for (int x = x0; x < x1; x++) {
                    int u, v;
                    read_uv_sample(ru, rv, x, ifmt, &u, &v);
                    accu += (uint32_t)u;
                    accv += (uint32_t)v;
                }
            }
            dst_u[ocx] = (uint16_t)((accu + (cnt >> 1)) / cnt);
            dst_v[ocx] = (uint16_t)((accv + (cnt >> 1)) / cnt);
        }
    } else {
        double sy = ((ocy + 0.5) * in_ch / out_ch) - 0.5;
        if (sy < 0.0) sy = 0.0;
        int y0 = (int)sy;
        int y1 = y0 + 1;
        if (y0 >= in_ch - 1) { y0 = y1 = in_ch - 1; }
        int wy = (int)llround((sy - y0) * 256.0);
        const uint8_t *ru0 = in->data[1] + (size_t)y0 * in->linesize[1];
        const uint8_t *ru1 = in->data[1] + (size_t)y1 * in->linesize[1];
        const uint8_t *rv0 = in->data[2] ? (in->data[2] + (size_t)y0 * in->linesize[2]) : NULL;
        const uint8_t *rv1 = in->data[2] ? (in->data[2] + (size_t)y1 * in->linesize[2]) : NULL;

        for (int ocx = 0; ocx < out_cw; ocx++) {
            double sx = ((ocx + 0.5) * in_cw / out_cw) - 0.5;
            if (sx < 0.0) sx = 0.0;
            int x0 = (int)sx;
            int x1 = x0 + 1;
            if (x0 >= in_cw - 1) { x0 = x1 = in_cw - 1; }
            int wx = (int)llround((sx - x0) * 256.0);
            int u00, v00, u01, v01, u10, v10, u11, v11;
            read_uv_sample(ru0, rv0, x0, ifmt, &u00, &v00);
            read_uv_sample(ru0, rv0, x1, ifmt, &u01, &v01);
            read_uv_sample(ru1, rv1, x0, ifmt, &u10, &v10);
            read_uv_sample(ru1, rv1, x1, ifmt, &u11, &v11);
            int ut = (u00 * (256 - wx) + u01 * wx + 128) >> 8;
            int ub = (u10 * (256 - wx) + u11 * wx + 128) >> 8;
            int vt = (v00 * (256 - wx) + v01 * wx + 128) >> 8;
            int vb = (v10 * (256 - wx) + v11 * wx + 128) >> 8;
            dst_u[ocx] = (uint16_t)((ut * (256 - wy) + ub * wy + 128) >> 8);
            dst_v[ocx] = (uint16_t)((vt * (256 - wy) + vb * wy + 128) >> 8);
        }
    }
}

/* ---- Slice-threaded frame processing ---- */

typedef struct TonemapSliceTask {
    SiloTonemapContext *s;
    const AVFrame *in;
    AVFrame *out;
    const SiloLutCacheEntry *lut;
    SiloAxisMap map[3];
    enum AVPixelFormat in_fmt;
    enum AVPixelFormat out_fmt;
    int topleft_chroma;
} TonemapSliceTask;

static int tonemap_slice(AVFilterContext *ctx, void *arg, int jobnr, int nb_jobs)
{
    const TonemapSliceTask *t = (const TonemapSliceTask *)arg;
    SiloTonemapContext *s = t->s;
    const AVFrame *in = t->in;
    AVFrame *out = t->out;

    const int out_w  = s->out_w;
    const int out_h  = s->out_h;
    const int out_cw = out_w >> 1;
    const int out_ch = out_h >> 1;

    const int cy_start = (out_ch * jobnr) / nb_jobs;
    const int cy_end   = (out_ch * (jobnr + 1)) / nb_jobs;
    if (cy_start >= cy_end)
        return 0;

    RowParams rp;
    rp.lut64          = t->lut->lut64;
    rp.sy             = t->lut->nc * t->lut->nc;
    rp.scr            = t->lut->nc;
    rp.lut_total      = t->lut->ny * t->lut->nc * t->lut->nc;
    rp.map[0]         = t->map[0];
    rp.map[1]         = t->map[1];
    rp.map[2]         = t->map[2];
    rp.in_fmt         = s->scaled ? AV_PIX_FMT_YUV420P10LE : t->in_fmt;
    rp.out_fmt        = t->out_fmt;
    rp.chroma_fast    = s->chroma_fast;
    rp.topleft_chroma = t->topleft_chroma;
    rp.cosited_chroma = s->cosited_chroma;
    rp.dither         = s->opt.dither;
    rp.width          = out_w;

    if (!s->scaled) {
        const uint8_t *in_y = in->data[0];
        const uint8_t *in_u = in->data[1];
        const uint8_t *in_v = in->data[2];
        const ptrdiff_t in_ys = in->linesize[0];
        const ptrdiff_t in_us = in->linesize[1];
        const ptrdiff_t in_vs = in->linesize[2];

        uint8_t *out_y = out->data[0];
        uint8_t *out_u = out->data[1];
        uint8_t *out_v = out->data[2];
        const ptrdiff_t out_ys = out->linesize[0];
        const ptrdiff_t out_us = out->linesize[1];
        const ptrdiff_t out_vs = out->linesize[2];

        for (int cy = cy_start; cy < cy_end; cy++) {
            int cy_prev = (cy > 0) ? (cy - 1) : 0;
            int cy_next = (cy + 1 < out_ch) ? (cy + 1) : (out_ch - 1);
            rp.cy = cy;
            dispatch_row_pair(
                s->simd, &rp,
                in_y + (size_t)(cy * 2) * in_ys,
                in_y + (size_t)(cy * 2 + 1) * in_ys,
                in_u + (size_t)cy_prev * in_us,
                in_u + (size_t)cy      * in_us,
                in_u + (size_t)cy_next * in_us,
                in_v ? (in_v + (size_t)cy_prev * in_vs) : NULL,
                in_v ? (in_v + (size_t)cy      * in_vs) : NULL,
                in_v ? (in_v + (size_t)cy_next * in_vs) : NULL,
                out_y + (size_t)(cy * 2) * out_ys,
                out_y + (size_t)(cy * 2 + 1) * out_ys,
                out_u + (size_t)cy * out_us,
                out_v ? (out_v + (size_t)cy * out_vs) : NULL);
        }
    } else {
        uint16_t *tbuf = s->scale_buf + (size_t)jobnr * s->scale_buf_stride;
        const size_t y_pad  = (size_t)((out_w + 16) & ~15);
        const size_t c_pad  = (size_t)((out_cw + 16) & ~15);
        uint16_t *ry0    = tbuf;
        uint16_t *ry1    = ry0 + y_pad;
        uint16_t *ru_p   = ry1 + y_pad;
        uint16_t *ru_c   = ru_p + c_pad;
        uint16_t *ru_n   = ru_c + c_pad;
        uint16_t *rv_p   = ru_n + c_pad;
        uint16_t *rv_c   = rv_p + c_pad;
        uint16_t *rv_n   = rv_c + c_pad;

        const int in_cw = (s->in_w + 1) >> 1;
        const int in_ch = (s->in_h + 1) >> 1;
        int cy_p0 = (cy_start > 0) ? (cy_start - 1) : 0;
        resample_chroma_row(in, t->in_fmt, in_cw, in_ch, out_cw, out_ch, cy_p0, ru_p, rv_p);
        resample_chroma_row(in, t->in_fmt, in_cw, in_ch, out_cw, out_ch, cy_start, ru_c, rv_c);

        for (int cy = cy_start; cy < cy_end; cy++) {
            int cy_next = (cy + 1 < out_ch) ? (cy + 1) : (out_ch - 1);
            resample_luma_row(in, t->in_fmt, s->in_w, s->in_h, out_w, out_h, cy * 2, ry0);
            resample_luma_row(in, t->in_fmt, s->in_w, s->in_h, out_w, out_h, cy * 2 + 1, ry1);
            resample_chroma_row(in, t->in_fmt, in_cw, in_ch, out_cw, out_ch, cy_next, ru_n, rv_n);

            rp.cy = cy;
            dispatch_row_pair(
                s->simd, &rp,
                (const uint8_t *)ry0, (const uint8_t *)ry1,
                (const uint8_t *)ru_p, (const uint8_t *)ru_c, (const uint8_t *)ru_n,
                (const uint8_t *)rv_p, (const uint8_t *)rv_c, (const uint8_t *)rv_n,
                out->data[0] + (size_t)(cy * 2) * out->linesize[0],
                out->data[0] + (size_t)(cy * 2 + 1) * out->linesize[0],
                out->data[1] + (size_t)cy * out->linesize[1],
                out->data[2] ? (out->data[2] + (size_t)cy * out->linesize[2]) : NULL);

            uint16_t *tmpu = ru_p; ru_p = ru_c; ru_c = ru_n; ru_n = tmpu;
            uint16_t *tmpv = rv_p; rv_p = rv_c; rv_c = rv_n; rv_n = tmpv;
        }
    }

    return 0;
}

/* ---- FFmpeg filter lifecycle ---- */

static const enum AVPixelFormat k_in_pix_fmts[] = {
    AV_PIX_FMT_YUV420P10LE,
    AV_PIX_FMT_P010LE,
    AV_PIX_FMT_YUV420P12LE,
    AV_PIX_FMT_YUV420P,
    AV_PIX_FMT_NV12,
    AV_PIX_FMT_NONE
};

static const enum AVPixelFormat k_out_pix_fmts[] = {
    AV_PIX_FMT_YUV420P,
    AV_PIX_FMT_NV12,
    AV_PIX_FMT_NONE
};

static av_cold int init(AVFilterContext *ctx)
{
    SiloTonemapContext *s = ctx->priv;
    int ret;

    ret = silo_ff_validate_options(ctx, &s->opt);
    if (ret < 0)
        return ret;

    ff_thread_once(&silo_fast_math_once, init_fast_math_tables);
    silo_color_state_init(&s->color_state);

    if (!s->format_str || !strcmp(s->format_str, "same") || !strcmp(s->format_str, "auto")) {
        s->out_fmt = AV_PIX_FMT_NONE;
    } else {
        s->out_fmt = av_get_pix_fmt(s->format_str);
        if (s->out_fmt != AV_PIX_FMT_YUV420P && s->out_fmt != AV_PIX_FMT_NV12) {
            av_log(ctx, AV_LOG_ERROR,
                   "Unsupported output format '%s' (supported: same, yuv420p, nv12)\n",
                   s->format_str);
            return AVERROR(EINVAL);
        }
    }

    s->chroma_fast = (s->opt.quality == SILO_QUALITY_FAST) ? 1 : 0;

    s->simd = SILO_SIMD_SCALAR;
#if defined(SILO_HAVE_X86_SIMD)
    {
        int flags = av_get_cpu_flags();
        if (flags & AV_CPU_FLAG_AVX512)
            s->simd = SILO_SIMD_AVX512;
        else if (flags & AV_CPU_FLAG_AVX2)
            s->simd = SILO_SIMD_AVX2;
    }
#elif defined(SILO_HAVE_NEON_SIMD)
    s->simd = SILO_SIMD_NEON;
#endif

    if (s->simd_override >= 0) {
        if (s->simd_override == SILO_SIMD_SCALAR)
            s->simd = SILO_SIMD_SCALAR;
#if defined(SILO_HAVE_X86_SIMD)
        else if (s->simd_override == SILO_SIMD_AVX2 && (av_get_cpu_flags() & AV_CPU_FLAG_AVX2))
            s->simd = SILO_SIMD_AVX2;
        else if (s->simd_override == SILO_SIMD_AVX512 && (av_get_cpu_flags() & AV_CPU_FLAG_AVX512))
            s->simd = SILO_SIMD_AVX512;
#elif defined(SILO_HAVE_NEON_SIMD)
        else if (s->simd_override == SILO_SIMD_NEON)
            s->simd = SILO_SIMD_NEON;
#endif
    }

    static const char *const simd_names[] = { "scalar", "AVX2", "AVX-512", "NEON" };
    int ny, nc;
    resolve_lut_dims(&s->opt, 0, NULL, &ny, &nc);
    av_log(ctx, AV_LOG_VERBOSE,
           "silo_tonemap: SIMD=%s lut=%dx%dx%d quality=%d chroma_fast=%d cosited=%d\n",
           simd_names[s->simd], ny, nc, nc, s->opt.quality, s->chroma_fast, s->cosited_chroma);

    return 0;
}

static av_cold void uninit(AVFilterContext *ctx)
{

    SiloTonemapContext *s = ctx->priv;
    for (int i = 0; i < SILO_LUT_CACHE_SLOTS; i++) {
        av_freep(&s->cache[i].lut64);
        s->cache[i].valid = 0;
        s->cache[i].lut64_elems = 0;
    }
    for (int i = 0; i < SILO_DOVI_LUT_SLOTS; i++) {
        av_freep(&s->dovi_pq_cache[i].lut64);
        s->dovi_pq_cache[i].valid = 0;
        s->dovi_pq_cache[i].n = 0;
    }
    free_mitchell_state(s);
    av_freep(&s->gamut_lut);
    s->gamut_lut_valid = 0;
    s->gamut_lut_hash  = 0;
    av_freep(&s->scale_buf);
}

static int query_formats(AVFilterContext *ctx)
{
    SiloTonemapContext *s = ctx->priv;
    AVFilterFormats *formats;
    int ret;

    formats = ff_make_format_list(k_in_pix_fmts);
    if ((ret = ff_formats_ref(formats, &ctx->inputs[0]->outcfg.formats)) < 0)
        return ret;

    if (s->out_fmt != AV_PIX_FMT_NONE)
        formats = ff_make_formats_list_singleton(s->out_fmt);
    else
        formats = ff_make_format_list(k_out_pix_fmts);
    if ((ret = ff_formats_ref(formats, &ctx->outputs[0]->incfg.formats)) < 0)
        return ret;

    if ((ret = ff_formats_ref(ff_all_color_spaces(), &ctx->inputs[0]->outcfg.color_spaces)) < 0)
        return ret;
    if ((ret = ff_formats_ref(ff_all_color_ranges(), &ctx->inputs[0]->outcfg.color_ranges)) < 0)
        return ret;

    formats = ff_make_formats_list_singleton(s->opt.matrix >= 0 ? s->opt.matrix : AVCOL_SPC_BT709);
    if ((ret = ff_formats_ref(formats, &ctx->outputs[0]->incfg.color_spaces)) < 0)
        return ret;

    formats = ff_make_formats_list_singleton(s->opt.range >= 0 ? s->opt.range : AVCOL_RANGE_MPEG);
    if ((ret = ff_formats_ref(formats, &ctx->outputs[0]->incfg.color_ranges)) < 0)
        return ret;

    return 0;
}

static int config_props(AVFilterLink *outlink)
{
    AVFilterContext *ctx = outlink->src;
    AVFilterLink *inlink = ctx->inputs[0];
    SiloTonemapContext *s = ctx->priv;

    int ret;

    s->in_w = inlink->w;
    s->in_h = inlink->h;
    ret = silo_ff_resolve_scale_dims(s->in_w, s->in_h, s->opt.out_w, s->opt.out_h, &s->out_w, &s->out_h);
    if (ret < 0) {
        av_log(ctx, AV_LOG_ERROR, "Invalid scale dimensions w=%d h=%d for input %dx%d\n",
               s->opt.out_w, s->opt.out_h, s->in_w, s->in_h);
        return ret;
    }
    s->scaled = (s->out_w != s->in_w || s->out_h != s->in_h);
    s->use_mitchell_scaled = (s->scaled && s->opt.quality != SILO_QUALITY_FAST);
    s->balanced = (s->use_mitchell_scaled && s->opt.quality == SILO_QUALITY_BALANCED);

    outlink->w = s->out_w;
    outlink->h = s->out_h;

    if (s->scaled && inlink->sample_aspect_ratio.num) {
        outlink->sample_aspect_ratio = av_mul_q(
            inlink->sample_aspect_ratio,
            (AVRational){ (int)((int64_t)s->in_w * s->out_h), (int)((int64_t)s->out_w * s->in_h) });
    } else {
        outlink->sample_aspect_ratio = inlink->sample_aspect_ratio;
    }

    free_mitchell_state(s);
    av_freep(&s->gamut_lut);
    s->gamut_lut_valid = 0;
    s->gamut_lut_hash  = 0;
    av_freep(&s->scale_buf);
    if (s->use_mitchell_scaled) {
        int nthreads = ff_filter_get_nb_threads(ctx);
        if (nthreads < 1) nthreads = 1;
        s->max_threads = nthreads;

        int out_cw = s->out_w >> 1;

        s->m_hy = mitchell_1d_create(s->in_w, s->out_w, 0.0f, s->balanced, 16384);
        s->m_vy = mitchell_1d_create(s->in_h, s->out_h, 0.0f, s->balanced, 16384);
        {
            const AVPixFmtDescriptor *idesc = av_pix_fmt_desc_get(inlink->format);
            s->in_depth = (idesc && idesc->comp[0].depth >= 8 && idesc->comp[0].depth <= 12) ? idesc->comp[0].depth : 8;
        }
        if (s->in_depth > 8) {
            s->m_hy_t = mitchell_1d_create(s->in_w, s->out_w, 0.0f, s->balanced, mitchell_qsum_h(s->in_depth));
            s->m_vy_t = mitchell_1d_create(s->in_h, s->out_h, 0.0f, s->balanced, mitchell_qsum_v(s->in_depth));
        }
        if (!s->m_hy || !s->m_vy || (s->in_depth > 8 && (!s->m_hy_t || !s->m_vy_t))) {
            free_mitchell_state(s);
            return AVERROR(ENOMEM);
        }
        ret = ensure_mitchell_chroma_plans(s, AVCHROMA_LOC_LEFT);
        if (ret < 0) {
            free_mitchell_state(s);
            return ret;
        }

        /* The full-height horizontal intermediates are allocated on first use (see
         * ensure_mitchell_hfirst_buffers); the vertical-first path never needs them. */
        s->m_tm_u_h  = av_malloc((size_t)out_cw   * (size_t)s->out_h * sizeof(int16_t));
        s->m_tm_v_h  = av_malloc((size_t)out_cw   * (size_t)s->out_h * sizeof(int16_t));
        if (!s->m_tm_u_h || !s->m_tm_v_h) {
            free_mitchell_state(s);
            return AVERROR(ENOMEM);
        }

        size_t p1_stride = (size_t)FFALIGN(s->in_w,  32) * 9 + 512;
        /* five output rows, one vertically filtered row, and phase-split scratch (three input rows) */
        size_t p2_stride = (size_t)FFALIGN(s->out_w, 32) * (2 + 3 * SILO_VFIRST_BAND) + (size_t)FFALIGN(s->in_w, 32) * 4 + 512;
        s->scale_buf_stride = FFMAX(p1_stride, p2_stride);
        s->scale_buf = av_calloc((size_t)nthreads, s->scale_buf_stride * sizeof(uint16_t));
        if (!s->scale_buf) {
            free_mitchell_state(s);
            return AVERROR(ENOMEM);
        }
    } else if (s->scaled) {
        int nthreads = ff_filter_get_nb_threads(ctx);
        if (nthreads < 1) nthreads = 1;
        s->max_threads = nthreads;
        size_t y_pad = (size_t)((s->out_w + 16) & ~15);
        size_t c_pad = (size_t)(((s->out_w >> 1) + 16) & ~15);
        s->scale_buf_stride = 2 * y_pad + 6 * c_pad;
        s->scale_buf = av_calloc((size_t)nthreads, s->scale_buf_stride * sizeof(uint16_t));
        if (!s->scale_buf)
            return AVERROR(ENOMEM);
    }

    av_frame_side_data_remove(&outlink->side_data, &outlink->nb_side_data,
                              AV_FRAME_DATA_MASTERING_DISPLAY_METADATA);
    av_frame_side_data_remove(&outlink->side_data, &outlink->nb_side_data,
                              AV_FRAME_DATA_CONTENT_LIGHT_LEVEL);
    av_frame_side_data_remove(&outlink->side_data, &outlink->nb_side_data,
                              AV_FRAME_DATA_DYNAMIC_HDR_PLUS);
    av_frame_side_data_remove(&outlink->side_data, &outlink->nb_side_data,
                              AV_FRAME_DATA_DOVI_METADATA);
    av_frame_side_data_remove(&outlink->side_data, &outlink->nb_side_data,
                              AV_FRAME_DATA_DOVI_RPU_BUFFER);

    return 0;
}

static int filter_frame(AVFilterLink *inlink, AVFrame *in)
{
    AVFilterContext *ctx = inlink->dst;
    AVFilterLink *outlink = ctx->outputs[0];
    SiloTonemapContext *s = ctx->priv;
    int ret;

    AVFrame *out = ff_get_video_buffer(outlink, outlink->w, outlink->h);
    if (!out) {
        av_frame_free(&in);
        return AVERROR(ENOMEM);
    }

    ret = av_frame_copy_props(out, in);
    if (ret < 0) {
        av_frame_free(&in);
        av_frame_free(&out);
        return ret;
    }

    SiloFrameColorDesc desc;
    silo_ff_extract_frame_color_desc(in, (enum AVPixelFormat)in->format, &s->opt, &desc);

    SiloLutCacheEntry *lut = NULL;
    ret = get_or_build_lut(ctx, &desc, &lut);
    if (ret < 0) {
        av_frame_free(&in);
        av_frame_free(&out);
        return ret;
    }

    int nb_threads = ff_filter_get_nb_threads(ctx);
    if (nb_threads < 1)
        nb_threads = 1;

    if (s->use_mitchell_scaled) {
        ret = ensure_mitchell_chroma_plans(s, in->chroma_location);
        if (ret < 0) {
            av_frame_free(&in);
            av_frame_free(&out);
            return ret;
        }

        MitchellScaleTask mtask;
        memset(&mtask, 0, sizeof(mtask));
        mtask.s             = s;
        mtask.in            = in;
        mtask.out           = out;
        mtask.lut           = lut;
        mtask.in_fmt        = (enum AVPixelFormat)in->format;
        mtask.out_fmt       = (enum AVPixelFormat)out->format;
        mtask.chroma_loc    = in->chroma_location;
        mtask.src_bit_depth = desc.src_bit_depth >= 8 ? desc.src_bit_depth : 10;
        mtask.h_shift       = 2 + mtask.src_bit_depth;
        mtask.h_round       = 1 << (mtask.h_shift - 1);
        mtask.max_q12       = ((1 << mtask.src_bit_depth) - 1) << (12 - mtask.src_bit_depth);
        get_chroma_shifts(in->chroma_location, &mtask.chroma_shift_x, &mtask.chroma_shift_y);

        int nj_cap = FFMIN(nb_threads, s->max_threads);
        if (nj_cap < 1) nj_cap = 1;

        if (lut->resolved.src_is_dovi_ipt && !s->balanced) {
            ret = ensure_cpu_gamut_lut(ctx, &lut->resolved);
            if (ret < 0) {
                av_frame_free(&in);
                av_frame_free(&out);
                return ret;
            }
            ret = ensure_cpu_dovi_buffers(s);
            if (ret < 0) {
                av_frame_free(&in);
                av_frame_free(&out);
                return ret;
            }
            ret = get_or_build_dovi_pq_lut(ctx, &lut->resolved, &mtask.dovi_pq_lut);
            if (ret < 0) {
                av_frame_free(&in);
                av_frame_free(&out);
                return ret;
            }
            compute_axis_map(&lut->resolved, mtask.dovi_pq_lut->n, mtask.dovi_pq_lut->n,
                             mtask.src_bit_depth, mtask.map);
            /* Q12 [0..4095] -> [0..N-1] axis map for PQ-BT.2020 R'G'B' -> SDR YCbCr 3D LUT */
            {
                const double max_sample = 4095.0;
                const double pow2_b     = 4096.0;
                const int dims[3]       = { lut->ny, lut->nc, lut->nc };
                for (int c = 0; c < 3; c++) {
                    double span = (double)(dims[c] - 1) * 32768.0 * (double)(1 << SILO_AXIS_SHIFT);
                    mtask.tm_map[c].scale_fx  = (int32_t)llround(span / max_sample);
                    mtask.tm_map[c].offset_fx = 1 << (SILO_AXIS_SHIFT - 1);
                    mtask.tm_map[c].max_fx    = (dims[c] - 1) * 32768 - 1;
                    double k16 = (double)(dims[c] - 1) * 512.0 * pow2_b / max_sample;
                    mtask.tm_map[c].k_u16     = (uint16_t)av_clip((int)llround(k16), 0, 65535);
                    mtask.tm_map[c].neg_off16 = 0;
                    mtask.tm_map[c].max_q9    = (uint16_t)((dims[c] - 1) * 512 - 1);
                    mtask.tm_map[c].shift_u16 = 4; /* 16 - 12 */
                }
            }
            int nj_in  = FFMIN(s->in_h,  nj_cap);
            int nj_out = FFMIN(s->out_h, nj_cap);
            ff_filter_execute(ctx, mitchell_dovi_pass1_lut_h_slice, &mtask, NULL, nj_in);
            ff_filter_execute(ctx, mitchell_dovi_pass2_v_tm_slice,  &mtask, NULL, nj_out);
        } else {
            /* Planar 10/12-bit input (software decode) takes the vertical-first path; packed and
             * 8-bit input, and very large reductions, keep the horizontal-first passes. */
            const int planar_16 = (mtask.in_fmt == AV_PIX_FMT_YUV420P10LE || mtask.in_fmt == AV_PIX_FMT_YUV420P12LE);
            const int vfirst = planar_16 && s->m_vy_t && s->m_vc_t && s->m_hy_t && s->m_hc_t &&
                               s->in_depth == mtask.src_bit_depth &&
                               s->m_vy_t->max_taps <= SILO_MITCHELL_MAX_VTAPS && s->m_vc_t->max_taps <= SILO_MITCHELL_MAX_VTAPS;
            /* Axis map for the scaled samples: the vertical-first path hands the LUT 14-bit samples
             * [0 .. 4 * max_q12], the horizontal-first path 12-bit ones [0 .. max_q12]. */
            const double max_sample = (double)(vfirst ? 4 * mtask.max_q12 : mtask.max_q12);
            const double pow2_b     = vfirst ? 16384.0 : 4096.0;
            const int dims[3]       = { lut->ny, lut->nc, lut->nc };
            for (int c = 0; c < 3; c++) {
                double span = (double)(dims[c] - 1) * 32768.0 * (double)(1 << SILO_AXIS_SHIFT);
                mtask.map[c].scale_fx  = (int32_t)llround((double)lut->resolved.lut_scale[c] * span / max_sample);
                mtask.map[c].offset_fx = (int32_t)llround((double)lut->resolved.lut_offset[c] * span) + (1 << (SILO_AXIS_SHIFT - 1));
                mtask.map[c].max_fx    = (dims[c] - 1) * 32768 - 1;

                double k16 = (double)lut->resolved.lut_scale[c] * (double)(dims[c] - 1) * 512.0 * pow2_b / max_sample;
                double nof = -(double)lut->resolved.lut_offset[c] * (double)(dims[c] - 1) * 512.0;
                if (nof > 0.5) nof -= 0.5; else nof = 0.0;
                mtask.map[c].k_u16     = (uint16_t)av_clip((int)llround(k16), 0, 65535);
                mtask.map[c].neg_off16 = (uint16_t)av_clip((int)llround(nof), 0, 65535);
                mtask.map[c].max_q9    = (uint16_t)((dims[c] - 1) * 512 - 1);
                mtask.map[c].shift_u16 = vfirst ? 2 : 4; /* 16 - sample bits */
            }
            int nj_p1 = FFMIN(s->in_h,  nj_cap);
            int nj_p2 = FFMIN(s->out_h, nj_cap);
            if (vfirst) {
                ff_filter_execute(ctx, mitchell_vfirst_tm_slice, &mtask, NULL, nj_p2);
            } else {
                ret = ensure_mitchell_hfirst_buffers(s, 1);
                if (ret < 0) {
                    av_frame_free(&in);
                    av_frame_free(&out);
                    return ret;
                }
                ff_filter_execute(ctx, mitchell_pass1_h_slice,    &mtask, NULL, nj_p1);
                ff_filter_execute(ctx, mitchell_pass2_v_tm_slice, &mtask, NULL, nj_p2);
            }
        }

        int nj_cv = FFMIN(s->out_h >> 1, nj_cap);
        ff_filter_execute(ctx, mitchell_pass3b_chroma_v_slice, &mtask, NULL, nj_cv);
    } else {
        TonemapSliceTask task;
        task.s              = s;
        task.in             = in;
        task.out            = out;
        task.lut            = lut;
        task.in_fmt         = (enum AVPixelFormat)in->format;
        task.out_fmt        = (enum AVPixelFormat)out->format;
        task.topleft_chroma = (in->chroma_location == AVCHROMA_LOC_TOPLEFT) ? 1 : 0;
        compute_axis_map(&lut->resolved, lut->ny, lut->nc, desc.src_bit_depth, task.map);

        int nb_jobs = s->scaled
            ? FFMIN(s->out_h >> 1, FFMIN(nb_threads, s->max_threads))
            : FFMIN(s->out_h >> 1, nb_threads * 4);
        if (nb_jobs < 1)
            nb_jobs = 1;

        ff_filter_execute(ctx, tonemap_slice, &task, NULL, nb_jobs);
    }

    silo_ff_update_output_frame_props(out, &s->opt);
    if (s->scaled) {
        out->sample_aspect_ratio = outlink->sample_aspect_ratio;
        out->crop_top = out->crop_bottom = out->crop_left = out->crop_right = 0;
    }
    out->chroma_location = AVCHROMA_LOC_LEFT;

    av_frame_free(&in);
    return ff_filter_frame(outlink, out);
}

#define OFFSET(x) offsetof(SiloTonemapContext, x)
static const AVOption silo_tonemap_options[] = {
    SILO_TONEMAP_COMMON_OPTIONS(SiloTonemapContext, opt),
    { "format", "Output pixel format (same, yuv420p, nv12)", OFFSET(format_str), AV_OPT_TYPE_STRING, { .str = "same" }, 0, 0, SILO_TONEMAP_OPT_FLAGS },
    { "cosited_chroma", "Use cosited [0.25, 0.5, 0.25] LEFT chroma downsampling in high/ultra quality", OFFSET(cosited_chroma), AV_OPT_TYPE_BOOL, { .i64 = 1 }, 0, 1, SILO_TONEMAP_OPT_FLAGS },
    { "simd", "Override SIMD backend (-1=auto, 0=scalar, 1=avx2, 2=avx512, 3=neon)", OFFSET(simd_override), AV_OPT_TYPE_INT, { .i64 = -1 }, -1, 3, SILO_TONEMAP_OPT_FLAGS },
    { NULL }
};

AVFILTER_DEFINE_CLASS(silo_tonemap);

static const AVFilterPad silo_tonemap_inputs[] = {
    {
        .name         = "default",
        .type         = AVMEDIA_TYPE_VIDEO,
        .filter_frame = filter_frame,
    },
};

static const AVFilterPad silo_tonemap_outputs[] = {
    {
        .name         = "default",
        .type         = AVMEDIA_TYPE_VIDEO,
        .config_props = config_props,
    },
};

const FFFilter ff_vf_silo_tonemap = {
    .p.name        = "silo_tonemap",
    .p.description = NULL_IF_CONFIG_SMALL("Silo SIMD HDR-to-SDR tone mapping"),
    .p.priv_class  = &silo_tonemap_class,
    .p.flags       = AVFILTER_FLAG_SLICE_THREADS,
    .priv_size     = sizeof(SiloTonemapContext),
    .init          = init,
    .uninit        = uninit,
    FILTER_INPUTS(silo_tonemap_inputs),
    FILTER_OUTPUTS(silo_tonemap_outputs),
    FILTER_QUERY_FUNC(query_formats),
};
