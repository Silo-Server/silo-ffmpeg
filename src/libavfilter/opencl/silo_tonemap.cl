/*
 * Silo unified OpenCL HDR-to-SDR tone mapping kernels.
 *
 * Portable across OpenCL 1.2 / 2.0 / 3.0 (Intel Arc NEO, NVIDIA, AMD, Apple):
 * - Does NOT require cl_khr_3d_image_writes or cl_khr_fp16.
 * - Generates N^3 RGBA16F 3D LUTs into a flat staging buffer (copied to image3d_t
 *   via clEnqueueCopyBufferToImage on cache miss).
 * - Applies 3D LUT using hardware trilinear image3d_t sampling in 2x2 quads,
 *   with optional fused area downscale (w/h) and optional 8x8 Bayer dithering.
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

#define SILO_SDR_WHITE_NITS    203.0f
#define SILO_EETF_LUT_SIZE     256
#define SILO_HUE_LUT_SIZE      256
#define SILO_DOVI_MAX_PIVOTS   9
#define SILO_DOVI_MAX_SEGMENTS 8

#define SILO_TRC_PQ            0
#define SILO_TRC_HLG           1
#define SILO_TRC_DOVI_IPT      2
#define SILO_TRC_BT709         3

#define SILO_GAMUT_PERCEPTUAL  0

#define SILO_OUT_TRC_BT1886    0
#define SILO_OUT_TRC_BT709     1
#define SILO_OUT_TRC_SRGB      2
#define SILO_OUT_TRC_GAMMA22   3

#define PQ_M1 (2610.0f / 16384.0f)
#define PQ_M2 (2523.0f / 32.0f)
#define PQ_C1 (3424.0f / 4096.0f)
#define PQ_C2 (2413.0f / 128.0f)
#define PQ_C3 (2392.0f / 128.0f)

#define HLG_A 0.17883277f
#define HLG_B 0.28466892f
#define HLG_C 0.55991073f

#ifndef M_PI_F
#define M_PI_F 3.14159265358979323846f
#endif

#define SILO_GAMUT_LUT_I 48
#define SILO_GAMUT_LUT_C 32
#define SILO_GAMUT_LUT_H 256

/* Must match SiloColorResolved in silo_color.h byte-for-byte */
typedef struct SiloDoviCompCL {
    int num_pivots;
    float pivots[SILO_DOVI_MAX_PIVOTS];
    uchar method[SILO_DOVI_MAX_SEGMENTS];
    uchar mmr_order[SILO_DOVI_MAX_SEGMENTS];
    float poly_coeffs[SILO_DOVI_MAX_SEGMENTS][3];
    float mmr_constant[SILO_DOVI_MAX_SEGMENTS];
    float mmr_coeffs[SILO_DOVI_MAX_SEGMENTS][3][7];
} SiloDoviCompCL;

typedef struct SiloDoviParamsCL {
    int active;
    int profile;
    int bl_full_range;
    int has_mmr;
    float source_min_pq;
    float source_max_pq;
    float l1_min_pq;
    float l1_max_pq;
    float l1_avg_pq;
    float ycc_to_rgb[3][3];
    float ycc_to_rgb_offset[3];
    float rgb_to_lms[3][3];
    SiloDoviCompCL comp[3];
} SiloDoviParamsCL;

typedef struct SiloColorResolvedCL {
    ulong hash;

    int src_trc;
    int src_is_dovi_ipt;
    int gamut_mode;
    int dst_trc;
    int need_tone_map;
    int need_gamut_map;
    int dovi_active;

    float yuv_to_rgb[3][3];
    float yuv_to_rgb_offset[3];

    float src_rgb_to_lms[3][3];
    float dst_lms_to_rgb[3][3];
    float dst_rgb_to_lms[3][3];
    float src_lms_to_rgb[3][3];

    float dovi_lms_to_bt2020[3][3];
    SiloDoviParamsCL dovi;

    float lut_min[3];
    float lut_max[3];
    float lut_scale[3];
    float lut_offset[3];

    float rgb_to_yuv[3][3];
    float rgb_to_yuv_offset[3];

    float src_luma_coeffs[3];
    float hlg_gamma;
    float hlg_black_lift;
    float hlg_peak_norm;

    float dst_min_norm;
    float dst_max_norm;
    float bt1886_inv_a;
    float bt1886_b;

    float tm_input_min_pq;
    float tm_input_max_pq;
    float tm_output_min_pq;
    float tm_output_max_pq;
    float tm_lut_scale;
    float tm_lut_offset;
    float eetf_lut[SILO_EETF_LUT_SIZE];

    float gamut_min_pq;
    float gamut_max_pq;
    float gamut_min_rgb;
    float gamut_max_rgb;
    float perceptual_deadzone;
    float perceptual_strength;
    float softclip_knee;
    float hue_max_c[SILO_HUE_LUT_SIZE];
    uint  _pad;
} SiloColorResolvedCL;

typedef char silo_abi_check_comp[(sizeof(SiloDoviCompCL) == 856) ? 1 : -1];
typedef char silo_abi_check_dovi[(sizeof(SiloDoviParamsCL) == 2688) ? 1 : -1];
typedef char silo_abi_check_resolved[(sizeof(SiloColorResolvedCL) == 5192) ? 1 : -1];

__constant float k_lms2ipt[9] = {
    0.4000f,  0.4000f,  0.2000f,
    4.4550f, -4.8510f,  0.3960f,
    0.8056f,  0.3572f, -1.1628f
};

__constant float k_ipt2lms[9] = {
    1.0f,  0.0975689f,  0.205226f,
    1.0f, -0.1138760f,  0.133217f,
    1.0f,  0.0326151f, -0.676887f
};

/* 8x8 ordered Bayer dither matrix normalized to [-0.5, +0.5) / 255 */
__constant uchar k_bayer8x8[64] = {
     0, 32,  8, 40,  2, 34, 10, 42,
    48, 16, 56, 24, 50, 18, 58, 26,
    12, 44,  4, 36, 14, 46,  6, 38,
    60, 28, 52, 20, 62, 30, 54, 22,
     3, 35, 11, 43,  1, 33,  9, 41,
    51, 19, 59, 27, 49, 17, 57, 25,
    15, 47,  7, 39, 13, 45,  5, 37,
    63, 31, 55, 23, 61, 29, 53, 21
};

/*
 * Use exp2(y * log2(x)) instead of pow(x, y): Intel IGC 2.34.x miscompiles
 * pow(x, y) under fast-math flags on Arc GPUs, collapsing output to 1.0.
 */
static inline float safe_pow(float x, float y)
{
    return (x > 0.0f) ? exp2(y * log2(x)) : 0.0f;
}

static inline float pq_eotf_10k(float x)
{
    x = clamp(x, 0.0f, 1.0f);
    float xp = safe_pow(x, 1.0f / PQ_M2);
    float num = fmax(xp - PQ_C1, 0.0f);
    float den = fmax(PQ_C2 - PQ_C3 * xp, 1e-12f);
    return safe_pow(num / den, 1.0f / PQ_M1);
}

static inline float pq_oetf_10k(float x)
{
    x = fmax(x, 0.0f);
    float xp = safe_pow(x, PQ_M1);
    float v = (PQ_C1 + PQ_C2 * xp) / (1.0f + PQ_C3 * xp);
    return safe_pow(fmax(v, 0.0f), PQ_M2);
}

static inline float3 mat3_mul_global(__global const float m[3][3], float3 v)
{
    return (float3)(
        m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z,
        m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
        m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z
    );
}

static inline float3 mat3_mul_const(__constant const float m[9], float3 v)
{
    return (float3)(
        m[0] * v.x + m[1] * v.y + m[2] * v.z,
        m[3] * v.x + m[4] * v.y + m[5] * v.z,
        m[6] * v.x + m[7] * v.y + m[8] * v.z
    );
}

static inline float3 rgb10k_to_ipt(__global const float rgb2lms[3][3], float3 rgb)
{
    float3 lms = mat3_mul_global(rgb2lms, rgb);
    float3 lmspq = (float3)(
        pq_oetf_10k(lms.x),
        pq_oetf_10k(lms.y),
        pq_oetf_10k(lms.z)
    );
    return mat3_mul_const(k_lms2ipt, lmspq);
}

static inline float3 ipt_to_rgb10k(__global const float lms2rgb[3][3], float3 ipt)
{
    float3 lmspq = mat3_mul_const(k_ipt2lms, ipt);
    float3 lms = (float3)(
        pq_eotf_10k(lmspq.x),
        pq_eotf_10k(lmspq.y),
        pq_eotf_10k(lmspq.z)
    );
    return mat3_mul_global(lms2rgb, lms);
}

static inline float eval_eetf_lut(__global const SiloColorResolvedCL *r, float x_pq)
{
    float u = clamp(fma(x_pq, r->tm_lut_scale, r->tm_lut_offset), 0.0f, 1.0f);
    float f = u * (float)(SILO_EETF_LUT_SIZE - 1);
    int idx = (int)f;
    if (idx >= SILO_EETF_LUT_SIZE - 1)
        return r->eetf_lut[SILO_EETF_LUT_SIZE - 1];
    float frac = f - (float)idx;
    return mix(r->eetf_lut[idx], r->eetf_lut[idx + 1], frac);
}

static inline float eval_hue_max_c(__global const SiloColorResolvedCL *r, float hue)
{
    float u = fma(hue, 0.5f / M_PI_F, 0.5f);
    u = u - floor(u);
    float f = u * (float)(SILO_HUE_LUT_SIZE - 1);
    int idx = (int)f;
    if (idx >= SILO_HUE_LUT_SIZE - 1)
        return r->hue_max_c[SILO_HUE_LUT_SIZE - 1];
    float frac = f - (float)idx;
    return mix(r->hue_max_c[idx], r->hue_max_c[idx + 1], frac);
}

static inline float softclip_val(float value, float source, float target, float knee)
{
    if (target <= 0.0f)
        return 0.0f;
    float peak = source / target;
    float x = fmin(value / target, peak);
    if (x <= knee || peak <= 1.0f)
        return value;
    float a = -knee * knee * (peak - 1.0f) / fmax(knee * knee - 2.0f * knee + peak, 1e-6f);
    float b = (knee * knee - 2.0f * knee * peak + peak) / fmax(peak - 1.0f, 1e-6f);
    float sc = (b * b + 2.0f * b * knee + knee * knee) / fmax(b - a, 1e-6f);
    return sc * (x + a) / fmax(x + b, 1e-6f) * target;
}

static inline float smoothstep_cl(float e0, float e1, float x)
{
    if (e0 == e1)
        return (x < e0) ? 0.0f : 1.0f;
    float t = clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

static inline float3 eval_dovi_reshape(__global const SiloDoviParamsCL *dv, float3 sig)
{
    float in_arr[3] = {
        clamp(sig.x, 0.0f, 1.0f),
        clamp(sig.y, 0.0f, 1.0f),
        clamp(sig.z, 0.0f, 1.0f)
    };
    float out_arr[3];

    for (int c = 0; c < 3; c++) {
        __global const SiloDoviCompCL *comp = &dv->comp[c];
        int np = comp->num_pivots;
        if (np < 2) {
            out_arr[c] = in_arr[c];
            continue;
        }
        float s = in_arr[c];
        int seg = 0;
        for (int i = 1; i < np - 1; i++) {
            if (s >= comp->pivots[i])
                seg = i;
        }
        float out_v;
        if (comp->method[seg] == 0) {
            out_v = fma(fma(comp->poly_coeffs[seg][2], s, comp->poly_coeffs[seg][1]),
                        s, comp->poly_coeffs[seg][0]);
        } else {
            int order = (int)comp->mmr_order[seg];
            float r0 = in_arr[0], r1 = in_arr[1], r2 = in_arr[2];
            float rr0 = r0 * r1;
            float rr1 = r0 * r2;
            float rr2 = r1 * r2;
            float rr3 = rr0 * r2;
            float v0 = r0, v1 = r1, v2 = r2;
            float w0 = rr0, w1 = rr1, w2 = rr2, w3 = rr3;
            out_v = comp->mmr_constant[seg];
            for (int j = 0; j < order && j < 3; j++) {
                out_v += comp->mmr_coeffs[seg][j][0] * v0 +
                         comp->mmr_coeffs[seg][j][1] * v1 +
                         comp->mmr_coeffs[seg][j][2] * v2 +
                         comp->mmr_coeffs[seg][j][3] * w0 +
                         comp->mmr_coeffs[seg][j][4] * w1 +
                         comp->mmr_coeffs[seg][j][5] * w2 +
                         comp->mmr_coeffs[seg][j][6] * w3;
                v0 *= r0; v1 *= r1; v2 *= r2;
                w0 *= rr0; w1 *= rr1; w2 *= rr2; w3 *= rr3;
            }
        }
        out_arr[c] = clamp(out_v, comp->pivots[0], comp->pivots[np - 1]);
    }
    return (float3)(out_arr[0], out_arr[1], out_arr[2]);
}

/* Portable IEEE 754 binary32 -> binary16 (round-to-nearest-even), zero fp16 extension dependency */
static inline ushort f32_to_f16(float f)
{
    uint x = as_uint(f);
    uint sign = (x >> 16) & 0x8000u;
    int exp_v = (int)((x >> 23) & 0xFFu) - 127 + 15;
    uint mant = x & 0x7FFFFFu;

    if (exp_v <= 0) {
        if (exp_v < -10)
            return (ushort)sign;
        mant = (mant | 0x800000u) >> (1 - exp_v);
        return (ushort)(sign | ((mant + 0x1000u) >> 13));
    } else if (exp_v >= 31) {
        return (ushort)(sign | 0x7BFFu);
    }
    uint rounded = mant + 0x1000u + ((mant >> 13) & 1u) - 1u;
    if (rounded >= 0x800000u) {
        rounded = 0u;
        exp_v++;
        if (exp_v >= 31)
            return (ushort)(sign | 0x7BFFu);
    }
    return (ushort)(sign | ((uint)exp_v << 10) | (rounded >> 13));
}

/* ---- Samplers for 3D LUT and 2D source images ---- */
__constant sampler_t lut_sampler =
    CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;

__constant sampler_t linear_sampler =
    CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;

__constant sampler_t nearest_sampler =
    CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_NEAREST;

/* Round toward zero to half float (tone-mapped values in [0, 1]; the reference keeps them in a
 * 16-bit float target, which truncates). */
static inline ushort f32_to_f16_rtz(float f)
{
    return f32_to_f16(as_float(as_uint(f) & 0xFFFFE000u));
}

static inline ushort f32_to_u16(float f)
{
    float c = clamp(f, 0.0f, 1.0f) * 65535.0f;
    return (ushort)(int)(c + 0.5f);
}

static inline float3 eval_from_lms10k_cl(__global const SiloColorResolvedCL *r,
                                         float3 lms10k,
                                         __read_only image3d_t gamut_lut)
{
    float3 lmspq = (float3)(
        pq_oetf_10k(lms10k.x),
        pq_oetf_10k(lms10k.y),
        pq_oetf_10k(lms10k.z)
    );
    float3 ipt = mat3_mul_const(k_lms2ipt, lmspq);

    if (r->need_tone_map) {
        float i_orig = ipt.x;
        float i_new = eval_eetf_lut(r, i_orig);
        ipt.x = i_new;

        float h_orig = fma(fma(i_orig, i_orig, -6.0f * i_orig), i_orig, 9.0f * i_orig);
        float h_new  = fma(fma(i_new,  i_new,  -6.0f * i_new),  i_new,  9.0f * i_new);
        float sat = 1.0f;
        if (i_new > 1e-6f && h_orig > 1e-6f)
            sat = fmin(i_orig / i_new, h_new / h_orig);
        else if (i_new <= 1e-6f)
            sat = 0.0f;
        ipt.y *= sat;
        ipt.z *= sat;
    }

    float3 dst_rgb10k;
    if (r->need_gamut_map && r->gamut_mode == SILO_GAMUT_PERCEPTUAL) {
        float rng = fmax(r->gamut_max_pq - r->gamut_min_pq, 1e-6f);
        float C = sqrt(ipt.y * ipt.y + ipt.z * ipt.z);
        float h = (C > 1e-7f) ? atan2(ipt.z, ipt.y) : 0.0f;
        float uI = clamp((ipt.x - r->gamut_min_pq) / rng, 0.0f, 1.0f);
        float uC = clamp(2.0f * C, 0.0f, 1.0f);
        float uH = clamp(fma(h, 0.5f / M_PI_F, 0.5f), 0.0f, 1.0f);

        float tx = fma(uI, (float)(SILO_GAMUT_LUT_I - 1) / (float)SILO_GAMUT_LUT_I, 0.5f / (float)SILO_GAMUT_LUT_I);
        float ty = fma(uC, (float)(SILO_GAMUT_LUT_C - 1) / (float)SILO_GAMUT_LUT_C, 0.5f / (float)SILO_GAMUT_LUT_C);
        float tz = fma(uH, (float)(SILO_GAMUT_LUT_H - 1) / (float)SILO_GAMUT_LUT_H, 0.5f / (float)SILO_GAMUT_LUT_H);
        float4 g = read_imagef(gamut_lut, lut_sampler, (float4)(tx, ty, tz, 0.0f));
        ipt = (float3)(g.x, g.y - (32768.0f / 65535.0f), g.z - (32768.0f / 65535.0f));
        dst_rgb10k = ipt_to_rgb10k(r->dst_lms_to_rgb, ipt);
    } else {
        dst_rgb10k = ipt_to_rgb10k(r->dst_lms_to_rgb, ipt);
    }

    const float k10k_to_sdr = 10000.0f / SILO_SDR_WHITE_NITS;
    float lin_arr[3] = {
        dst_rgb10k.x * k10k_to_sdr,
        dst_rgb10k.y * k10k_to_sdr,
        dst_rgb10k.z * k10k_to_sdr
    };
    float out_arr[3];
    float inv_dst_span = 1.0f / fmax(r->dst_max_norm - r->dst_min_norm, 1e-6f);
    for (int c = 0; c < 3; c++) {
        float lin = lin_arr[c];
        if (r->dst_trc == SILO_OUT_TRC_BT1886) {
            float v = clamp(lin, 0.0f, 1.0f);
            out_arr[c] = clamp(safe_pow(v * r->bt1886_inv_a, 1.0f / 2.4f) - r->bt1886_b, 0.0f, 1.0f);
        } else if (r->dst_trc == SILO_OUT_TRC_BT709) {
            float v = clamp((lin - r->dst_min_norm) * inv_dst_span, 0.0f, 1.0f);
            out_arr[c] = (v < 0.018f) ? (4.5f * v) : (1.099f * safe_pow(v, 0.45f) - 0.099f);
        } else if (r->dst_trc == SILO_OUT_TRC_SRGB) {
            float v = clamp((lin - r->dst_min_norm) * inv_dst_span, 0.0f, 1.0f);
            out_arr[c] = (v < 0.0031308f) ? (12.92f * v) : (1.055f * safe_pow(v, 1.0f / 2.4f) - 0.055f);
        } else {
            float v = clamp((lin - r->dst_min_norm) * inv_dst_span, 0.0f, 1.0f);
            out_arr[c] = safe_pow(v, 1.0f / 2.2f);
        }
    }

    float3 rgb_out = (float3)(out_arr[0], out_arr[1], out_arr[2]);
    float3 yuv = mat3_mul_global(r->rgb_to_yuv, rgb_out) +
                 (float3)(r->rgb_to_yuv_offset[0], r->rgb_to_yuv_offset[1], r->rgb_to_yuv_offset[2]);
    return clamp(yuv, 0.0f, 1.0f);
}

static inline float3 eval_ycbcr_cl(__global const SiloColorResolvedCL *r,
                                   __read_only image3d_t gamut_lut,
                                   float y_in, float cb_in, float cr_in)
{
    float3 sig = (float3)(y_in, cb_in, cr_in);
    float3 lms10k;

    if (r->src_is_dovi_ipt) {
        sig = eval_dovi_reshape(&r->dovi, sig);
        float3 lmspq_dv = mat3_mul_global(r->yuv_to_rgb, sig) +
                          (float3)(r->yuv_to_rgb_offset[0], r->yuv_to_rgb_offset[1], r->yuv_to_rgb_offset[2]);
        float3 lms_dv = (float3)(
            pq_eotf_10k(lmspq_dv.x),
            pq_eotf_10k(lmspq_dv.y),
            pq_eotf_10k(lmspq_dv.z)
        );
        float3 rgb_bt2020 = fmax(mat3_mul_global(r->dovi_lms_to_bt2020, lms_dv), (float3)(0.0f));
        lms10k = mat3_mul_global(r->src_rgb_to_lms, rgb_bt2020);
    } else {
        float3 rgb_nl = mat3_mul_global(r->yuv_to_rgb, sig) +
                        (float3)(r->yuv_to_rgb_offset[0], r->yuv_to_rgb_offset[1], r->yuv_to_rgb_offset[2]);
        float3 rgb10k;
        if (r->src_trc == SILO_TRC_PQ) {
            rgb10k = (float3)(
                pq_eotf_10k(rgb_nl.x),
                pq_eotf_10k(rgb_nl.y),
                pq_eotf_10k(rgb_nl.z)
            );
        } else if (r->src_trc == SILO_TRC_HLG) {
            float b = r->hlg_black_lift;
            float scale_b = 1.0f - b;
            float vr = fma(scale_b, fmax(rgb_nl.x, 0.0f), b);
            float vg = fma(scale_b, fmax(rgb_nl.y, 0.0f), b);
            float vb = fma(scale_b, fmax(rgb_nl.z, 0.0f), b);
            float er = ((vr <= 0.5f) ? (4.0f * vr * vr) : (exp((vr - HLG_C) / HLG_A) + HLG_B)) * (1.0f / 12.0f);
            float eg = ((vg <= 0.5f) ? (4.0f * vg * vg) : (exp((vg - HLG_C) / HLG_A) + HLG_B)) * (1.0f / 12.0f);
            float eb = ((vb <= 0.5f) ? (4.0f * vb * vb) : (exp((vb - HLG_C) / HLG_A) + HLG_B)) * (1.0f / 12.0f);
            float ys = fmax(r->src_luma_coeffs[0] * er +
                            r->src_luma_coeffs[1] * eg +
                            r->src_luma_coeffs[2] * eb, 0.0f);
            float ootf = r->hlg_peak_norm * safe_pow(ys, r->hlg_gamma - 1.0f) * (SILO_SDR_WHITE_NITS / 10000.0f);
            rgb10k = (float3)(er * ootf, eg * ootf, eb * ootf);
        } else {
            const float sdr_to_10k = SILO_SDR_WHITE_NITS / 10000.0f;
            rgb10k = (float3)(
                safe_pow(clamp(rgb_nl.x, 0.0f, 1.0f), 2.4f) * sdr_to_10k,
                safe_pow(clamp(rgb_nl.y, 0.0f, 1.0f), 2.4f) * sdr_to_10k,
                safe_pow(clamp(rgb_nl.z, 0.0f, 1.0f), 2.4f) * sdr_to_10k
            );
        }
        lms10k = mat3_mul_global(r->src_rgb_to_lms, rgb10k);
    }

    return eval_from_lms10k_cl(r, lms10k, gamut_lut);
}

/*
 * Generate 48x32x256 ICh perceptual gamut 3D LUT in flat RGBA16_UNORM staging buffer.
 * Layout matches clEnqueueCopyBufferToImage(width=48, height=32, depth=256):
 *   x = ii (I), y = ic (C), z = ih (h)
 */
__kernel void silo_gamut_lut_gen_cl(
    __global ushort4 *gamut_out,
    __global const SiloColorResolvedCL *r)
{
    int total = SILO_GAMUT_LUT_I * SILO_GAMUT_LUT_C * SILO_GAMUT_LUT_H;
    int idx = (int)get_global_id(0);
    if (idx >= total)
        return;

    int ic_plane = SILO_GAMUT_LUT_I * SILO_GAMUT_LUT_C;
    int ih = idx / ic_plane;
    int rem = idx - ih * ic_plane;
    int ic = rem / SILO_GAMUT_LUT_I;
    int ii = rem - ic * SILO_GAMUT_LUT_I;

    float I = mix(r->gamut_min_pq, r->gamut_max_pq, (float)ii / (float)(SILO_GAMUT_LUT_I - 1));
    float C = 0.5f * ((float)ic / (float)(SILO_GAMUT_LUT_C - 1));
    float h = -M_PI_F + 2.0f * M_PI_F * ((float)ih / (float)(SILO_GAMUT_LUT_H - 1));

    float3 ipt = (float3)(I, C * cos(h), C * sin(h));
    float maxC = eval_hue_max_c(r, h);

    float3 src_rgb = ipt_to_rgb10k(r->src_lms_to_rgb, ipt);
    float3 mapped  = rgb10k_to_ipt(r->dst_rgb_to_lms, src_rgb);

    float k = smoothstep_cl(r->perceptual_deadzone, 1.0f, C / maxC) * r->perceptual_strength;
    ipt = mix(ipt, mapped, k);

    float3 dst_rgb = ipt_to_rgb10k(r->dst_lms_to_rgb, ipt);
    float maxRGB = fmax(dst_rgb.x, fmax(dst_rgb.y, dst_rgb.z));
    dst_rgb.x = fmax(softclip_val(dst_rgb.x, maxRGB, r->gamut_max_rgb, r->softclip_knee), r->gamut_min_rgb);
    dst_rgb.y = fmax(softclip_val(dst_rgb.y, maxRGB, r->gamut_max_rgb, r->softclip_knee), r->gamut_min_rgb);
    dst_rgb.z = fmax(softclip_val(dst_rgb.z, maxRGB, r->gamut_max_rgb, r->softclip_knee), r->gamut_min_rgb);

    float3 out_ipt = rgb10k_to_ipt(r->dst_rgb_to_lms, dst_rgb);
    gamut_out[idx] = (ushort4)(
        f32_to_u16(out_ipt.x),
        f32_to_u16(out_ipt.y + (32768.0f / 65535.0f)),
        f32_to_u16(out_ipt.z + (32768.0f / 65535.0f)),
        (ushort)65535u);
}

/*
 * Generate M x M x M RGBA16F DV P5 reshaper -> PQ-encoded BT.2020 R'G'B' 3D LUT.
 * Layout: x = icb, y = icr, z = iy; texel = [R'_pq, G'_pq, B'_pq, 0].
 * Compact (<= 41^3 = 551 KB) so it stays L2-resident during 4K SLM horizontal pass.
 * Independent of per-frame L1 dynamic brightness so it caches across scenes.
 */
__kernel void silo_dovi_pq_lut_gen_cl(
    __global ushort4 *lut_out,
    __global const SiloColorResolvedCL *r,
    int lut_size)
{
    int total = lut_size * lut_size * lut_size;
    int idx = (int)get_global_id(0);
    if (idx >= total)
        return;

    int nn = lut_size * lut_size;
    int iy = idx / nn;
    int rem = idx - iy * nn;
    int icr = rem / lut_size;
    int icb = rem - icr * lut_size;

    float inv = 1.0f / (float)(lut_size - 1);
    float y_in  = mix(r->lut_min[0], r->lut_max[0], (float)iy  * inv);
    float cb_in = mix(r->lut_min[1], r->lut_max[1], (float)icb * inv);
    float cr_in = mix(r->lut_min[2], r->lut_max[2], (float)icr * inv);

    float3 sig = eval_dovi_reshape(&r->dovi, (float3)(y_in, cb_in, cr_in));
    float3 lmspq_dv = mat3_mul_global(r->yuv_to_rgb, sig) +
                      (float3)(r->yuv_to_rgb_offset[0], r->yuv_to_rgb_offset[1], r->yuv_to_rgb_offset[2]);
    float3 lms_dv = (float3)(
        pq_eotf_10k(lmspq_dv.x),
        pq_eotf_10k(lmspq_dv.y),
        pq_eotf_10k(lmspq_dv.z)
    );
    float3 rgb_lin = mat3_mul_global(r->dovi_lms_to_bt2020, lms_dv);
    float3 rgb_pq = (float3)(
        pq_oetf_10k(rgb_lin.x),
        pq_oetf_10k(rgb_lin.y),
        pq_oetf_10k(rgb_lin.z)
    );
    lut_out[idx] = (ushort4)(f32_to_f16(rgb_pq.x), f32_to_f16(rgb_pq.y), f32_to_f16(rgb_pq.z), (ushort)0);
}

/*
 * Generate N x N x N RGBA16F 3D LUT in flat staging buffer.
 * Layout matches clEnqueueCopyBufferToImage(width=N, height=N, depth=N):
 *   is_dovi_pq_rgb_in == 0: x = icb, y = icr, z = iy -> SDR [Y, Cb, Cr, 0]
 *   is_dovi_pq_rgb_in == 1: x = ig,  y = ib,  z = ir (PQ BT.2020 R'G'B') -> SDR [Y, Cb, Cr, 0]
 */
__kernel void silo_lut_gen_cl(
    __global ushort4 *lut_out,
    __global const SiloColorResolvedCL *r,
    __read_only image3d_t gamut_lut,
    int lut_size,
    int is_dovi_pq_rgb_in)
{
    int total = lut_size * lut_size * lut_size;
    int idx = (int)get_global_id(0);
    if (idx >= total)
        return;

    int nn = lut_size * lut_size;
    int iy = idx / nn;
    int rem = idx - iy * nn;
    int icr = rem / lut_size;
    int icb = rem - icr * lut_size;

    float inv = 1.0f / (float)(lut_size - 1);
    float3 yuv;
    if (is_dovi_pq_rgb_in) {
        float3 rgb10k = (float3)(
            pq_eotf_10k((float)iy  * inv),
            pq_eotf_10k((float)icb * inv),
            pq_eotf_10k((float)icr * inv)
        );
        float3 lms10k = mat3_mul_global(r->src_rgb_to_lms, rgb10k);
        yuv = eval_from_lms10k_cl(r, lms10k, gamut_lut);
    } else {
        float y_in  = mix(r->lut_min[0], r->lut_max[0], (float)iy  * inv);
        float cb_in = mix(r->lut_min[1], r->lut_max[1], (float)icb * inv);
        float cr_in = mix(r->lut_min[2], r->lut_max[2], (float)icr * inv);
        yuv = eval_ycbcr_cl(r, gamut_lut, y_in, cb_in, cr_in);
    }
    lut_out[idx] = (ushort4)(f32_to_f16_rtz(yuv.x), f32_to_f16_rtz(yuv.y), f32_to_f16_rtz(yuv.z), (ushort)0);
}

static inline float3 lookup_lut3d(__read_only image3d_t lut3d,
                                  float y_raw, float2 cbcr_raw,
                                  float4 tex_scale, float4 tex_offset)
{
    float y_t  = fma(y_raw,      tex_scale.x, tex_offset.x);
    float cb_t = fma(cbcr_raw.x, tex_scale.y, tex_offset.y);
    float cr_t = fma(cbcr_raw.y, tex_scale.z, tex_offset.z);
    return read_imagef(lut3d, lut_sampler, (float4)(cb_t, cr_t, y_t, 0.0f)).xyz;
}

static inline float bayer_dither(int x, int y)
{
    int b = (int)k_bayer8x8[((y & 7) << 3) | (x & 7)];
    return ((float)b * (1.0f / 64.0f) - (31.5f / 64.0f)) * (1.0f / 255.0f);
}

static inline float sample_y_area(__read_only image2d_t src_y,
                                  float u, float v, float du, float dv)
{
    float s0 = read_imagef(src_y, linear_sampler, (float2)(u - du, v - dv)).x;
    float s1 = read_imagef(src_y, linear_sampler, (float2)(u + du, v - dv)).x;
    float s2 = read_imagef(src_y, linear_sampler, (float2)(u - du, v + dv)).x;
    float s3 = read_imagef(src_y, linear_sampler, (float2)(u + du, v + dv)).x;
    return 0.25f * (s0 + s1 + s2 + s3);
}

/*
 * Fast 1:1 2x2-quad apply kernel: semi-planar input (P010/P016/NV12) -> NV12 output.
 */
__kernel void silo_apply_1to1_sp_to_sp(
    __write_only image2d_t dst_y,
    __write_only image2d_t dst_uv,
    __read_only  image2d_t src_y,
    __read_only  image2d_t src_uv,
    __read_only  image3d_t lut3d,
    float4 tex_scale,
    float4 tex_offset,
    float2 chroma_delta,
    int out_w,
    int out_h,
    int do_dither)
{
    int qi = (int)get_global_id(0);
    int qj = (int)get_global_id(1);
    int x = qi * 2;
    int y = qj * 2;
    if (x >= out_w || y >= out_h)
        return;

    float inv_w = 1.0f / (float)out_w;
    float inv_h = 1.0f / (float)out_h;

    float u0 = ((float)x + 0.5f) * inv_w + chroma_delta.x;
    float u1 = ((float)x + 1.5f) * inv_w + chroma_delta.x;
    float v0 = ((float)y + 0.5f) * inv_h + chroma_delta.y;
    float v1 = ((float)y + 1.5f) * inv_h + chroma_delta.y;

    float y00 = read_imagef(src_y, nearest_sampler, (int2)(x,     y    )).x;
    float y10 = read_imagef(src_y, nearest_sampler, (int2)(x + 1, y    )).x;
    float y01 = read_imagef(src_y, nearest_sampler, (int2)(x,     y + 1)).x;
    float y11 = read_imagef(src_y, nearest_sampler, (int2)(x + 1, y + 1)).x;

    float2 uv00 = read_imagef(src_uv, linear_sampler, (float2)(u0, v0)).xy;
    float2 uv10 = read_imagef(src_uv, linear_sampler, (float2)(u1, v0)).xy;
    float2 uv01 = read_imagef(src_uv, linear_sampler, (float2)(u0, v1)).xy;
    float2 uv11 = read_imagef(src_uv, linear_sampler, (float2)(u1, v1)).xy;

    float3 c00 = lookup_lut3d(lut3d, y00, uv00, tex_scale, tex_offset);
    float3 c10 = lookup_lut3d(lut3d, y10, uv10, tex_scale, tex_offset);
    float3 c01 = lookup_lut3d(lut3d, y01, uv01, tex_scale, tex_offset);
    float3 c11 = lookup_lut3d(lut3d, y11, uv11, tex_scale, tex_offset);

    float2 out_uv = 0.5f * (c00.yz + c01.yz);

    if (do_dither) {
        c00.x = clamp(c00.x + bayer_dither(x,     y    ), 0.0f, 1.0f);
        c10.x = clamp(c10.x + bayer_dither(x + 1, y    ), 0.0f, 1.0f);
        c01.x = clamp(c01.x + bayer_dither(x,     y + 1), 0.0f, 1.0f);
        c11.x = clamp(c11.x + bayer_dither(x + 1, y + 1), 0.0f, 1.0f);
        float dc = bayer_dither(qi, qj);
        out_uv = clamp(out_uv + (float2)(dc, dc), 0.0f, 1.0f);
    }

    write_imagef(dst_y, (int2)(x,     y    ), (float4)(c00.x, 0.0f, 0.0f, 1.0f));
    write_imagef(dst_y, (int2)(x + 1, y    ), (float4)(c10.x, 0.0f, 0.0f, 1.0f));
    write_imagef(dst_y, (int2)(x,     y + 1), (float4)(c01.x, 0.0f, 0.0f, 1.0f));
    write_imagef(dst_y, (int2)(x + 1, y + 1), (float4)(c11.x, 0.0f, 0.0f, 1.0f));
    write_imagef(dst_uv, (int2)(qi, qj), (float4)(out_uv.x, out_uv.y, 0.0f, 1.0f));
}

/*
 * Fast 1:1 2x2-quad apply kernel: planar input (YUV420P/YUV420P16) -> NV12 output.
 */
__kernel void silo_apply_1to1_p_to_sp(
    __write_only image2d_t dst_y,
    __write_only image2d_t dst_uv,
    __read_only  image2d_t src_y,
    __read_only  image2d_t src_u,
    __read_only  image2d_t src_v,
    __read_only  image3d_t lut3d,
    float4 tex_scale,
    float4 tex_offset,
    float2 chroma_delta,
    int out_w,
    int out_h,
    int do_dither)
{
    int qi = (int)get_global_id(0);
    int qj = (int)get_global_id(1);
    int x = qi * 2;
    int y = qj * 2;
    if (x >= out_w || y >= out_h)
        return;

    float inv_w = 1.0f / (float)out_w;
    float inv_h = 1.0f / (float)out_h;

    float u0 = ((float)x + 0.5f) * inv_w + chroma_delta.x;
    float u1 = ((float)x + 1.5f) * inv_w + chroma_delta.x;
    float v0 = ((float)y + 0.5f) * inv_h + chroma_delta.y;
    float v1 = ((float)y + 1.5f) * inv_h + chroma_delta.y;

    float y00 = read_imagef(src_y, nearest_sampler, (int2)(x,     y    )).x;
    float y10 = read_imagef(src_y, nearest_sampler, (int2)(x + 1, y    )).x;
    float y01 = read_imagef(src_y, nearest_sampler, (int2)(x,     y + 1)).x;
    float y11 = read_imagef(src_y, nearest_sampler, (int2)(x + 1, y + 1)).x;

    float2 uv00 = (float2)(read_imagef(src_u, linear_sampler, (float2)(u0, v0)).x,
                           read_imagef(src_v, linear_sampler, (float2)(u0, v0)).x);
    float2 uv10 = (float2)(read_imagef(src_u, linear_sampler, (float2)(u1, v0)).x,
                           read_imagef(src_v, linear_sampler, (float2)(u1, v0)).x);
    float2 uv01 = (float2)(read_imagef(src_u, linear_sampler, (float2)(u0, v1)).x,
                           read_imagef(src_v, linear_sampler, (float2)(u0, v1)).x);
    float2 uv11 = (float2)(read_imagef(src_u, linear_sampler, (float2)(u1, v1)).x,
                           read_imagef(src_v, linear_sampler, (float2)(u1, v1)).x);

    float3 c00 = lookup_lut3d(lut3d, y00, uv00, tex_scale, tex_offset);
    float3 c10 = lookup_lut3d(lut3d, y10, uv10, tex_scale, tex_offset);
    float3 c01 = lookup_lut3d(lut3d, y01, uv01, tex_scale, tex_offset);
    float3 c11 = lookup_lut3d(lut3d, y11, uv11, tex_scale, tex_offset);

    float2 out_uv = 0.5f * (c00.yz + c01.yz);

    if (do_dither) {
        c00.x = clamp(c00.x + bayer_dither(x,     y    ), 0.0f, 1.0f);
        c10.x = clamp(c10.x + bayer_dither(x + 1, y    ), 0.0f, 1.0f);
        c01.x = clamp(c01.x + bayer_dither(x,     y + 1), 0.0f, 1.0f);
        c11.x = clamp(c11.x + bayer_dither(x + 1, y + 1), 0.0f, 1.0f);
        float dc = bayer_dither(qi, qj);
        out_uv = clamp(out_uv + (float2)(dc, dc), 0.0f, 1.0f);
    }

    write_imagef(dst_y, (int2)(x,     y    ), (float4)(c00.x, 0.0f, 0.0f, 1.0f));
    write_imagef(dst_y, (int2)(x + 1, y    ), (float4)(c10.x, 0.0f, 0.0f, 1.0f));
    write_imagef(dst_y, (int2)(x,     y + 1), (float4)(c01.x, 0.0f, 0.0f, 1.0f));
    write_imagef(dst_y, (int2)(x + 1, y + 1), (float4)(c11.x, 0.0f, 0.0f, 1.0f));
    write_imagef(dst_uv, (int2)(qi, qj), (float4)(out_uv.x, out_uv.y, 0.0f, 1.0f));
}

/*
 * Fast 1:1 2x2-quad apply kernel: semi-planar input -> planar YUV420P output.
 */
__kernel void silo_apply_1to1_sp_to_p(
    __write_only image2d_t dst_y,
    __write_only image2d_t dst_u,
    __write_only image2d_t dst_v,
    __read_only  image2d_t src_y,
    __read_only  image2d_t src_uv,
    __read_only  image3d_t lut3d,
    float4 tex_scale,
    float4 tex_offset,
    float2 chroma_delta,
    int out_w,
    int out_h,
    int do_dither)
{
    int qi = (int)get_global_id(0);
    int qj = (int)get_global_id(1);
    int x = qi * 2;
    int y = qj * 2;
    if (x >= out_w || y >= out_h)
        return;

    float inv_w = 1.0f / (float)out_w;
    float inv_h = 1.0f / (float)out_h;

    float u0 = ((float)x + 0.5f) * inv_w + chroma_delta.x;
    float u1 = ((float)x + 1.5f) * inv_w + chroma_delta.x;
    float v0 = ((float)y + 0.5f) * inv_h + chroma_delta.y;
    float v1 = ((float)y + 1.5f) * inv_h + chroma_delta.y;

    float y00 = read_imagef(src_y, nearest_sampler, (int2)(x,     y    )).x;
    float y10 = read_imagef(src_y, nearest_sampler, (int2)(x + 1, y    )).x;
    float y01 = read_imagef(src_y, nearest_sampler, (int2)(x,     y + 1)).x;
    float y11 = read_imagef(src_y, nearest_sampler, (int2)(x + 1, y + 1)).x;

    float2 uv00 = read_imagef(src_uv, linear_sampler, (float2)(u0, v0)).xy;
    float2 uv10 = read_imagef(src_uv, linear_sampler, (float2)(u1, v0)).xy;
    float2 uv01 = read_imagef(src_uv, linear_sampler, (float2)(u0, v1)).xy;
    float2 uv11 = read_imagef(src_uv, linear_sampler, (float2)(u1, v1)).xy;

    float3 c00 = lookup_lut3d(lut3d, y00, uv00, tex_scale, tex_offset);
    float3 c10 = lookup_lut3d(lut3d, y10, uv10, tex_scale, tex_offset);
    float3 c01 = lookup_lut3d(lut3d, y01, uv01, tex_scale, tex_offset);
    float3 c11 = lookup_lut3d(lut3d, y11, uv11, tex_scale, tex_offset);

    float2 out_uv = 0.5f * (c00.yz + c01.yz);

    if (do_dither) {
        c00.x = clamp(c00.x + bayer_dither(x,     y    ), 0.0f, 1.0f);
        c10.x = clamp(c10.x + bayer_dither(x + 1, y    ), 0.0f, 1.0f);
        c01.x = clamp(c01.x + bayer_dither(x,     y + 1), 0.0f, 1.0f);
        c11.x = clamp(c11.x + bayer_dither(x + 1, y + 1), 0.0f, 1.0f);
        float dc = bayer_dither(qi, qj);
        out_uv = clamp(out_uv + (float2)(dc, dc), 0.0f, 1.0f);
    }

    write_imagef(dst_y, (int2)(x,     y    ), (float4)(c00.x, 0.0f, 0.0f, 1.0f));
    write_imagef(dst_y, (int2)(x + 1, y    ), (float4)(c10.x, 0.0f, 0.0f, 1.0f));
    write_imagef(dst_y, (int2)(x,     y + 1), (float4)(c01.x, 0.0f, 0.0f, 1.0f));
    write_imagef(dst_y, (int2)(x + 1, y + 1), (float4)(c11.x, 0.0f, 0.0f, 1.0f));
    write_imagef(dst_u, (int2)(qi, qj), (float4)(out_uv.x, 0.0f, 0.0f, 1.0f));
    write_imagef(dst_v, (int2)(qi, qj), (float4)(out_uv.y, 0.0f, 0.0f, 1.0f));
}

/*
 * Fast 1:1 2x2-quad apply kernel: planar input -> planar YUV420P output.
 */
__kernel void silo_apply_1to1_p_to_p(
    __write_only image2d_t dst_y,
    __write_only image2d_t dst_u,
    __write_only image2d_t dst_v,
    __read_only  image2d_t src_y,
    __read_only  image2d_t src_u,
    __read_only  image2d_t src_v,
    __read_only  image3d_t lut3d,
    float4 tex_scale,
    float4 tex_offset,
    float2 chroma_delta,
    int out_w,
    int out_h,
    int do_dither)
{
    int qi = (int)get_global_id(0);
    int qj = (int)get_global_id(1);
    int x = qi * 2;
    int y = qj * 2;
    if (x >= out_w || y >= out_h)
        return;

    float inv_w = 1.0f / (float)out_w;
    float inv_h = 1.0f / (float)out_h;

    float u0 = ((float)x + 0.5f) * inv_w + chroma_delta.x;
    float u1 = ((float)x + 1.5f) * inv_w + chroma_delta.x;
    float v0 = ((float)y + 0.5f) * inv_h + chroma_delta.y;
    float v1 = ((float)y + 1.5f) * inv_h + chroma_delta.y;

    float y00 = read_imagef(src_y, nearest_sampler, (int2)(x,     y    )).x;
    float y10 = read_imagef(src_y, nearest_sampler, (int2)(x + 1, y    )).x;
    float y01 = read_imagef(src_y, nearest_sampler, (int2)(x,     y + 1)).x;
    float y11 = read_imagef(src_y, nearest_sampler, (int2)(x + 1, y + 1)).x;

    float2 uv00 = (float2)(read_imagef(src_u, linear_sampler, (float2)(u0, v0)).x,
                           read_imagef(src_v, linear_sampler, (float2)(u0, v0)).x);
    float2 uv10 = (float2)(read_imagef(src_u, linear_sampler, (float2)(u1, v0)).x,
                           read_imagef(src_v, linear_sampler, (float2)(u1, v0)).x);
    float2 uv01 = (float2)(read_imagef(src_u, linear_sampler, (float2)(u0, v1)).x,
                           read_imagef(src_v, linear_sampler, (float2)(u0, v1)).x);
    float2 uv11 = (float2)(read_imagef(src_u, linear_sampler, (float2)(u1, v1)).x,
                           read_imagef(src_v, linear_sampler, (float2)(u1, v1)).x);

    float3 c00 = lookup_lut3d(lut3d, y00, uv00, tex_scale, tex_offset);
    float3 c10 = lookup_lut3d(lut3d, y10, uv10, tex_scale, tex_offset);
    float3 c01 = lookup_lut3d(lut3d, y01, uv01, tex_scale, tex_offset);
    float3 c11 = lookup_lut3d(lut3d, y11, uv11, tex_scale, tex_offset);

    float2 out_uv = 0.5f * (c00.yz + c01.yz);

    if (do_dither) {
        c00.x = clamp(c00.x + bayer_dither(x,     y    ), 0.0f, 1.0f);
        c10.x = clamp(c10.x + bayer_dither(x + 1, y    ), 0.0f, 1.0f);
        c01.x = clamp(c01.x + bayer_dither(x,     y + 1), 0.0f, 1.0f);
        c11.x = clamp(c11.x + bayer_dither(x + 1, y + 1), 0.0f, 1.0f);
        float dc = bayer_dither(qi, qj);
        out_uv = clamp(out_uv + (float2)(dc, dc), 0.0f, 1.0f);
    }

    write_imagef(dst_y, (int2)(x,     y    ), (float4)(c00.x, 0.0f, 0.0f, 1.0f));
    write_imagef(dst_y, (int2)(x + 1, y    ), (float4)(c10.x, 0.0f, 0.0f, 1.0f));
    write_imagef(dst_y, (int2)(x,     y + 1), (float4)(c01.x, 0.0f, 0.0f, 1.0f));
    write_imagef(dst_y, (int2)(x + 1, y + 1), (float4)(c11.x, 0.0f, 0.0f, 1.0f));
    write_imagef(dst_u, (int2)(qi, qj), (float4)(out_uv.x, 0.0f, 0.0f, 1.0f));
    write_imagef(dst_v, (int2)(qi, qj), (float4)(out_uv.y, 0.0f, 0.0f, 1.0f));
}

/*
 * Fused 4-tap area downscale + 3D LUT apply: semi-planar input -> NV12 output.
 */
__kernel void silo_apply_scale_sp_to_sp(
    __write_only image2d_t dst_y,
    __write_only image2d_t dst_uv,
    __read_only  image2d_t src_y,
    __read_only  image2d_t src_uv,
    __read_only  image3d_t lut3d,
    float4 tex_scale,
    float4 tex_offset,
    float2 chroma_delta,
    float2 tap_delta,
    int out_w,
    int out_h,
    int do_dither)
{
    int qi = (int)get_global_id(0);
    int qj = (int)get_global_id(1);
    int x = qi * 2;
    int y = qj * 2;
    if (x >= out_w || y >= out_h)
        return;

    float inv_w = 1.0f / (float)out_w;
    float inv_h = 1.0f / (float)out_h;

    float u0 = ((float)x + 0.5f) * inv_w;
    float u1 = ((float)x + 1.5f) * inv_w;
    float v0 = ((float)y + 0.5f) * inv_h;
    float v1 = ((float)y + 1.5f) * inv_h;

    float du = tap_delta.x;
    float dv = tap_delta.y;

    float y00, y10, y01, y11;
    if (du > 0.0f || dv > 0.0f) {
        y00 = sample_y_area(src_y, u0, v0, du, dv);
        y10 = sample_y_area(src_y, u1, v0, du, dv);
        y01 = sample_y_area(src_y, u0, v1, du, dv);
        y11 = sample_y_area(src_y, u1, v1, du, dv);
    } else {
        y00 = read_imagef(src_y, linear_sampler, (float2)(u0, v0)).x;
        y10 = read_imagef(src_y, linear_sampler, (float2)(u1, v0)).x;
        y01 = read_imagef(src_y, linear_sampler, (float2)(u0, v1)).x;
        y11 = read_imagef(src_y, linear_sampler, (float2)(u1, v1)).x;
    }

    float cu0 = u0 + chroma_delta.x;
    float cu1 = u1 + chroma_delta.x;
    float cv0 = v0 + chroma_delta.y;
    float cv1 = v1 + chroma_delta.y;

    float2 uv00 = read_imagef(src_uv, linear_sampler, (float2)(cu0, cv0)).xy;
    float2 uv10 = read_imagef(src_uv, linear_sampler, (float2)(cu1, cv0)).xy;
    float2 uv01 = read_imagef(src_uv, linear_sampler, (float2)(cu0, cv1)).xy;
    float2 uv11 = read_imagef(src_uv, linear_sampler, (float2)(cu1, cv1)).xy;

    float3 c00 = lookup_lut3d(lut3d, y00, uv00, tex_scale, tex_offset);
    float3 c10 = lookup_lut3d(lut3d, y10, uv10, tex_scale, tex_offset);
    float3 c01 = lookup_lut3d(lut3d, y01, uv01, tex_scale, tex_offset);
    float3 c11 = lookup_lut3d(lut3d, y11, uv11, tex_scale, tex_offset);

    float2 out_uv = 0.5f * (c00.yz + c01.yz);

    if (do_dither) {
        c00.x = clamp(c00.x + bayer_dither(x,     y    ), 0.0f, 1.0f);
        c10.x = clamp(c10.x + bayer_dither(x + 1, y    ), 0.0f, 1.0f);
        c01.x = clamp(c01.x + bayer_dither(x,     y + 1), 0.0f, 1.0f);
        c11.x = clamp(c11.x + bayer_dither(x + 1, y + 1), 0.0f, 1.0f);
        float dc = bayer_dither(qi, qj);
        out_uv = clamp(out_uv + (float2)(dc, dc), 0.0f, 1.0f);
    }

    write_imagef(dst_y, (int2)(x,     y    ), (float4)(c00.x, 0.0f, 0.0f, 1.0f));
    write_imagef(dst_y, (int2)(x + 1, y    ), (float4)(c10.x, 0.0f, 0.0f, 1.0f));
    write_imagef(dst_y, (int2)(x,     y + 1), (float4)(c01.x, 0.0f, 0.0f, 1.0f));
    write_imagef(dst_y, (int2)(x + 1, y + 1), (float4)(c11.x, 0.0f, 0.0f, 1.0f));
    write_imagef(dst_uv, (int2)(qi, qj), (float4)(out_uv.x, out_uv.y, 0.0f, 1.0f));
}

/*
 * Fused 4-tap area downscale + 3D LUT apply: planar input -> NV12 output.
 */
__kernel void silo_apply_scale_p_to_sp(
    __write_only image2d_t dst_y,
    __write_only image2d_t dst_uv,
    __read_only  image2d_t src_y,
    __read_only  image2d_t src_u,
    __read_only  image2d_t src_v,
    __read_only  image3d_t lut3d,
    float4 tex_scale,
    float4 tex_offset,
    float2 chroma_delta,
    float2 tap_delta,
    int out_w,
    int out_h,
    int do_dither)
{
    int qi = (int)get_global_id(0);
    int qj = (int)get_global_id(1);
    int x = qi * 2;
    int y = qj * 2;
    if (x >= out_w || y >= out_h)
        return;

    float inv_w = 1.0f / (float)out_w;
    float inv_h = 1.0f / (float)out_h;

    float u0 = ((float)x + 0.5f) * inv_w;
    float u1 = ((float)x + 1.5f) * inv_w;
    float v0 = ((float)y + 0.5f) * inv_h;
    float v1 = ((float)y + 1.5f) * inv_h;

    float du = tap_delta.x;
    float dv = tap_delta.y;

    float y00, y10, y01, y11;
    if (du > 0.0f || dv > 0.0f) {
        y00 = sample_y_area(src_y, u0, v0, du, dv);
        y10 = sample_y_area(src_y, u1, v0, du, dv);
        y01 = sample_y_area(src_y, u0, v1, du, dv);
        y11 = sample_y_area(src_y, u1, v1, du, dv);
    } else {
        y00 = read_imagef(src_y, linear_sampler, (float2)(u0, v0)).x;
        y10 = read_imagef(src_y, linear_sampler, (float2)(u1, v0)).x;
        y01 = read_imagef(src_y, linear_sampler, (float2)(u0, v1)).x;
        y11 = read_imagef(src_y, linear_sampler, (float2)(u1, v1)).x;
    }

    float cu0 = u0 + chroma_delta.x;
    float cu1 = u1 + chroma_delta.x;
    float cv0 = v0 + chroma_delta.y;
    float cv1 = v1 + chroma_delta.y;

    float2 uv00 = (float2)(read_imagef(src_u, linear_sampler, (float2)(cu0, cv0)).x,
                           read_imagef(src_v, linear_sampler, (float2)(cu0, cv0)).x);
    float2 uv10 = (float2)(read_imagef(src_u, linear_sampler, (float2)(cu1, cv0)).x,
                           read_imagef(src_v, linear_sampler, (float2)(cu1, cv0)).x);
    float2 uv01 = (float2)(read_imagef(src_u, linear_sampler, (float2)(cu0, cv1)).x,
                           read_imagef(src_v, linear_sampler, (float2)(cu0, cv1)).x);
    float2 uv11 = (float2)(read_imagef(src_u, linear_sampler, (float2)(cu1, cv1)).x,
                           read_imagef(src_v, linear_sampler, (float2)(cu1, cv1)).x);

    float3 c00 = lookup_lut3d(lut3d, y00, uv00, tex_scale, tex_offset);
    float3 c10 = lookup_lut3d(lut3d, y10, uv10, tex_scale, tex_offset);
    float3 c01 = lookup_lut3d(lut3d, y01, uv01, tex_scale, tex_offset);
    float3 c11 = lookup_lut3d(lut3d, y11, uv11, tex_scale, tex_offset);

    float2 out_uv = 0.5f * (c00.yz + c01.yz);

    if (do_dither) {
        c00.x = clamp(c00.x + bayer_dither(x,     y    ), 0.0f, 1.0f);
        c10.x = clamp(c10.x + bayer_dither(x + 1, y    ), 0.0f, 1.0f);
        c01.x = clamp(c01.x + bayer_dither(x,     y + 1), 0.0f, 1.0f);
        c11.x = clamp(c11.x + bayer_dither(x + 1, y + 1), 0.0f, 1.0f);
        float dc = bayer_dither(qi, qj);
        out_uv = clamp(out_uv + (float2)(dc, dc), 0.0f, 1.0f);
    }

    write_imagef(dst_y, (int2)(x,     y    ), (float4)(c00.x, 0.0f, 0.0f, 1.0f));
    write_imagef(dst_y, (int2)(x + 1, y    ), (float4)(c10.x, 0.0f, 0.0f, 1.0f));
    write_imagef(dst_y, (int2)(x,     y + 1), (float4)(c01.x, 0.0f, 0.0f, 1.0f));
    write_imagef(dst_y, (int2)(x + 1, y + 1), (float4)(c11.x, 0.0f, 0.0f, 1.0f));
    write_imagef(dst_uv, (int2)(qi, qj), (float4)(out_uv.x, out_uv.y, 0.0f, 1.0f));
}

/*
 * Fused 4-tap area downscale + 3D LUT apply: semi-planar input -> planar YUV420P output.
 */
__kernel void silo_apply_scale_sp_to_p(
    __write_only image2d_t dst_y,
    __write_only image2d_t dst_u,
    __write_only image2d_t dst_v,
    __read_only  image2d_t src_y,
    __read_only  image2d_t src_uv,
    __read_only  image3d_t lut3d,
    float4 tex_scale,
    float4 tex_offset,
    float2 chroma_delta,
    float2 tap_delta,
    int out_w,
    int out_h,
    int do_dither)
{
    int qi = (int)get_global_id(0);
    int qj = (int)get_global_id(1);
    int x = qi * 2;
    int y = qj * 2;
    if (x >= out_w || y >= out_h)
        return;

    float inv_w = 1.0f / (float)out_w;
    float inv_h = 1.0f / (float)out_h;

    float u0 = ((float)x + 0.5f) * inv_w;
    float u1 = ((float)x + 1.5f) * inv_w;
    float v0 = ((float)y + 0.5f) * inv_h;
    float v1 = ((float)y + 1.5f) * inv_h;

    float du = tap_delta.x;
    float dv = tap_delta.y;

    float y00, y10, y01, y11;
    if (du > 0.0f || dv > 0.0f) {
        y00 = sample_y_area(src_y, u0, v0, du, dv);
        y10 = sample_y_area(src_y, u1, v0, du, dv);
        y01 = sample_y_area(src_y, u0, v1, du, dv);
        y11 = sample_y_area(src_y, u1, v1, du, dv);
    } else {
        y00 = read_imagef(src_y, linear_sampler, (float2)(u0, v0)).x;
        y10 = read_imagef(src_y, linear_sampler, (float2)(u1, v0)).x;
        y01 = read_imagef(src_y, linear_sampler, (float2)(u0, v1)).x;
        y11 = read_imagef(src_y, linear_sampler, (float2)(u1, v1)).x;
    }

    float cu0 = u0 + chroma_delta.x;
    float cu1 = u1 + chroma_delta.x;
    float cv0 = v0 + chroma_delta.y;
    float cv1 = v1 + chroma_delta.y;

    float2 uv00 = read_imagef(src_uv, linear_sampler, (float2)(cu0, cv0)).xy;
    float2 uv10 = read_imagef(src_uv, linear_sampler, (float2)(cu1, cv0)).xy;
    float2 uv01 = read_imagef(src_uv, linear_sampler, (float2)(cu0, cv1)).xy;
    float2 uv11 = read_imagef(src_uv, linear_sampler, (float2)(cu1, cv1)).xy;

    float3 c00 = lookup_lut3d(lut3d, y00, uv00, tex_scale, tex_offset);
    float3 c10 = lookup_lut3d(lut3d, y10, uv10, tex_scale, tex_offset);
    float3 c01 = lookup_lut3d(lut3d, y01, uv01, tex_scale, tex_offset);
    float3 c11 = lookup_lut3d(lut3d, y11, uv11, tex_scale, tex_offset);

    float2 out_uv = 0.5f * (c00.yz + c01.yz);

    if (do_dither) {
        c00.x = clamp(c00.x + bayer_dither(x,     y    ), 0.0f, 1.0f);
        c10.x = clamp(c10.x + bayer_dither(x + 1, y    ), 0.0f, 1.0f);
        c01.x = clamp(c01.x + bayer_dither(x,     y + 1), 0.0f, 1.0f);
        c11.x = clamp(c11.x + bayer_dither(x + 1, y + 1), 0.0f, 1.0f);
        float dc = bayer_dither(qi, qj);
        out_uv = clamp(out_uv + (float2)(dc, dc), 0.0f, 1.0f);
    }

    write_imagef(dst_y, (int2)(x,     y    ), (float4)(c00.x, 0.0f, 0.0f, 1.0f));
    write_imagef(dst_y, (int2)(x + 1, y    ), (float4)(c10.x, 0.0f, 0.0f, 1.0f));
    write_imagef(dst_y, (int2)(x,     y + 1), (float4)(c01.x, 0.0f, 0.0f, 1.0f));
    write_imagef(dst_y, (int2)(x + 1, y + 1), (float4)(c11.x, 0.0f, 0.0f, 1.0f));
    write_imagef(dst_u, (int2)(qi, qj), (float4)(out_uv.x, 0.0f, 0.0f, 1.0f));
    write_imagef(dst_v, (int2)(qi, qj), (float4)(out_uv.y, 0.0f, 0.0f, 1.0f));
}

/*
 * Fused 4-tap area downscale + 3D LUT apply: planar input -> planar YUV420P output.
 */
__kernel void silo_apply_scale_p_to_p(
    __write_only image2d_t dst_y,
    __write_only image2d_t dst_u,
    __write_only image2d_t dst_v,
    __read_only  image2d_t src_y,
    __read_only  image2d_t src_u,
    __read_only  image2d_t src_v,
    __read_only  image3d_t lut3d,
    float4 tex_scale,
    float4 tex_offset,
    float2 chroma_delta,
    float2 tap_delta,
    int out_w,
    int out_h,
    int do_dither)
{
    int qi = (int)get_global_id(0);
    int qj = (int)get_global_id(1);
    int x = qi * 2;
    int y = qj * 2;
    if (x >= out_w || y >= out_h)
        return;

    float inv_w = 1.0f / (float)out_w;
    float inv_h = 1.0f / (float)out_h;

    float u0 = ((float)x + 0.5f) * inv_w;
    float u1 = ((float)x + 1.5f) * inv_w;
    float v0 = ((float)y + 0.5f) * inv_h;
    float v1 = ((float)y + 1.5f) * inv_h;

    float du = tap_delta.x;
    float dv = tap_delta.y;

    float y00, y10, y01, y11;
    if (du > 0.0f || dv > 0.0f) {
        y00 = sample_y_area(src_y, u0, v0, du, dv);
        y10 = sample_y_area(src_y, u1, v0, du, dv);
        y01 = sample_y_area(src_y, u0, v1, du, dv);
        y11 = sample_y_area(src_y, u1, v1, du, dv);
    } else {
        y00 = read_imagef(src_y, linear_sampler, (float2)(u0, v0)).x;
        y10 = read_imagef(src_y, linear_sampler, (float2)(u1, v0)).x;
        y01 = read_imagef(src_y, linear_sampler, (float2)(u0, v1)).x;
        y11 = read_imagef(src_y, linear_sampler, (float2)(u1, v1)).x;
    }

    float cu0 = u0 + chroma_delta.x;
    float cu1 = u1 + chroma_delta.x;
    float cv0 = v0 + chroma_delta.y;
    float cv1 = v1 + chroma_delta.y;

    float2 uv00 = (float2)(read_imagef(src_u, linear_sampler, (float2)(cu0, cv0)).x,
                           read_imagef(src_v, linear_sampler, (float2)(cu0, cv0)).x);
    float2 uv10 = (float2)(read_imagef(src_u, linear_sampler, (float2)(cu1, cv0)).x,
                           read_imagef(src_v, linear_sampler, (float2)(cu1, cv0)).x);
    float2 uv01 = (float2)(read_imagef(src_u, linear_sampler, (float2)(cu0, cv1)).x,
                           read_imagef(src_v, linear_sampler, (float2)(cu0, cv1)).x);
    float2 uv11 = (float2)(read_imagef(src_u, linear_sampler, (float2)(cu1, cv1)).x,
                           read_imagef(src_v, linear_sampler, (float2)(cu1, cv1)).x);

    float3 c00 = lookup_lut3d(lut3d, y00, uv00, tex_scale, tex_offset);
    float3 c10 = lookup_lut3d(lut3d, y10, uv10, tex_scale, tex_offset);
    float3 c01 = lookup_lut3d(lut3d, y01, uv01, tex_scale, tex_offset);
    float3 c11 = lookup_lut3d(lut3d, y11, uv11, tex_scale, tex_offset);

    float2 out_uv = 0.5f * (c00.yz + c01.yz);

    if (do_dither) {
        c00.x = clamp(c00.x + bayer_dither(x,     y    ), 0.0f, 1.0f);
        c10.x = clamp(c10.x + bayer_dither(x + 1, y    ), 0.0f, 1.0f);
        c01.x = clamp(c01.x + bayer_dither(x,     y + 1), 0.0f, 1.0f);
        c11.x = clamp(c11.x + bayer_dither(x + 1, y + 1), 0.0f, 1.0f);
        float dc = bayer_dither(qi, qj);
        out_uv = clamp(out_uv + (float2)(dc, dc), 0.0f, 1.0f);
    }

    write_imagef(dst_y, (int2)(x,     y    ), (float4)(c00.x, 0.0f, 0.0f, 1.0f));
    write_imagef(dst_y, (int2)(x + 1, y    ), (float4)(c10.x, 0.0f, 0.0f, 1.0f));
    write_imagef(dst_y, (int2)(x,     y + 1), (float4)(c01.x, 0.0f, 0.0f, 1.0f));
    write_imagef(dst_y, (int2)(x + 1, y + 1), (float4)(c11.x, 0.0f, 0.0f, 1.0f));
    write_imagef(dst_u, (int2)(qi, qj), (float4)(out_uv.x, 0.0f, 0.0f, 1.0f));
    write_imagef(dst_v, (int2)(qi, qj), (float4)(out_uv.y, 0.0f, 0.0f, 1.0f));
}

/* ============================================================================
 * High-speed Separable Hardware-Bilinear-Pair Mitchell-Netravali 4:4:4 +
 * 65^3 Perceptual-Gamut 3D-LUT + Fused 7x8 Mitchell 4:2:0 Chroma
 * (plus SLM-tiled 41^3 L2-resident DV P5 -> PQ-BT.2020 scaling)
 * ============================================================================ */

/*
 * 4-rows-per-thread Horizontal Mitchell using CPU-precomputed hardware-bilinear
 * tap pairs (2x fewer texture fetches, 2D-tiled CL_HALF_FLOAT output, zero GPU
 * polynomial weight evaluation).
 */
__kernel void silo_mitchell_h_y_cl(
    __read_only  image2d_t src_y,
    __write_only image2d_t dst_hy,
    __global const int2   *spans,
    __global const float2 *taps,
    int in_h, int out_w)
{
    int ox = (int)get_global_id(0);
    int y0 = (int)get_global_id(1) * 4;
    if (ox >= out_w || y0 >= in_h)
        return;

    int2 sp = spans[ox];
    float inv_h = 1.0f / (float)in_h;
    float v0 = ((float)y0 + 0.5f) * inv_h;
    float v1 = ((float)(y0 + 1) + 0.5f) * inv_h;
    float v2 = ((float)(y0 + 2) + 0.5f) * inv_h;
    float v3 = ((float)(y0 + 3) + 0.5f) * inv_h;

    float4 sum = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
    for (int k = 0; k < sp.y; k++) {
        float2 t = taps[sp.x + k];
        float u = t.x;
        float w = t.y;
        sum.x = fma(w, read_imagef(src_y, linear_sampler, (float2)(u, v0)).x, sum.x);
        sum.y = fma(w, read_imagef(src_y, linear_sampler, (float2)(u, v1)).x, sum.y);
        sum.z = fma(w, read_imagef(src_y, linear_sampler, (float2)(u, v2)).x, sum.z);
        sum.w = fma(w, read_imagef(src_y, linear_sampler, (float2)(u, v3)).x, sum.w);
    }

    write_imagef(dst_hy, (int2)(ox, y0), (float4)(sum.x, 0.0f, 0.0f, 1.0f));
    if (y0 + 1 < in_h)
        write_imagef(dst_hy, (int2)(ox, y0 + 1), (float4)(sum.y, 0.0f, 0.0f, 1.0f));
    if (y0 + 2 < in_h)
        write_imagef(dst_hy, (int2)(ox, y0 + 2), (float4)(sum.z, 0.0f, 0.0f, 1.0f));
    if (y0 + 3 < in_h)
        write_imagef(dst_hy, (int2)(ox, y0 + 3), (float4)(sum.w, 0.0f, 0.0f, 1.0f));
}

__kernel void silo_mitchell_h_uv_sp_cl(
    __read_only  image2d_t src_uv,
    __write_only image2d_t dst_huv,
    __global const int2   *spans,
    __global const float2 *taps,
    int in_ch, int out_w)
{
    int ox  = (int)get_global_id(0);
    int cy0 = (int)get_global_id(1) * 4;
    if (ox >= out_w || cy0 >= in_ch)
        return;

    int2 sp = spans[ox];
    float inv_ch = 1.0f / (float)in_ch;
    float v0 = ((float)cy0 + 0.5f) * inv_ch;
    float v1 = ((float)(cy0 + 1) + 0.5f) * inv_ch;
    float v2 = ((float)(cy0 + 2) + 0.5f) * inv_ch;
    float v3 = ((float)(cy0 + 3) + 0.5f) * inv_ch;

    float2 s0 = (float2)(0.0f, 0.0f);
    float2 s1 = (float2)(0.0f, 0.0f);
    float2 s2 = (float2)(0.0f, 0.0f);
    float2 s3 = (float2)(0.0f, 0.0f);
    for (int k = 0; k < sp.y; k++) {
        float2 t = taps[sp.x + k];
        float u = t.x;
        float2 wv = (float2)(t.y, t.y);
        s0 = fma(wv, read_imagef(src_uv, linear_sampler, (float2)(u, v0)).xy, s0);
        s1 = fma(wv, read_imagef(src_uv, linear_sampler, (float2)(u, v1)).xy, s1);
        s2 = fma(wv, read_imagef(src_uv, linear_sampler, (float2)(u, v2)).xy, s2);
        s3 = fma(wv, read_imagef(src_uv, linear_sampler, (float2)(u, v3)).xy, s3);
    }

    write_imagef(dst_huv, (int2)(ox, cy0), (float4)(s0.x, s0.y, 0.0f, 1.0f));
    if (cy0 + 1 < in_ch)
        write_imagef(dst_huv, (int2)(ox, cy0 + 1), (float4)(s1.x, s1.y, 0.0f, 1.0f));
    if (cy0 + 2 < in_ch)
        write_imagef(dst_huv, (int2)(ox, cy0 + 2), (float4)(s2.x, s2.y, 0.0f, 1.0f));
    if (cy0 + 3 < in_ch)
        write_imagef(dst_huv, (int2)(ox, cy0 + 3), (float4)(s3.x, s3.y, 0.0f, 1.0f));
}

__kernel void silo_mitchell_h_uv_p_cl(
    __read_only  image2d_t src_u,
    __read_only  image2d_t src_v,
    __write_only image2d_t dst_huv,
    __global const int2   *spans,
    __global const float2 *taps,
    int in_ch, int out_w)
{
    int ox  = (int)get_global_id(0);
    int cy0 = (int)get_global_id(1) * 4;
    if (ox >= out_w || cy0 >= in_ch)
        return;

    int2 sp = spans[ox];
    float inv_ch = 1.0f / (float)in_ch;
    float v0 = ((float)cy0 + 0.5f) * inv_ch;
    float v1 = ((float)(cy0 + 1) + 0.5f) * inv_ch;
    float v2 = ((float)(cy0 + 2) + 0.5f) * inv_ch;
    float v3 = ((float)(cy0 + 3) + 0.5f) * inv_ch;

    float2 s0 = (float2)(0.0f, 0.0f);
    float2 s1 = (float2)(0.0f, 0.0f);
    float2 s2 = (float2)(0.0f, 0.0f);
    float2 s3 = (float2)(0.0f, 0.0f);
    for (int k = 0; k < sp.y; k++) {
        float2 t = taps[sp.x + k];
        float u = t.x;
        float2 wv = (float2)(t.y, t.y);
        s0 = fma(wv, (float2)(read_imagef(src_u, linear_sampler, (float2)(u, v0)).x,
                              read_imagef(src_v, linear_sampler, (float2)(u, v0)).x), s0);
        s1 = fma(wv, (float2)(read_imagef(src_u, linear_sampler, (float2)(u, v1)).x,
                              read_imagef(src_v, linear_sampler, (float2)(u, v1)).x), s1);
        s2 = fma(wv, (float2)(read_imagef(src_u, linear_sampler, (float2)(u, v2)).x,
                              read_imagef(src_v, linear_sampler, (float2)(u, v2)).x), s2);
        s3 = fma(wv, (float2)(read_imagef(src_u, linear_sampler, (float2)(u, v3)).x,
                              read_imagef(src_v, linear_sampler, (float2)(u, v3)).x), s3);
    }

    write_imagef(dst_huv, (int2)(ox, cy0), (float4)(s0.x, s0.y, 0.0f, 1.0f));
    if (cy0 + 1 < in_ch)
        write_imagef(dst_huv, (int2)(ox, cy0 + 1), (float4)(s1.x, s1.y, 0.0f, 1.0f));
    if (cy0 + 2 < in_ch)
        write_imagef(dst_huv, (int2)(ox, cy0 + 2), (float4)(s2.x, s2.y, 0.0f, 1.0f));
    if (cy0 + 3 < in_ch)
        write_imagef(dst_huv, (int2)(ox, cy0 + 3), (float4)(s3.x, s3.y, 0.0f, 1.0f));
}

/*
 * 4-columns-per-thread Vertical Mitchell + 65^3 3D-LUT Tone Map on 2D-tiled
 * CL_HALF_FLOAT intermediates (shares vertical tap table loads 4-way).
 */
__kernel void silo_mitchell_v_tonemap_444_cl(
    __read_only  image2d_t src_hy,
    __read_only  image2d_t src_huv,
    __write_only image2d_t dst_y,
    __write_only image2d_t dst_tm_uv,
    __global const int2   *vy_spans,
    __global const float2 *vy_taps,
    __global const int2   *vuv_spans,
    __global const float2 *vuv_taps,
    int out_w, int out_h,
    int do_dither,
    __read_only image3d_t lut3d,
    float4 tex_scale,
    float4 tex_offset)
{
    int ox0 = (int)get_global_id(0) * 4;
    int oy  = (int)get_global_id(1);
    if (ox0 >= out_w || oy >= out_h)
        return;

    float inv_w = 1.0f / (float)out_w;
    float u0 = ((float)ox0 + 0.5f) * inv_w;
    float u1 = ((float)(ox0 + 1) + 0.5f) * inv_w;
    float u2 = ((float)(ox0 + 2) + 0.5f) * inv_w;
    float u3 = ((float)(ox0 + 3) + 0.5f) * inv_w;

    int2 spy = vy_spans[oy];
    float4 yv = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
    for (int k = 0; k < spy.y; k++) {
        float2 t = vy_taps[spy.x + k];
        float v = t.x;
        float w = t.y;
        yv.x = fma(w, read_imagef(src_hy, linear_sampler, (float2)(u0, v)).x, yv.x);
        yv.y = fma(w, read_imagef(src_hy, linear_sampler, (float2)(u1, v)).x, yv.y);
        yv.z = fma(w, read_imagef(src_hy, linear_sampler, (float2)(u2, v)).x, yv.z);
        yv.w = fma(w, read_imagef(src_hy, linear_sampler, (float2)(u3, v)).x, yv.w);
    }

    int2 spc = vuv_spans[oy];
    float2 uv0 = (float2)(0.0f, 0.0f);
    float2 uv1 = (float2)(0.0f, 0.0f);
    float2 uv2 = (float2)(0.0f, 0.0f);
    float2 uv3 = (float2)(0.0f, 0.0f);
    for (int k = 0; k < spc.y; k++) {
        float2 t = vuv_taps[spc.x + k];
        float v = t.x;
        float2 wv = (float2)(t.y, t.y);
        uv0 = fma(wv, read_imagef(src_huv, linear_sampler, (float2)(u0, v)).xy, uv0);
        uv1 = fma(wv, read_imagef(src_huv, linear_sampler, (float2)(u1, v)).xy, uv1);
        uv2 = fma(wv, read_imagef(src_huv, linear_sampler, (float2)(u2, v)).xy, uv2);
        uv3 = fma(wv, read_imagef(src_huv, linear_sampler, (float2)(u3, v)).xy, uv3);
    }

    float3 o0 = lookup_lut3d(lut3d, yv.x, uv0, tex_scale, tex_offset);
    float3 o1 = lookup_lut3d(lut3d, yv.y, uv1, tex_scale, tex_offset);
    float3 o2 = lookup_lut3d(lut3d, yv.z, uv2, tex_scale, tex_offset);
    float3 o3 = lookup_lut3d(lut3d, yv.w, uv3, tex_scale, tex_offset);

    if (do_dither) {
        o0.x = clamp(o0.x + bayer_dither(ox0,     oy), 0.0f, 1.0f);
        o1.x = clamp(o1.x + bayer_dither(ox0 + 1, oy), 0.0f, 1.0f);
        o2.x = clamp(o2.x + bayer_dither(ox0 + 2, oy), 0.0f, 1.0f);
        o3.x = clamp(o3.x + bayer_dither(ox0 + 3, oy), 0.0f, 1.0f);
    }

    write_imagef(dst_y,     (int2)(ox0, oy), (float4)(o0.x, 0.0f, 0.0f, 1.0f));
    write_imagef(dst_tm_uv, (int2)(ox0, oy), (float4)(o0.y, o0.z, 0.0f, 1.0f));
    if (ox0 + 1 < out_w) {
        write_imagef(dst_y,     (int2)(ox0 + 1, oy), (float4)(o1.x, 0.0f, 0.0f, 1.0f));
        write_imagef(dst_tm_uv, (int2)(ox0 + 1, oy), (float4)(o1.y, o1.z, 0.0f, 1.0f));
    }
    if (ox0 + 2 < out_w) {
        write_imagef(dst_y,     (int2)(ox0 + 2, oy), (float4)(o2.x, 0.0f, 0.0f, 1.0f));
        write_imagef(dst_tm_uv, (int2)(ox0 + 2, oy), (float4)(o2.y, o2.z, 0.0f, 1.0f));
    }
    if (ox0 + 3 < out_w) {
        write_imagef(dst_y,     (int2)(ox0 + 3, oy), (float4)(o3.x, 0.0f, 0.0f, 1.0f));
        write_imagef(dst_tm_uv, (int2)(ox0 + 3, oy), (float4)(o3.y, o3.z, 0.0f, 1.0f));
    }
}

/*
 * Single-pass exact 7x8 Mitchell 4:2:0 chroma downsampler via 5x4 hardware
 * bilinear tap folding on L2-resident CL_RG CL_HALF_FLOAT tm_uv image.
 */
static inline float2 sample_chroma_420_mitchell(
    __read_only image2d_t src_tm_uv,
    int cx, int cy, int out_w, int out_h)
{
    float inv_w = 1.0f / (float)out_w;
    float inv_h = 1.0f / (float)out_h;
    float fx = (float)(cx * 2) + 0.5f;
    float fy = (float)(cy * 2) + 0.5f;

    /* Exact 7-tap H [-5, +8, +77, +128, +77, +8, -5] / 288 folded to 5 bilinear taps */
    float uh0 = (fx - 3.0f) * inv_w;
    float uh1 = (fx - (93.0f / 85.0f)) * inv_w;
    float uh2 = fx * inv_w;
    float uh3 = (fx + (93.0f / 85.0f)) * inv_w;
    float uh4 = (fx + 3.0f) * inv_w;

    /* Exact 8-tap V [-17, -27, +295, +901, +901, +295, -27, -17] / 2304 folded to 4 bilinear taps */
    float vv[4] = {
        (fy - (105.0f / 44.0f)) * inv_h,
        (fy - (295.0f / 1196.0f)) * inv_h,
        (fy + (1491.0f / 1196.0f)) * inv_h,
        (fy + (149.0f / 44.0f)) * inv_h
    };
    float vw[4] = {
        -44.0f / 2304.0f,
        1196.0f / 2304.0f,
        1196.0f / 2304.0f,
        -44.0f / 2304.0f
    };

    const float2 wh0 = (float2)(-5.0f / 288.0f, -5.0f / 288.0f);
    const float2 wh1 = (float2)(85.0f / 288.0f,  85.0f / 288.0f);
    const float2 wh2 = (float2)(128.0f / 288.0f, 128.0f / 288.0f);

    float2 acc = (float2)(0.0f, 0.0f);
    for (int r = 0; r < 4; r++) {
        float v = vv[r];
        float2 row = wh0 * (read_imagef(src_tm_uv, linear_sampler, (float2)(uh0, v)).xy +
                            read_imagef(src_tm_uv, linear_sampler, (float2)(uh4, v)).xy)
                   + wh1 * (read_imagef(src_tm_uv, linear_sampler, (float2)(uh1, v)).xy +
                            read_imagef(src_tm_uv, linear_sampler, (float2)(uh3, v)).xy)
                   + wh2 *  read_imagef(src_tm_uv, linear_sampler, (float2)(uh2, v)).xy;
        acc = fma((float2)(vw[r], vw[r]), row, acc);
    }
    return acc;
}

__kernel void silo_chroma_420_mitchell_sp_cl(
    __read_only  image2d_t src_tm_uv,
    __write_only image2d_t dst_uv,
    int out_w, int out_h, int out_cw, int out_ch,
    int do_dither)
{
    int cx = (int)get_global_id(0);
    int cy = (int)get_global_id(1);
    if (cx >= out_cw || cy >= out_ch)
        return;

    float2 uv = sample_chroma_420_mitchell(src_tm_uv, cx, cy, out_w, out_h);
    if (do_dither) {
        float dc = bayer_dither(cx, cy);
        uv += (float2)(dc, dc);
    }
    uv = clamp(uv, 0.0f, 1.0f);
    write_imagef(dst_uv, (int2)(cx, cy), (float4)(uv.x, uv.y, 0.0f, 1.0f));
}

__kernel void silo_chroma_420_mitchell_p_cl(
    __read_only  image2d_t src_tm_uv,
    __write_only image2d_t dst_u,
    __write_only image2d_t dst_v,
    int out_w, int out_h, int out_cw, int out_ch,
    int do_dither)
{
    int cx = (int)get_global_id(0);
    int cy = (int)get_global_id(1);
    if (cx >= out_cw || cy >= out_ch)
        return;

    float2 uv = sample_chroma_420_mitchell(src_tm_uv, cx, cy, out_w, out_h);
    if (do_dither) {
        float dc = bayer_dither(cx, cy);
        uv += (float2)(dc, dc);
    }
    uv = clamp(uv, 0.0f, 1.0f);
    write_imagef(dst_u, (int2)(cx, cy), (float4)(uv.x, 0.0f, 0.0f, 1.0f));
    write_imagef(dst_v, (int2)(cx, cy), (float4)(uv.y, 0.0f, 0.0f, 1.0f));
}

/* ---- SLM-tiled L2-resident DV P5 3D-LUT + Precomputed H-Mitchell (32x4 WG) ---- */

__kernel void silo_dovi_mitchell_h_sp_cl(
    __read_only  image2d_t src_y,
    __read_only  image2d_t src_uv,
    __read_only  image3d_t dovi_pq_lut3d,
    __write_only image2d_t dst_hrgb,
    __global const int4   *dv_spans,
    __global const float  *dv_weights,
    int in_w, int in_h, int out_w,
    float4 dv_tex_scale,
    float4 dv_tex_offset,
    float2 chroma_delta)
{
    __local float tile_r[4][128];
    __local float tile_g[4][128];
    __local float tile_b[4][128];

    int lx  = (int)get_local_id(0);
    int ly  = (int)get_local_id(1);
    int gx0 = (int)get_group_id(0) * 32;
    int ox  = gx0 + lx;
    int y   = (int)get_global_id(1);

    int ox_last = min(gx0 + 31, out_w - 1);
    int4 sp_first = dv_spans[min(gx0, out_w - 1)];
    int4 sp_last  = dv_spans[ox_last];
    int blk_x0  = clamp(sp_first.z, 0, in_w - 1);
    int blk_x1  = clamp(sp_last.z + sp_last.y - 1, 0, in_w - 1);
    int tile_w  = blk_x1 - blk_x0 + 1;
    int use_slm = (tile_w <= 128);

    float inv_in_w = 1.0f / (float)in_w;
    float v_coord  = ((float)y + 0.5f) / (float)in_h + chroma_delta.y;

    if (use_slm && y < in_h) {
        for (int tx = lx; tx < tile_w; tx += 32) {
            int sx = blk_x0 + tx;
            float y_raw = read_imagef(src_y, nearest_sampler, (int2)(sx, y)).x;
            float u_coord = ((float)sx + 0.5f) * inv_in_w + chroma_delta.x;
            float2 uv_raw = read_imagef(src_uv, linear_sampler, (float2)(u_coord, v_coord)).xy;
            float3 rgb_pq = lookup_lut3d(dovi_pq_lut3d, y_raw, uv_raw, dv_tex_scale, dv_tex_offset);
            tile_r[ly][tx] = rgb_pq.x;
            tile_g[ly][tx] = rgb_pq.y;
            tile_b[ly][tx] = rgb_pq.z;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (ox >= out_w || y >= in_h)
        return;

    int4 sp = dv_spans[ox];
    float3 sum = (float3)(0.0f, 0.0f, 0.0f);
    if (use_slm) {
        int base = sp.z - blk_x0;
        for (int k = 0; k < sp.y; k++) {
            float w = dv_weights[sp.x + k];
            int idx = clamp(base + k, 0, tile_w - 1);
            sum.x = fma(w, tile_r[ly][idx], sum.x);
            sum.y = fma(w, tile_g[ly][idx], sum.y);
            sum.z = fma(w, tile_b[ly][idx], sum.z);
        }
    } else {
        for (int k = 0; k < sp.y; k++) {
            float w = dv_weights[sp.x + k];
            int sx = clamp(sp.z + k, 0, in_w - 1);
            float y_raw = read_imagef(src_y, nearest_sampler, (int2)(sx, y)).x;
            float u_coord = ((float)sx + 0.5f) * inv_in_w + chroma_delta.x;
            float2 uv_raw = read_imagef(src_uv, linear_sampler, (float2)(u_coord, v_coord)).xy;
            float3 rgb_pq = lookup_lut3d(dovi_pq_lut3d, y_raw, uv_raw, dv_tex_scale, dv_tex_offset);
            sum = fma((float3)(w, w, w), rgb_pq, sum);
        }
    }

    write_imagef(dst_hrgb, (int2)(ox, y), (float4)(sum.x, sum.y, sum.z, 1.0f));
}

__kernel void silo_dovi_mitchell_h_p_cl(
    __read_only  image2d_t src_y,
    __read_only  image2d_t src_u,
    __read_only  image2d_t src_v,
    __read_only  image3d_t dovi_pq_lut3d,
    __write_only image2d_t dst_hrgb,
    __global const int4   *dv_spans,
    __global const float  *dv_weights,
    int in_w, int in_h, int out_w,
    float4 dv_tex_scale,
    float4 dv_tex_offset,
    float2 chroma_delta)
{
    __local float tile_r[4][128];
    __local float tile_g[4][128];
    __local float tile_b[4][128];

    int lx  = (int)get_local_id(0);
    int ly  = (int)get_local_id(1);
    int gx0 = (int)get_group_id(0) * 32;
    int ox  = gx0 + lx;
    int y   = (int)get_global_id(1);

    int ox_last = min(gx0 + 31, out_w - 1);
    int4 sp_first = dv_spans[min(gx0, out_w - 1)];
    int4 sp_last  = dv_spans[ox_last];
    int blk_x0  = clamp(sp_first.z, 0, in_w - 1);
    int blk_x1  = clamp(sp_last.z + sp_last.y - 1, 0, in_w - 1);
    int tile_w  = blk_x1 - blk_x0 + 1;
    int use_slm = (tile_w <= 128);

    float inv_in_w = 1.0f / (float)in_w;
    float v_coord  = ((float)y + 0.5f) / (float)in_h + chroma_delta.y;

    if (use_slm && y < in_h) {
        for (int tx = lx; tx < tile_w; tx += 32) {
            int sx = blk_x0 + tx;
            float y_raw = read_imagef(src_y, nearest_sampler, (int2)(sx, y)).x;
            float u_coord = ((float)sx + 0.5f) * inv_in_w + chroma_delta.x;
            float2 uv_raw = (float2)(read_imagef(src_u, linear_sampler, (float2)(u_coord, v_coord)).x,
                                     read_imagef(src_v, linear_sampler, (float2)(u_coord, v_coord)).x);
            float3 rgb_pq = lookup_lut3d(dovi_pq_lut3d, y_raw, uv_raw, dv_tex_scale, dv_tex_offset);
            tile_r[ly][tx] = rgb_pq.x;
            tile_g[ly][tx] = rgb_pq.y;
            tile_b[ly][tx] = rgb_pq.z;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (ox >= out_w || y >= in_h)
        return;

    int4 sp = dv_spans[ox];
    float3 sum = (float3)(0.0f, 0.0f, 0.0f);
    if (use_slm) {
        int base = sp.z - blk_x0;
        for (int k = 0; k < sp.y; k++) {
            float w = dv_weights[sp.x + k];
            int idx = clamp(base + k, 0, tile_w - 1);
            sum.x = fma(w, tile_r[ly][idx], sum.x);
            sum.y = fma(w, tile_g[ly][idx], sum.y);
            sum.z = fma(w, tile_b[ly][idx], sum.z);
        }
    } else {
        for (int k = 0; k < sp.y; k++) {
            float w = dv_weights[sp.x + k];
            int sx = clamp(sp.z + k, 0, in_w - 1);
            float y_raw = read_imagef(src_y, nearest_sampler, (int2)(sx, y)).x;
            float u_coord = ((float)sx + 0.5f) * inv_in_w + chroma_delta.x;
            float2 uv_raw = (float2)(read_imagef(src_u, linear_sampler, (float2)(u_coord, v_coord)).x,
                                     read_imagef(src_v, linear_sampler, (float2)(u_coord, v_coord)).x);
            float3 rgb_pq = lookup_lut3d(dovi_pq_lut3d, y_raw, uv_raw, dv_tex_scale, dv_tex_offset);
            sum = fma((float3)(w, w, w), rgb_pq, sum);
        }
    }

    write_imagef(dst_hrgb, (int2)(ox, y), (float4)(sum.x, sum.y, sum.z, 1.0f));
}

/*
 * 2-columns-per-thread Vertical Mitchell + 65^3 PQ-BT.2020->SDR 3D-LUT
 * on 2D-tiled CL_RGBA CL_HALF_FLOAT dovi_hrgb image.
 */
__kernel void silo_mitchell_v_tonemap_rgb_cl(
    __read_only  image2d_t src_hrgb,
    __write_only image2d_t dst_y,
    __write_only image2d_t dst_tm_uv,
    __global const int2   *vy_spans,
    __global const float2 *vy_taps,
    int out_w, int out_h,
    int do_dither,
    __read_only image3d_t lut3d,
    float4 tm_tex_scale,
    float4 tm_tex_offset)
{
    int ox0 = (int)get_global_id(0) * 2;
    int oy  = (int)get_global_id(1);
    if (ox0 >= out_w || oy >= out_h)
        return;

    float inv_w = 1.0f / (float)out_w;
    float u0 = ((float)ox0 + 0.5f) * inv_w;
    float u1 = ((float)(ox0 + 1) + 0.5f) * inv_w;

    int2 spy = vy_spans[oy];
    float3 s0 = (float3)(0.0f, 0.0f, 0.0f);
    float3 s1 = (float3)(0.0f, 0.0f, 0.0f);
    for (int k = 0; k < spy.y; k++) {
        float2 t = vy_taps[spy.x + k];
        float v = t.x;
        float3 wv = (float3)(t.y, t.y, t.y);
        s0 = fma(wv, read_imagef(src_hrgb, linear_sampler, (float2)(u0, v)).xyz, s0);
        s1 = fma(wv, read_imagef(src_hrgb, linear_sampler, (float2)(u1, v)).xyz, s1);
    }

    float3 o0 = lookup_lut3d(lut3d, s0.x, s0.yz, tm_tex_scale, tm_tex_offset);
    float3 o1 = lookup_lut3d(lut3d, s1.x, s1.yz, tm_tex_scale, tm_tex_offset);

    if (do_dither) {
        o0.x = clamp(o0.x + bayer_dither(ox0,     oy), 0.0f, 1.0f);
        o1.x = clamp(o1.x + bayer_dither(ox0 + 1, oy), 0.0f, 1.0f);
    }

    write_imagef(dst_y,     (int2)(ox0, oy), (float4)(o0.x, 0.0f, 0.0f, 1.0f));
    write_imagef(dst_tm_uv, (int2)(ox0, oy), (float4)(o0.y, o0.z, 0.0f, 1.0f));
    if (ox0 + 1 < out_w) {
        write_imagef(dst_y,     (int2)(ox0 + 1, oy), (float4)(o1.x, 0.0f, 0.0f, 1.0f));
        write_imagef(dst_tm_uv, (int2)(ox0 + 1, oy), (float4)(o1.y, o1.z, 0.0f, 1.0f));
    }
}
