/*
 * Silo Apple Silicon Metal 3D-LUT HDR-to-SDR tone mapping & fused scale shaders.
 *
 * Implements:
 *   1. silo_lut_gen_metal: on-GPU 3D YCbCr LUT generator matching silo_color.c
 *      (BT.2408 203-nit SDR white, PQ/HLG OOTF, Dolby Vision P5/P8 poly+MMR
 *       reshaping, ST 2094-40 HDR10+, perceptual IPT gamut mapping, 12 curves).
 *   2. silo_tonemap_apply_4x2 / silo_tonemap_apply_2x2: zero-copy 1:1 VideoToolbox
 *      IOSurface (P010 / NV12 -> NV12) hardware trilinear 3D-LUT apply kernels with
 *      exact AVCHROMA_LOC_LEFT / TOPLEFT / CENTER hardware bilinear chroma siting.
 *   3. silo_tonemap_apply_scale: fused high-quality 4-tap area downscale + 3D-LUT
 *      tone mapping (e.g. 4K P010 -> 720p NV12 in a single Metal dispatch).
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

#include <metal_stdlib>
#include <metal_texture>

using namespace metal;

#define SILO_SDR_WHITE_NITS    203.0f
#define SILO_EETF_LUT_SIZE     256
#define SILO_HUE_LUT_SIZE      256
#define SILO_DOVI_MAX_PIVOTS   9
#define SILO_DOVI_MAX_SEGMENTS 8

#define SILO_TRC_PQ       0
#define SILO_TRC_HLG      1
#define SILO_TRC_DOVI_IPT 2
#define SILO_TRC_BT709    3

#define SILO_GAMUT_PERCEPTUAL 0

#define SILO_OUT_TRC_BT1886  0
#define SILO_OUT_TRC_BT709   1
#define SILO_OUT_TRC_SRGB    2
#define SILO_OUT_TRC_GAMMA22 3

#define PQ_M1 (2610.0f / 16384.0f)
#define PQ_M2 (2523.0f / 32.0f)
#define PQ_C1 (3424.0f / 4096.0f)
#define PQ_C2 (2413.0f / 128.0f)
#define PQ_C3 (2392.0f / 128.0f)

#define HLG_A 0.17883277f
#define HLG_B 0.28466892f
#define HLG_C 0.55991073f

#define SILO_PI 3.14159265358979323846f

#define SILO_GAMUT_LUT_I 48
#define SILO_GAMUT_LUT_C 32
#define SILO_GAMUT_LUT_H 256

/* Exact binary match to SiloDoviComp / SiloDoviParams / SiloColorResolved in silo_color.h */
struct SiloDoviComp {
    int     num_pivots;
    float   pivots[SILO_DOVI_MAX_PIVOTS];
    uint8_t method[SILO_DOVI_MAX_SEGMENTS];
    uint8_t mmr_order[SILO_DOVI_MAX_SEGMENTS];
    float   poly_coeffs[SILO_DOVI_MAX_SEGMENTS][3];
    float   mmr_constant[SILO_DOVI_MAX_SEGMENTS];
    float   mmr_coeffs[SILO_DOVI_MAX_SEGMENTS][3][7];
};

struct SiloDoviParams {
    int          active;
    int          profile;
    int          bl_full_range;
    int          has_mmr;
    float        source_min_pq;
    float        source_max_pq;
    float        l1_min_pq;
    float        l1_max_pq;
    float        l1_avg_pq;
    float        ycc_to_rgb[3][3];
    float        ycc_to_rgb_offset[3];
    float        rgb_to_lms[3][3];
    SiloDoviComp comp[3];
};

struct SiloColorResolved {
    uint64_t       hash;

    int            src_trc;
    int            src_is_dovi_ipt;
    int            gamut_mode;
    int            dst_trc;
    int            need_tone_map;
    int            need_gamut_map;
    int            dovi_active;

    float          yuv_to_rgb[3][3];
    float          yuv_to_rgb_offset[3];

    float          src_rgb_to_lms[3][3];
    float          dst_lms_to_rgb[3][3];
    float          dst_rgb_to_lms[3][3];
    float          src_lms_to_rgb[3][3];

    float          dovi_lms_to_bt2020[3][3];
    SiloDoviParams dovi;

    float          lut_min[3];
    float          lut_max[3];
    float          lut_scale[3];
    float          lut_offset[3];

    float          rgb_to_yuv[3][3];
    float          rgb_to_yuv_offset[3];

    float          src_luma_coeffs[3];
    float          hlg_gamma;
    float          hlg_black_lift;
    float          hlg_peak_norm;

    float          dst_min_norm;
    float          dst_max_norm;
    float          bt1886_inv_a;
    float          bt1886_b;

    float          tm_input_min_pq;
    float          tm_input_max_pq;
    float          tm_output_min_pq;
    float          tm_output_max_pq;
    float          tm_lut_scale;
    float          tm_lut_offset;
    float          eetf_lut[SILO_EETF_LUT_SIZE];

    float          gamut_min_pq;
    float          gamut_max_pq;
    float          gamut_min_rgb;
    float          gamut_max_rgb;
    float          perceptual_deadzone;
    float          perceptual_strength;
    float          softclip_knee;
    float          hue_max_c[SILO_HUE_LUT_SIZE];
    uint32_t       _pad;
};

static_assert(sizeof(SiloDoviComp) == 856, "SiloDoviComp ABI mismatch");
static_assert(sizeof(SiloDoviParams) == 2688, "SiloDoviParams ABI mismatch");
static_assert(sizeof(SiloColorResolved) == 5192, "SiloColorResolved ABI mismatch");
static_assert(__builtin_offsetof(SiloColorResolved, dovi) == 264, "SiloColorResolved.dovi offset mismatch");
static_assert(__builtin_offsetof(SiloColorResolved, eetf_lut) == 3112, "SiloColorResolved.eetf_lut offset mismatch");
static_assert(__builtin_offsetof(SiloColorResolved, hue_max_c) == 4164, "SiloColorResolved.hue_max_c offset mismatch");

struct SiloApplyParams {
    float tex_scale[4];   /* bit_scale * lut_scale * (N-1)/N */
    float tex_offset[4];  /* lut_offset * (N-1)/N + 0.5/N    */
    uint  in_w;
    uint  in_h;
    uint  out_w;
    uint  out_h;
    float inv_in_uv_w;
    float inv_in_uv_h;
    float inv_in_y_w;
    float inv_in_y_h;
    float scale_x;
    float scale_y;
    float uv_off_x0;
    float uv_off_x1;
    float uv_off_y0;
    float uv_off_y1;
    float uv_scale_off_x;
    float uv_scale_off_y;
};

struct SiloMitchellParams {
    uint     in_w;
    uint     in_h;
    uint     in_cw;
    uint     in_ch;
    uint     out_w;
    uint     out_h;
    uint     out_cw;
    uint     out_ch;
    float    bit_scale;
    float    chroma_shift_x;
    float    chroma_shift_y;
    float    dv_chroma_dx;
    float    dv_chroma_dy;
    uint     _pad;
    uint64_t dovi_in_plane_stride;
    uint64_t dovi_h_plane_stride;
};

static_assert(sizeof(SiloMitchellParams) == 72, "SiloMitchellParams ABI mismatch");

constant bool k_enable_dither [[function_constant(0)]];

constant float k_lms2ipt[3][3] = {
    {0.4000f,  0.4000f,  0.2000f},
    {4.4550f, -4.8510f,  0.3960f},
    {0.8056f,  0.3572f, -1.1628f},
};

constant float k_ipt2lms[3][3] = {
    {1.0f,  0.0975689f,  0.205226f},
    {1.0f, -0.1138760f,  0.133217f},
    {1.0f,  0.0326151f, -0.676887f},
};

/* 8x8 Bayer ordered dithering matrix in [-0.5, +0.5) / 255.0 */
constant half k_bayer8x8[64] = {
     0.0h/64.0h - 0.5h, 32.0h/64.0h - 0.5h,  8.0h/64.0h - 0.5h, 40.0h/64.0h - 0.5h,
     2.0h/64.0h - 0.5h, 34.0h/64.0h - 0.5h, 10.0h/64.0h - 0.5h, 42.0h/64.0h - 0.5h,
    48.0h/64.0h - 0.5h, 16.0h/64.0h - 0.5h, 56.0h/64.0h - 0.5h, 24.0h/64.0h - 0.5h,
    50.0h/64.0h - 0.5h, 18.0h/64.0h - 0.5h, 58.0h/64.0h - 0.5h, 26.0h/64.0h - 0.5h,
    12.0h/64.0h - 0.5h, 44.0h/64.0h - 0.5h,  4.0h/64.0h - 0.5h, 36.0h/64.0h - 0.5h,
    14.0h/64.0h - 0.5h, 46.0h/64.0h - 0.5h,  6.0h/64.0h - 0.5h, 38.0h/64.0h - 0.5h,
    60.0h/64.0h - 0.5h, 28.0h/64.0h - 0.5h, 52.0h/64.0h - 0.5h, 20.0h/64.0h - 0.5h,
    62.0h/64.0h - 0.5h, 30.0h/64.0h - 0.5h, 54.0h/64.0h - 0.5h, 22.0h/64.0h - 0.5h,
     3.0h/64.0h - 0.5h, 35.0h/64.0h - 0.5h, 11.0h/64.0h - 0.5h, 43.0h/64.0h - 0.5h,
     1.0h/64.0h - 0.5h, 33.0h/64.0h - 0.5h,  9.0h/64.0h - 0.5h, 41.0h/64.0h - 0.5h,
    51.0h/64.0h - 0.5h, 19.0h/64.0h - 0.5h, 59.0h/64.0h - 0.5h, 27.0h/64.0h - 0.5h,
    49.0h/64.0h - 0.5h, 17.0h/64.0h - 0.5h, 57.0h/64.0h - 0.5h, 25.0h/64.0h - 0.5h,
    15.0h/64.0h - 0.5h, 47.0h/64.0h - 0.5h,  7.0h/64.0h - 0.5h, 39.0h/64.0h - 0.5h,
    13.0h/64.0h - 0.5h, 45.0h/64.0h - 0.5h,  5.0h/64.0h - 0.5h, 37.0h/64.0h - 0.5h,
    63.0h/64.0h - 0.5h, 31.0h/64.0h - 0.5h, 55.0h/64.0h - 0.5h, 23.0h/64.0h - 0.5h,
    61.0h/64.0h - 0.5h, 29.0h/64.0h - 0.5h, 53.0h/64.0h - 0.5h, 21.0h/64.0h - 0.5h,
};

/* ---- Safe math helpers matching silo_color.c ---- */

static inline float silo_pow(float x, float p)
{
    return (x > 0.0f) ? pow(x, p) : 0.0f;
}

static inline float pq_eotf_10k(float x)
{
    x = clamp(x, 0.0f, 1.0f);
    float xp = silo_pow(x, 1.0f / PQ_M2);
    float num = max(xp - PQ_C1, 0.0f);
    float den = max(PQ_C2 - PQ_C3 * xp, 1e-12f);
    return silo_pow(num / den, 1.0f / PQ_M1);
}

static inline float pq_oetf_10k(float x)
{
    x = max(x, 0.0f);
    float xp = silo_pow(x, PQ_M1);
    float v = (PQ_C1 + PQ_C2 * xp) / (1.0f + PQ_C3 * xp);
    return silo_pow(max(v, 0.0f), PQ_M2);
}

static inline float3 mat3_apply_c(constant float m[3][3], float3 v)
{
    return float3(
        m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z,
        m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
        m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z
    );
}

static inline float3 rgb10k_to_ipt(constant float rgb2lms[3][3], float3 rgb)
{
    float3 lms = mat3_apply_c(rgb2lms, rgb);
    float3 lmspq = float3(
        pq_oetf_10k(lms.x),
        pq_oetf_10k(lms.y),
        pq_oetf_10k(lms.z)
    );
    return mat3_apply_c(k_lms2ipt, lmspq);
}

static inline float3 ipt_to_rgb10k(constant float lms2rgb[3][3], float3 ipt)
{
    float3 lmspq = mat3_apply_c(k_ipt2lms, ipt);
    float3 lms = float3(
        pq_eotf_10k(lmspq.x),
        pq_eotf_10k(lmspq.y),
        pq_eotf_10k(lmspq.z)
    );
    return mat3_apply_c(lms2rgb, lms);
}

static inline float eval_eetf_lut(constant SiloColorResolved &r, float x_pq)
{
    float u = clamp(x_pq * r.tm_lut_scale + r.tm_lut_offset, 0.0f, 1.0f);
    float f = u * float(SILO_EETF_LUT_SIZE - 1);
    int idx = int(f);
    if (idx >= SILO_EETF_LUT_SIZE - 1)
        return r.eetf_lut[SILO_EETF_LUT_SIZE - 1];
    float frac = f - float(idx);
    return mix(r.eetf_lut[idx], r.eetf_lut[idx + 1], frac);
}

static inline float eval_hue_max_c(constant SiloColorResolved &r, float hue)
{
    float u = hue * (0.5f / SILO_PI) + 0.5f;
    u = u - floor(u);
    float f = u * float(SILO_HUE_LUT_SIZE - 1);
    int idx = int(f);
    if (idx >= SILO_HUE_LUT_SIZE - 1)
        return r.hue_max_c[SILO_HUE_LUT_SIZE - 1];
    float frac = f - float(idx);
    return mix(r.hue_max_c[idx], r.hue_max_c[idx + 1], frac);
}

static inline float softclip_val(float value, float source, float target, float knee)
{
    if (target <= 0.0f)
        return 0.0f;
    float peak = source / target;
    float x = min(value / target, peak);
    if (x <= knee || peak <= 1.0f)
        return value;
    float a = -knee * knee * (peak - 1.0f) / max(knee * knee - 2.0f * knee + peak, 1e-6f);
    float b = (knee * knee - 2.0f * knee * peak + peak) / max(peak - 1.0f, 1e-6f);
    float sc = (b * b + 2.0f * b * knee + knee * knee) / max(b - a, 1e-6f);
    return sc * (x + a) / max(x + b, 1e-6f) * target;
}

static inline float3 eval_dovi_reshape(constant SiloDoviParams &dv, float3 sig_in)
{
    float3 in = clamp(sig_in, 0.0f, 1.0f);
    float out_v[3];
    float in_v[3] = { in.x, in.y, in.z };

    for (int c = 0; c < 3; c++) {
        constant SiloDoviComp &comp = dv.comp[c];
        if (comp.num_pivots < 2) {
            out_v[c] = in_v[c];
            continue;
        }
        float s = in_v[c];
        int seg = 0;
        for (int i = 1; i < comp.num_pivots - 1; i++) {
            if (s >= comp.pivots[i])
                seg = i;
        }
        float out;
        if (comp.method[seg] == 0) {
            out = fma(fma(comp.poly_coeffs[seg][2], s, comp.poly_coeffs[seg][1]),
                      s, comp.poly_coeffs[seg][0]);
        } else {
            int order = int(comp.mmr_order[seg]);
            float r0 = in.x, r1 = in.y, r2 = in.z;
            float rr0 = r0 * r1, rr1 = r0 * r2, rr2 = r1 * r2, rr3 = r0 * r1 * r2;
            float v0 = r0, v1 = r1, v2 = r2;
            float w0 = rr0, w1 = rr1, w2 = rr2, w3 = rr3;
            out = comp.mmr_constant[seg];
            for (int j = 0; j < order && j < 3; j++) {
                constant float *mc = comp.mmr_coeffs[seg][j];
                out += mc[0] * v0 + mc[1] * v1 + mc[2] * v2 +
                       mc[3] * w0 + mc[4] * w1 + mc[5] * w2 + mc[6] * w3;
                v0 *= r0; v1 *= r1; v2 *= r2;
                w0 *= rr0; w1 *= rr1; w2 *= rr2; w3 *= rr3;
            }
        }
        out_v[c] = clamp(out, comp.pivots[0], comp.pivots[comp.num_pivots - 1]);
    }
    return float3(out_v[0], out_v[1], out_v[2]);
}

/* ---- Hardware samplers ---- */
constexpr sampler s3d_lut(coord::normalized, address::clamp_to_edge, filter::linear);
constexpr sampler s2d_lin(coord::normalized, address::clamp_to_edge, filter::linear);

static inline float3 eval_from_lms10k_metal(constant SiloColorResolved &r,
                                            float3 lms10k,
                                            texture3d<float, access::sample> gamut_lut)
{
    /* LMS (10k-normalized) -> IPT */
    float3 lmspq = float3(
        pq_oetf_10k(lms10k.x),
        pq_oetf_10k(lms10k.y),
        pq_oetf_10k(lms10k.z)
    );
    float3 ipt = mat3_apply_c(k_lms2ipt, lmspq);

    /* Tone mapping in IPT intensity + exact libplacebo gamut-volume desaturation */
    if (r.need_tone_map != 0) {
        float i_orig = ipt.x;
        float i_new = eval_eetf_lut(r, i_orig);
        ipt.x = i_new;

        float h_orig = ((i_orig - 6.0f) * i_orig + 9.0f) * i_orig;
        float h_new  = ((i_new  - 6.0f) * i_new  + 9.0f) * i_new;
        float sat = 1.0f;
        if (i_new > 1e-6f && h_orig > 1e-6f)
            sat = min(i_orig / i_new, h_new / h_orig);
        else if (i_new <= 1e-6f)
            sat = 0.0f;
        ipt.y *= sat;
        ipt.z *= sat;
    }

    /* Perceptual gamut mapping via precomputed 48x32x256 ICh 3D LUT (matches libplacebo) */
    float3 dst_rgb10k;
    if (r.need_gamut_map != 0 && r.gamut_mode == SILO_GAMUT_PERCEPTUAL) {
        float rng = max(r.gamut_max_pq - r.gamut_min_pq, 1e-6f);
        float C = sqrt(ipt.y * ipt.y + ipt.z * ipt.z);
        float h = (C > 1e-7f) ? atan2(ipt.z, ipt.y) : 0.0f;
        float uI = saturate((ipt.x - r.gamut_min_pq) / rng);
        float uC = saturate(2.0f * C);
        float uH = saturate(h * (0.5f / SILO_PI) + 0.5f);

        float3 tc = float3(
            fma(uI, float(SILO_GAMUT_LUT_I - 1) / float(SILO_GAMUT_LUT_I), 0.5f / float(SILO_GAMUT_LUT_I)),
            fma(uC, float(SILO_GAMUT_LUT_C - 1) / float(SILO_GAMUT_LUT_C), 0.5f / float(SILO_GAMUT_LUT_C)),
            fma(uH, float(SILO_GAMUT_LUT_H - 1) / float(SILO_GAMUT_LUT_H), 0.5f / float(SILO_GAMUT_LUT_H))
        );
        float4 g = gamut_lut.sample(s3d_lut, tc);
        ipt = float3(g.x, g.y - (32768.0f / 65535.0f), g.z - (32768.0f / 65535.0f));
        dst_rgb10k = ipt_to_rgb10k(r.dst_lms_to_rgb, ipt);
    } else {
        dst_rgb10k = ipt_to_rgb10k(r.dst_lms_to_rgb, ipt);
    }

    /* 10k-normalized -> SDR-white-normalized [0..1] + output EOTF^-1 */
    const float k10k_to_sdr = 10000.0f / SILO_SDR_WHITE_NITS;
    float3 lin = dst_rgb10k * k10k_to_sdr;
    float3 rgb_out;

    if (r.dst_trc == SILO_OUT_TRC_BT1886) {
        float3 v = clamp(lin, 0.0f, 1.0f);
        rgb_out.x = clamp(silo_pow(v.x * r.bt1886_inv_a, 1.0f / 2.4f) - r.bt1886_b, 0.0f, 1.0f);
        rgb_out.y = clamp(silo_pow(v.y * r.bt1886_inv_a, 1.0f / 2.4f) - r.bt1886_b, 0.0f, 1.0f);
        rgb_out.z = clamp(silo_pow(v.z * r.bt1886_inv_a, 1.0f / 2.4f) - r.bt1886_b, 0.0f, 1.0f);
    } else if (r.dst_trc == SILO_OUT_TRC_BT709) {
        float inv_span = 1.0f / (r.dst_max_norm - r.dst_min_norm);
        float3 v = clamp((lin - r.dst_min_norm) * inv_span, 0.0f, 1.0f);
        rgb_out.x = (v.x < 0.018f) ? (4.5f * v.x) : (1.099f * silo_pow(v.x, 0.45f) - 0.099f);
        rgb_out.y = (v.y < 0.018f) ? (4.5f * v.y) : (1.099f * silo_pow(v.y, 0.45f) - 0.099f);
        rgb_out.z = (v.z < 0.018f) ? (4.5f * v.z) : (1.099f * silo_pow(v.z, 0.45f) - 0.099f);
    } else if (r.dst_trc == SILO_OUT_TRC_SRGB) {
        float inv_span = 1.0f / (r.dst_max_norm - r.dst_min_norm);
        float3 v = clamp((lin - r.dst_min_norm) * inv_span, 0.0f, 1.0f);
        rgb_out.x = (v.x < 0.0031308f) ? (12.92f * v.x) : (1.055f * silo_pow(v.x, 1.0f / 2.4f) - 0.055f);
        rgb_out.y = (v.y < 0.0031308f) ? (12.92f * v.y) : (1.055f * silo_pow(v.y, 1.0f / 2.4f) - 0.055f);
        rgb_out.z = (v.z < 0.0031308f) ? (12.92f * v.z) : (1.055f * silo_pow(v.z, 1.0f / 2.4f) - 0.055f);
    } else {
        float inv_span = 1.0f / (r.dst_max_norm - r.dst_min_norm);
        float3 v = clamp((lin - r.dst_min_norm) * inv_span, 0.0f, 1.0f);
        rgb_out.x = silo_pow(v.x, 1.0f / 2.2f);
        rgb_out.y = silo_pow(v.y, 1.0f / 2.2f);
        rgb_out.z = silo_pow(v.z, 1.0f / 2.2f);
    }

    /* Output RGB -> output YCbCr [0..1] */
    float3 yuv = mat3_apply_c(r.rgb_to_yuv, rgb_out) +
                 float3(r.rgb_to_yuv_offset[0], r.rgb_to_yuv_offset[1], r.rgb_to_yuv_offset[2]);
    return clamp(yuv, 0.0f, 1.0f);
}

static inline float3 eval_ycbcr_metal(constant SiloColorResolved &r,
                                      texture3d<float, access::sample> gamut_lut,
                                      float y_in, float cb_in, float cr_in)
{
    float3 sig = float3(y_in, cb_in, cr_in);
    float3 lms10k;

    if (r.src_is_dovi_ipt != 0) {
        sig = eval_dovi_reshape(r.dovi, sig);
        float3 lmspq_dv = mat3_apply_c(r.yuv_to_rgb, sig) +
                          float3(r.yuv_to_rgb_offset[0], r.yuv_to_rgb_offset[1], r.yuv_to_rgb_offset[2]);
        float3 lms_dv = float3(
            pq_eotf_10k(lmspq_dv.x),
            pq_eotf_10k(lmspq_dv.y),
            pq_eotf_10k(lmspq_dv.z)
        );
        float3 rgb_bt2020 = max(mat3_apply_c(r.dovi_lms_to_bt2020, lms_dv), float3(0.0f));
        lms10k = mat3_apply_c(r.src_rgb_to_lms, rgb_bt2020);
    } else {
        float3 rgb_nl = mat3_apply_c(r.yuv_to_rgb, sig) +
                        float3(r.yuv_to_rgb_offset[0], r.yuv_to_rgb_offset[1], r.yuv_to_rgb_offset[2]);
        float3 rgb10k;
        if (r.src_trc == SILO_TRC_PQ) {
            rgb10k = float3(
                pq_eotf_10k(rgb_nl.x),
                pq_eotf_10k(rgb_nl.y),
                pq_eotf_10k(rgb_nl.z)
            );
        } else if (r.src_trc == SILO_TRC_HLG) {
            float b = r.hlg_black_lift;
            float scale_b = 1.0f - b;
            float3 v = scale_b * max(rgb_nl, float3(0.0f)) + b;
            float3 e;
            e.x = (v.x <= 0.5f) ? (4.0f * v.x * v.x) : (exp((v.x - HLG_C) / HLG_A) + HLG_B);
            e.y = (v.y <= 0.5f) ? (4.0f * v.y * v.y) : (exp((v.y - HLG_C) / HLG_A) + HLG_B);
            e.z = (v.z <= 0.5f) ? (4.0f * v.z * v.z) : (exp((v.z - HLG_C) / HLG_A) + HLG_B);
            e *= (1.0f / 12.0f);
            float ys = max(r.src_luma_coeffs[0] * e.x +
                           r.src_luma_coeffs[1] * e.y +
                           r.src_luma_coeffs[2] * e.z, 0.0f);
            float ootf = r.hlg_peak_norm * silo_pow(ys, r.hlg_gamma - 1.0f) *
                         (SILO_SDR_WHITE_NITS / 10000.0f);
            rgb10k = e * ootf;
        } else {
            const float sdr_to_10k = SILO_SDR_WHITE_NITS / 10000.0f;
            float3 v = clamp(rgb_nl, 0.0f, 1.0f);
            rgb10k = float3(
                silo_pow(v.x, 2.4f) * sdr_to_10k,
                silo_pow(v.y, 2.4f) * sdr_to_10k,
                silo_pow(v.z, 2.4f) * sdr_to_10k
            );
        }
        lms10k = mat3_apply_c(r.src_rgb_to_lms, rgb10k);
    }

    return eval_from_lms10k_metal(r, lms10k, gamut_lut);
}

/*
 * Kernel 0: On-GPU 48x32x256 ICh perceptual gamut 3D LUT (RGBA16Unorm)
 */
kernel void silo_gamut_lut_gen_metal(constant SiloColorResolved &r [[buffer(0)]],
                                     texture3d<float, access::write> gamut_out [[texture(0)]],
                                     uint3 gid [[thread_position_in_grid]])
{
    if (gid.x >= SILO_GAMUT_LUT_I || gid.y >= SILO_GAMUT_LUT_C || gid.z >= SILO_GAMUT_LUT_H)
        return;

    float I = mix(r.gamut_min_pq, r.gamut_max_pq, float(gid.x) / float(SILO_GAMUT_LUT_I - 1));
    float C = 0.5f * (float(gid.y) / float(SILO_GAMUT_LUT_C - 1));
    float h = -SILO_PI + 2.0f * SILO_PI * (float(gid.z) / float(SILO_GAMUT_LUT_H - 1));

    float3 ipt = float3(I, C * cos(h), C * sin(h));
    float maxC = eval_hue_max_c(r, h);

    float3 src_rgb = ipt_to_rgb10k(r.src_lms_to_rgb, ipt);
    float3 mapped  = rgb10k_to_ipt(r.dst_rgb_to_lms, src_rgb);

    float k = smoothstep(r.perceptual_deadzone, 1.0f, C / maxC) * r.perceptual_strength;
    ipt = mix(ipt, mapped, k);

    float3 dst_rgb = ipt_to_rgb10k(r.dst_lms_to_rgb, ipt);
    float maxRGB = max(dst_rgb.x, max(dst_rgb.y, dst_rgb.z));
    dst_rgb.x = max(softclip_val(dst_rgb.x, maxRGB, r.gamut_max_rgb, r.softclip_knee), r.gamut_min_rgb);
    dst_rgb.y = max(softclip_val(dst_rgb.y, maxRGB, r.gamut_max_rgb, r.softclip_knee), r.gamut_min_rgb);
    dst_rgb.z = max(softclip_val(dst_rgb.z, maxRGB, r.gamut_max_rgb, r.softclip_knee), r.gamut_min_rgb);

    float3 out_ipt = rgb10k_to_ipt(r.dst_rgb_to_lms, dst_rgb);
    gamut_out.write(float4(
        saturate(out_ipt.x),
        saturate(out_ipt.y + (32768.0f / 65535.0f)),
        saturate(out_ipt.z + (32768.0f / 65535.0f)),
        1.0f), gid);
}

/*
 * Kernel 1: On-GPU 3D YCbCr LUT generator (N x N x N -> RGB10A2Unorm 3D texture)
 * Axis mapping: gid.x = Y, gid.y = Cb, gid.z = Cr.
 */
kernel void silo_lut_gen_metal(constant SiloColorResolved &r [[buffer(0)]],
                               constant uint &lut_n [[buffer(1)]],
                               texture3d<half, access::write> lut_out [[texture(0)]],
                               texture3d<float, access::sample> gamut_lut [[texture(1)]],
                               uint3 gid [[thread_position_in_grid]])
{
    if (gid.x >= lut_n || gid.y >= lut_n || gid.z >= lut_n)
        return;

    float inv_n = 1.0f / float(lut_n - 1);
    float y_in  = r.lut_min[0] + (float(gid.x) * inv_n) * (r.lut_max[0] - r.lut_min[0]);
    float cb_in = r.lut_min[1] + (float(gid.y) * inv_n) * (r.lut_max[1] - r.lut_min[1]);
    float cr_in = r.lut_min[2] + (float(gid.z) * inv_n) * (r.lut_max[2] - r.lut_min[2]);

    float3 yuv = eval_ycbcr_metal(r, gamut_lut, y_in, cb_in, cr_in);
    lut_out.write(half4(half(yuv.x), half(yuv.y), half(yuv.z), half(0.0h)), gid);
}

static inline half bayer_offset(uint x, uint y)
{
    return k_bayer8x8[((y & 7u) << 3) | (x & 7u)] * half(1.0f / 255.0f);
}

/*
 * Kernel 2A: 1:1 VideoToolbox IOSurface 3D-LUT apply (2x2 luma quad + 1 UV per thread).
 * Grid: (out_w / 2, out_h / 2)
 */
kernel void silo_tonemap_apply_2x2(texture2d<float, access::read>   in_y   [[texture(0)]],
                                   texture2d<float, access::sample> in_uv  [[texture(1)]],
                                   texture3d<half,  access::sample> lut3d  [[texture(2)]],
                                   texture2d<half,  access::write>  out_y  [[texture(3)]],
                                   texture2d<half,  access::write>  out_uv [[texture(4)]],
                                   constant SiloApplyParams &p [[buffer(0)]],
                                   uint2 gid [[thread_position_in_grid]])
{
    uint cw = p.out_w >> 1;
    uint ch = p.out_h >> 1;
    if (gid.x >= cw || gid.y >= ch)
        return;

    uint x = gid.x << 1;
    uint y = gid.y << 1;

    float3 sc = float3(p.tex_scale[0], p.tex_scale[1], p.tex_scale[2]);
    float3 of = float3(p.tex_offset[0], p.tex_offset[1], p.tex_offset[2]);

    /* Read 2x2 luma block directly via integer texture coordinates */
    float y00 = in_y.read(uint2(x,     y    )).x;
    float y10 = in_y.read(uint2(x + 1, y    )).x;
    float y01 = in_y.read(uint2(x,     y + 1)).x;
    float y11 = in_y.read(uint2(x + 1, y + 1)).x;

    /* Hardware bilinear UV upsampling with exact chroma siting */
    float cx = float(gid.x);
    float cy = float(gid.y);
    float u0 = (cx + p.uv_off_x0) * p.inv_in_uv_w;
    float u1 = (cx + p.uv_off_x1) * p.inv_in_uv_w;
    float v0 = (cy + p.uv_off_y0) * p.inv_in_uv_h;
    float v1 = (cy + p.uv_off_y1) * p.inv_in_uv_h;

    float2 uv00 = in_uv.sample(s2d_lin, float2(u0, v0)).xy;
    float2 uv10 = in_uv.sample(s2d_lin, float2(u1, v0)).xy;
    float2 uv01 = in_uv.sample(s2d_lin, float2(u0, v1)).xy;
    float2 uv11 = in_uv.sample(s2d_lin, float2(u1, v1)).xy;

    /* 4 hardware 3D trilinear LUT lookups */
    half3 o00 = lut3d.sample(s3d_lut, fma(float3(y00, uv00.x, uv00.y), sc, of)).xyz;
    half3 o10 = lut3d.sample(s3d_lut, fma(float3(y10, uv10.x, uv10.y), sc, of)).xyz;
    half3 o01 = lut3d.sample(s3d_lut, fma(float3(y01, uv01.x, uv01.y), sc, of)).xyz;
    half3 o11 = lut3d.sample(s3d_lut, fma(float3(y11, uv11.x, uv11.y), sc, of)).xyz;

    half2 ouv = (o00.yz + o10.yz + o01.yz + o11.yz) * half(0.25h);

    if (k_enable_dither) {
        o00.x = saturate(o00.x + bayer_offset(x,     y    ));
        o10.x = saturate(o10.x + bayer_offset(x + 1, y    ));
        o01.x = saturate(o01.x + bayer_offset(x,     y + 1));
        o11.x = saturate(o11.x + bayer_offset(x + 1, y + 1));
        half dc = bayer_offset(gid.x, gid.y);
        ouv = saturate(ouv + half2(dc, dc));
    }

    out_y.write(half4(o00.x, 0.0h, 0.0h, 1.0h), uint2(x,     y    ));
    out_y.write(half4(o10.x, 0.0h, 0.0h, 1.0h), uint2(x + 1, y    ));
    out_y.write(half4(o01.x, 0.0h, 0.0h, 1.0h), uint2(x,     y + 1));
    out_y.write(half4(o11.x, 0.0h, 0.0h, 1.0h), uint2(x + 1, y + 1));
    out_uv.write(half4(ouv.x, ouv.y, 0.0h, 1.0h), gid);
}

/*
 * Kernel 2B: 1:1 VideoToolbox IOSurface 3D-LUT apply (4x2 block = 8 Y + 2 UV per thread).
 * Halves grid dispatch and amortizes coordinate/scale setup on wide SIMD Apple GPUs.
 * Grid: (ceil(out_w / 4), out_h / 2)
 */
kernel void silo_tonemap_apply_4x2(texture2d<float, access::read>   in_y   [[texture(0)]],
                                   texture2d<float, access::sample> in_uv  [[texture(1)]],
                                   texture3d<half,  access::sample> lut3d  [[texture(2)]],
                                   texture2d<half,  access::write>  out_y  [[texture(3)]],
                                   texture2d<half,  access::write>  out_uv [[texture(4)]],
                                   constant SiloApplyParams &p [[buffer(0)]],
                                   uint2 gid [[thread_position_in_grid]])
{
    uint cx0 = gid.x << 1;
    uint cw  = p.out_w >> 1;
    uint ch  = p.out_h >> 1;
    if (cx0 >= cw || gid.y >= ch)
        return;

    uint x = cx0 << 1;
    uint y = gid.y << 1;

    float3 sc = float3(p.tex_scale[0], p.tex_scale[1], p.tex_scale[2]);
    float3 of = float3(p.tex_offset[0], p.tex_offset[1], p.tex_offset[2]);

    float cy = float(gid.y);
    float v0 = (cy + p.uv_off_y0) * p.inv_in_uv_h;
    float v1 = (cy + p.uv_off_y1) * p.inv_in_uv_h;

    /*
     * Algebraic UV sample reuse for AVCHROMA_LOC_LEFT / TOPLEFT (uv_off_x0 == 0.5):
     * sample 3 horizontal texel centers (cx0+0.5, cx0+1.5, cx0+2.5) x 2 vertical rows = 6
     * bilinear samples instead of 8, computing exact midpoints 0.5*(t0+t1) and 0.5*(t1+t2)
     * in registers (0.00 dB error, ~25% fewer UV fetches and 50% less UV L1 traffic).
     */
    float fcx = float(cx0);
    float u0 = (fcx + p.uv_off_x0) * p.inv_in_uv_w;
    float u1 = (fcx + p.uv_off_x0 + 1.0f) * p.inv_in_uv_w;
    float u2 = (fcx + p.uv_off_x0 + 2.0f) * p.inv_in_uv_w;

    float2 t0 = in_uv.sample(s2d_lin, float2(u0, v0)).xy;
    float2 t1 = in_uv.sample(s2d_lin, float2(u1, v0)).xy;
    float2 b0 = in_uv.sample(s2d_lin, float2(u0, v1)).xy;
    float2 b1 = in_uv.sample(s2d_lin, float2(u1, v1)).xy;

    /* Quad 0 (left 2x2) */
    {
        float y00 = in_y.read(uint2(x,     y    )).x;
        float y10 = in_y.read(uint2(x + 1, y    )).x;
        float y01 = in_y.read(uint2(x,     y + 1)).x;
        float y11 = in_y.read(uint2(x + 1, y + 1)).x;

        float2 uv10 = 0.5f * (t0 + t1);
        float2 uv11 = 0.5f * (b0 + b1);

        half3 o00 = lut3d.sample(s3d_lut, fma(float3(y00, t0.x,   t0.y  ), sc, of)).xyz;
        half3 o10 = lut3d.sample(s3d_lut, fma(float3(y10, uv10.x, uv10.y), sc, of)).xyz;
        half3 o01 = lut3d.sample(s3d_lut, fma(float3(y01, b0.x,   b0.y  ), sc, of)).xyz;
        half3 o11 = lut3d.sample(s3d_lut, fma(float3(y11, uv11.x, uv11.y), sc, of)).xyz;

        half2 ouv = (o00.yz + o10.yz + o01.yz + o11.yz) * half(0.25h);

        if (k_enable_dither) {
            o00.x = saturate(o00.x + bayer_offset(x,     y    ));
            o10.x = saturate(o10.x + bayer_offset(x + 1, y    ));
            o01.x = saturate(o01.x + bayer_offset(x,     y + 1));
            o11.x = saturate(o11.x + bayer_offset(x + 1, y + 1));
            half dc = bayer_offset(cx0, gid.y);
            ouv = saturate(ouv + half2(dc, dc));
        }

        out_y.write(half4(o00.x, 0.0h, 0.0h, 1.0h), uint2(x,     y    ));
        out_y.write(half4(o10.x, 0.0h, 0.0h, 1.0h), uint2(x + 1, y    ));
        out_y.write(half4(o01.x, 0.0h, 0.0h, 1.0h), uint2(x,     y + 1));
        out_y.write(half4(o11.x, 0.0h, 0.0h, 1.0h), uint2(x + 1, y + 1));
        out_uv.write(half4(ouv.x, ouv.y, 0.0h, 1.0h), uint2(cx0, gid.y));
    }

    /* Quad 1 (right 2x2) */
    uint cx1 = cx0 + 1;
    if (cx1 < cw) {
        uint x2 = x + 2;
        float y00 = in_y.read(uint2(x2,     y    )).x;
        float y10 = in_y.read(uint2(x2 + 1, y    )).x;
        float y01 = in_y.read(uint2(x2,     y + 1)).x;
        float y11 = in_y.read(uint2(x2 + 1, y + 1)).x;

        float2 t2 = in_uv.sample(s2d_lin, float2(u2, v0)).xy;
        float2 b2 = in_uv.sample(s2d_lin, float2(u2, v1)).xy;
        float2 uv10 = 0.5f * (t1 + t2);
        float2 uv11 = 0.5f * (b1 + b2);

        half3 o00 = lut3d.sample(s3d_lut, fma(float3(y00, t1.x,   t1.y  ), sc, of)).xyz;
        half3 o10 = lut3d.sample(s3d_lut, fma(float3(y10, uv10.x, uv10.y), sc, of)).xyz;
        half3 o01 = lut3d.sample(s3d_lut, fma(float3(y01, b1.x,   b1.y  ), sc, of)).xyz;
        half3 o11 = lut3d.sample(s3d_lut, fma(float3(y11, uv11.x, uv11.y), sc, of)).xyz;

        half2 ouv = (o00.yz + o10.yz + o01.yz + o11.yz) * half(0.25h);

        if (k_enable_dither) {
            o00.x = saturate(o00.x + bayer_offset(x2,     y    ));
            o10.x = saturate(o10.x + bayer_offset(x2 + 1, y    ));
            o01.x = saturate(o01.x + bayer_offset(x2,     y + 1));
            o11.x = saturate(o11.x + bayer_offset(x2 + 1, y + 1));
            half dc = bayer_offset(cx1, gid.y);
            ouv = saturate(ouv + half2(dc, dc));
        }

        out_y.write(half4(o00.x, 0.0h, 0.0h, 1.0h), uint2(x2,     y    ));
        out_y.write(half4(o10.x, 0.0h, 0.0h, 1.0h), uint2(x2 + 1, y    ));
        out_y.write(half4(o01.x, 0.0h, 0.0h, 1.0h), uint2(x2,     y + 1));
        out_y.write(half4(o11.x, 0.0h, 0.0h, 1.0h), uint2(x2 + 1, y + 1));
        out_uv.write(half4(ouv.x, ouv.y, 0.0h, 1.0h), uint2(cx1, gid.y));
    }
}

/*
 * Helper for fused scale: 4-tap supersampled bilinear area filter for downscaling > 1.5x,
 * or 1-tap hardware bilinear for mild scale / upscale.
 */
static inline float sample_y_scaled(texture2d<float, access::sample> in_y,
                                    float sx, float sy,
                                    float dx, float dy,
                                    float inv_w, float inv_h,
                                    bool area4)
{
    if (area4) {
        float s0 = in_y.sample(s2d_lin, float2((sx - dx) * inv_w, (sy - dy) * inv_h)).x;
        float s1 = in_y.sample(s2d_lin, float2((sx + dx) * inv_w, (sy - dy) * inv_h)).x;
        float s2 = in_y.sample(s2d_lin, float2((sx - dx) * inv_w, (sy + dy) * inv_h)).x;
        float s3 = in_y.sample(s2d_lin, float2((sx + dx) * inv_w, (sy + dy) * inv_h)).x;
        return 0.25f * (s0 + s1 + s2 + s3);
    }
    return in_y.sample(s2d_lin, float2(sx * inv_w, sy * inv_h)).x;
}

static inline float2 sample_uv_scaled(texture2d<float, access::sample> in_uv,
                                      float sx, float sy,
                                      float uv_off_x, float uv_off_y,
                                      float dx, float dy,
                                      float inv_uv_w, float inv_uv_h,
                                      bool area4)
{
    /* Convert luma center coordinate (sx, sy) to chroma texel coordinate */
    float cx = sx * 0.5f + uv_off_x;
    float cy = sy * 0.5f + uv_off_y;
    if (area4) {
        float cdx = dx * 0.5f;
        float cdy = dy * 0.5f;
        float2 c0 = in_uv.sample(s2d_lin, float2((cx - cdx) * inv_uv_w, (cy - cdy) * inv_uv_h)).xy;
        float2 c1 = in_uv.sample(s2d_lin, float2((cx + cdx) * inv_uv_w, (cy - cdy) * inv_uv_h)).xy;
        float2 c2 = in_uv.sample(s2d_lin, float2((cx - cdx) * inv_uv_w, (cy + cdy) * inv_uv_h)).xy;
        float2 c3 = in_uv.sample(s2d_lin, float2((cx + cdx) * inv_uv_w, (cy + cdy) * inv_uv_h)).xy;
        return 0.25f * (c0 + c1 + c2 + c3);
    }
    return in_uv.sample(s2d_lin, float2(cx * inv_uv_w, cy * inv_uv_h)).xy;
}

/*
 * Kernel 3: Fused optional scale + 3D-LUT tone mapping (e.g. 4K P010 -> 720p NV12).
 * Grid: (out_w / 2, out_h / 2)
 */
kernel void silo_tonemap_apply_scale(texture2d<float, access::sample> in_y   [[texture(0)]],
                                     texture2d<float, access::sample> in_uv  [[texture(1)]],
                                     texture3d<half,  access::sample> lut3d  [[texture(2)]],
                                     texture2d<half,  access::write>  out_y  [[texture(3)]],
                                     texture2d<half,  access::write>  out_uv [[texture(4)]],
                                     constant SiloApplyParams &p [[buffer(0)]],
                                     uint2 gid [[thread_position_in_grid]])
{
    uint cw = p.out_w >> 1;
    uint ch = p.out_h >> 1;
    if (gid.x >= cw || gid.y >= ch)
        return;

    uint x = gid.x << 1;
    uint y = gid.y << 1;

    float3 sc = float3(p.tex_scale[0], p.tex_scale[1], p.tex_scale[2]);
    float3 of = float3(p.tex_offset[0], p.tex_offset[1], p.tex_offset[2]);

    float sx0 = (float(x)     + 0.5f) * p.scale_x;
    float sx1 = (float(x + 1) + 0.5f) * p.scale_x;
    float sy0 = (float(y)     + 0.5f) * p.scale_y;
    float sy1 = (float(y + 1) + 0.5f) * p.scale_y;

    bool area_y  = (p.scale_x > 1.5f || p.scale_y > 1.5f);
    bool area_uv = (p.scale_x > 2.5f || p.scale_y > 2.5f);
    float dx = 0.25f * p.scale_x;
    float dy = 0.25f * p.scale_y;

    float y00 = sample_y_scaled(in_y, sx0, sy0, dx, dy, p.inv_in_y_w, p.inv_in_y_h, area_y);
    float y10 = sample_y_scaled(in_y, sx1, sy0, dx, dy, p.inv_in_y_w, p.inv_in_y_h, area_y);
    float y01 = sample_y_scaled(in_y, sx0, sy1, dx, dy, p.inv_in_y_w, p.inv_in_y_h, area_y);
    float y11 = sample_y_scaled(in_y, sx1, sy1, dx, dy, p.inv_in_y_w, p.inv_in_y_h, area_y);

    float2 uv00 = sample_uv_scaled(in_uv, sx0, sy0, p.uv_scale_off_x, p.uv_scale_off_y, dx, dy, p.inv_in_uv_w, p.inv_in_uv_h, area_uv);
    float2 uv10 = sample_uv_scaled(in_uv, sx1, sy0, p.uv_scale_off_x, p.uv_scale_off_y, dx, dy, p.inv_in_uv_w, p.inv_in_uv_h, area_uv);
    float2 uv01 = sample_uv_scaled(in_uv, sx0, sy1, p.uv_scale_off_x, p.uv_scale_off_y, dx, dy, p.inv_in_uv_w, p.inv_in_uv_h, area_uv);
    float2 uv11 = sample_uv_scaled(in_uv, sx1, sy1, p.uv_scale_off_x, p.uv_scale_off_y, dx, dy, p.inv_in_uv_w, p.inv_in_uv_h, area_uv);

    half3 o00 = lut3d.sample(s3d_lut, fma(float3(y00, uv00.x, uv00.y), sc, of)).xyz;
    half3 o10 = lut3d.sample(s3d_lut, fma(float3(y10, uv10.x, uv10.y), sc, of)).xyz;
    half3 o01 = lut3d.sample(s3d_lut, fma(float3(y01, uv01.x, uv01.y), sc, of)).xyz;
    half3 o11 = lut3d.sample(s3d_lut, fma(float3(y11, uv11.x, uv11.y), sc, of)).xyz;

    half2 ouv = (o00.yz + o10.yz + o01.yz + o11.yz) * half(0.25h);

    if (k_enable_dither) {
        o00.x = saturate(o00.x + bayer_offset(x,     y    ));
        o10.x = saturate(o10.x + bayer_offset(x + 1, y    ));
        o01.x = saturate(o01.x + bayer_offset(x,     y + 1));
        o11.x = saturate(o11.x + bayer_offset(x + 1, y + 1));
        half dc = bayer_offset(gid.x, gid.y);
        ouv = saturate(ouv + half2(dc, dc));
    }

    out_y.write(half4(o00.x, 0.0h, 0.0h, 1.0h), uint2(x,     y    ));
    out_y.write(half4(o10.x, 0.0h, 0.0h, 1.0h), uint2(x + 1, y    ));
    out_y.write(half4(o01.x, 0.0h, 0.0h, 1.0h), uint2(x,     y + 1));
    out_y.write(half4(o11.x, 0.0h, 0.0h, 1.0h), uint2(x + 1, y + 1));
    out_uv.write(half4(ouv.x, ouv.y, 0.0h, 1.0h), gid);
}

/* ============================================================================
 * Reference-grade Separable Mitchell-Netravali 4:4:4 + Exact Analytical
 * Tone/Gamut Mapping + Mitchell 4:2:0 (plus DV P5 linear-light scaling)
 * ============================================================================ */

/* Round toward zero to half-float precision (values here are far above the half subnormal range).
 * A renderer that keeps its scaled image in a 16-bit float target stores it this way; matching it
 * decides which way flat areas round in 8 bits. */
static inline float trunc_half(float x)
{
    return as_type<float>(as_type<uint>(x) & 0xFFFFE000u);
}

static inline float2 trunc_half2(float2 x)
{
    return as_type<float2>(as_type<uint2>(x) & uint2(0xFFFFE000u));
}

static inline float mitchell_w_metal(float x)
{
    x = fabs(x);
    if (x < 1.0f)
        return ((21.0f * x - 36.0f) * x * x + 16.0f) * (1.0f / 18.0f);
    if (x < 2.0f)
        return (((-7.0f * x + 36.0f) * x - 60.0f) * x + 32.0f) * (1.0f / 18.0f);
    return 0.0f;
}

kernel void silo_mitchell_h_y_metal(
    texture2d<float, access::read> in_y [[texture(0)]],
    device float *dst_hy [[buffer(0)]],
    constant SiloMitchellParams &p [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.out_w || gid.y >= p.in_h)
        return;

    float scale_x = float(p.in_w) / float(p.out_w);
    float fs_x    = max(scale_x, 1.0f);
    float inv_fs  = 1.0f / fs_x;
    float rad     = 2.0f * fs_x;
    float cx      = (float(gid.x) + 0.5f) * scale_x - 0.5f;
    int x0        = int(ceil(cx - rad));
    int x1        = int(floor(cx + rad));
    int max_x     = int(p.in_w) - 1;

    float sum = 0.0f, wsum = 0.0f;
    for (int ix = x0; ix <= x1; ix++) {
        float w = mitchell_w_metal((cx - float(ix)) * inv_fs);
        uint sx = uint(clamp(ix, 0, max_x));
        float v = in_y.read(uint2(sx, gid.y)).x;
        sum = fma(w, v, sum);
        wsum += w;
    }

    dst_hy[size_t(gid.y) * size_t(p.out_w) + size_t(gid.x)] =
        (wsum > 1e-6f) ? trunc_half((sum / wsum) * p.bit_scale) : 0.0f;
}

kernel void silo_mitchell_h_uv_metal(
    texture2d<float, access::read> in_uv [[texture(0)]],
    device float2 *dst_huv [[buffer(0)]],
    constant SiloMitchellParams &p [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.out_w || gid.y >= p.in_ch)
        return;

    float scale_x = float(p.in_cw) / float(p.out_w);
    float fs_x    = max(scale_x, 1.0f);
    float inv_fs  = 1.0f / fs_x;
    float rad     = 2.0f * fs_x;
    float ccx     = (float(gid.x) + 0.5f) * scale_x - 0.5f + p.chroma_shift_x;
    int x0        = int(ceil(ccx - rad));
    int x1        = int(floor(ccx + rad));
    int max_x     = int(p.in_cw) - 1;

    float2 sum = float2(0.0f, 0.0f);
    float wsum = 0.0f;
    for (int ix = x0; ix <= x1; ix++) {
        float w = mitchell_w_metal((ccx - float(ix)) * inv_fs);
        uint sx = uint(clamp(ix, 0, max_x));
        float2 c = in_uv.read(uint2(sx, gid.y)).xy;
        sum = fma(float2(w, w), c, sum);
        wsum += w;
    }

    float inv = (wsum > 1e-6f) ? (p.bit_scale / wsum) : 0.0f;
    dst_huv[size_t(gid.y) * size_t(p.out_w) + size_t(gid.x)] = trunc_half2(sum * inv);
}

kernel void silo_mitchell_v_tonemap_444_metal(
    device const float *src_hy [[buffer(0)]],
    device const float2 *src_huv [[buffer(1)]],
    device float2 *dst_tm_uv [[buffer(2)]],
    constant SiloColorResolved &r [[buffer(3)]],
    constant SiloMitchellParams &p [[buffer(4)]],
    texture2d<float, access::write> out_y [[texture(0)]],
    texture3d<float, access::sample> gamut_lut [[texture(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.out_w || gid.y >= p.out_h)
        return;

    float scale_y = float(p.in_h) / float(p.out_h);
    float fs_y    = max(scale_y, 1.0f);
    float inv_fsy = 1.0f / fs_y;
    float rad_y   = 2.0f * fs_y;
    float cy      = (float(gid.y) + 0.5f) * scale_y - 0.5f;
    int y0        = int(ceil(cy - rad_y));
    int y1        = int(floor(cy + rad_y));
    int max_y     = int(p.in_h) - 1;

    float sum_y = 0.0f, wsum_y = 0.0f;
    for (int iy = y0; iy <= y1; iy++) {
        float w = mitchell_w_metal((cy - float(iy)) * inv_fsy);
        int sy = clamp(iy, 0, max_y);
        sum_y = fma(w, src_hy[size_t(sy) * size_t(p.out_w) + size_t(gid.x)], sum_y);
        wsum_y += w;
    }
    float y_val = (wsum_y > 1e-6f) ? (sum_y / wsum_y) : 0.0f;

    float scale_cy = float(p.in_ch) / float(p.out_h);
    float fs_cy    = max(scale_cy, 1.0f);
    float inv_fscy = 1.0f / fs_cy;
    float rad_cy   = 2.0f * fs_cy;
    float ccy      = (float(gid.y) + 0.5f) * scale_cy - 0.5f + p.chroma_shift_y;
    int cy0        = int(ceil(ccy - rad_cy));
    int cy1        = int(floor(ccy + rad_cy));
    int max_cy     = int(p.in_ch) - 1;

    float2 sum_c = float2(0.0f, 0.0f);
    float wsum_c = 0.0f;
    for (int iy = cy0; iy <= cy1; iy++) {
        float w = mitchell_w_metal((ccy - float(iy)) * inv_fscy);
        int sy = clamp(iy, 0, max_cy);
        sum_c = fma(float2(w, w), src_huv[size_t(sy) * size_t(p.out_w) + size_t(gid.x)], sum_c);
        wsum_c += w;
    }
    float2 uv_val = (wsum_c > 1e-6f) ? trunc_half2(sum_c / wsum_c) : float2(0.5f, 0.5f);
    y_val = trunc_half(y_val);

    float3 out_yuv = eval_ycbcr_metal(r, gamut_lut, y_val, uv_val.x, uv_val.y);
    float y_out = trunc_half(out_yuv.x);
    if (k_enable_dither)
        y_out = saturate(y_out + float(bayer_offset(gid.x, gid.y)));

    out_y.write(float4(y_out, 0.0f, 0.0f, 1.0f), gid);
    dst_tm_uv[size_t(gid.y) * size_t(p.out_w) + size_t(gid.x)] = trunc_half2(out_yuv.yz);
}

kernel void silo_chroma_h_mitchell_420_metal(
    device const float2 *src_uv [[buffer(0)]],
    device float2 *dst_uv_h [[buffer(1)]],
    constant SiloMitchellParams &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.out_cw || gid.y >= p.out_h)
        return;

    const float w0 = 128.0f / 288.0f;
    const float w1 =  77.0f / 288.0f;
    const float w2 =   8.0f / 288.0f;
    const float w3 =  -5.0f / 288.0f;

    device const float2 *row = src_uv + size_t(gid.y) * size_t(p.out_w);
    int x = int(gid.x) * 2;
    int max_x = int(p.out_w) - 1;
    float2 xm3 = row[clamp(x - 3, 0, max_x)];
    float2 xm2 = row[clamp(x - 2, 0, max_x)];
    float2 xm1 = row[clamp(x - 1, 0, max_x)];
    float2 x0  = row[clamp(x,     0, max_x)];
    float2 xp1 = row[clamp(x + 1, 0, max_x)];
    float2 xp2 = row[clamp(x + 2, 0, max_x)];
    float2 xp3 = row[clamp(x + 3, 0, max_x)];

    dst_uv_h[size_t(gid.y) * size_t(p.out_cw) + size_t(gid.x)] =
        w0 * x0 + w1 * (xm1 + xp1) + w2 * (xm2 + xp2) + w3 * (xm3 + xp3);
}

kernel void silo_chroma_v_mitchell_420_metal(
    device const float2 *src_uv_h [[buffer(0)]],
    constant SiloMitchellParams &p [[buffer(1)]],
    texture2d<float, access::write> out_uv [[texture(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.out_cw || gid.y >= p.out_ch)
        return;

    const float w0 = 901.0f / 2304.0f;
    const float w1 = 295.0f / 2304.0f;
    const float w2 = -27.0f / 2304.0f;
    const float w3 = -17.0f / 2304.0f;

    int y = int(gid.y) * 2;
    int max_y = int(p.out_h) - 1;
    size_t cw = size_t(p.out_cw);
    size_t cx = size_t(gid.x);
    float2 ym3 = src_uv_h[size_t(clamp(y - 3, 0, max_y)) * cw + cx];
    float2 ym2 = src_uv_h[size_t(clamp(y - 2, 0, max_y)) * cw + cx];
    float2 ym1 = src_uv_h[size_t(clamp(y - 1, 0, max_y)) * cw + cx];
    float2 y0  = src_uv_h[size_t(clamp(y,     0, max_y)) * cw + cx];
    float2 yp1 = src_uv_h[size_t(clamp(y + 1, 0, max_y)) * cw + cx];
    float2 yp2 = src_uv_h[size_t(clamp(y + 2, 0, max_y)) * cw + cx];
    float2 yp3 = src_uv_h[size_t(clamp(y + 3, 0, max_y)) * cw + cx];
    float2 yp4 = src_uv_h[size_t(clamp(y + 4, 0, max_y)) * cw + cx];

    float2 uv = w0 * (y0 + yp1) + w1 * (ym1 + yp2) + w2 * (ym2 + yp3) + w3 * (ym3 + yp4);
    if (k_enable_dither) {
        float dc = float(bayer_offset(gid.x, gid.y));
        uv += float2(dc, dc);
    }
    uv = clamp(uv, 0.0f, 1.0f);
    out_uv.write(float4(uv.x, uv.y, 0.0f, 1.0f), gid);
}

/* ---- Dolby Vision P5 RPU-first linear-light Mitchell scaling kernels ---- */

kernel void silo_dovi_linearize_metal(
    texture2d<float, access::read>   in_y [[texture(0)]],
    texture2d<float, access::sample> in_uv [[texture(1)]],
    device float *dst_rgb [[buffer(0)]],
    constant SiloColorResolved &r [[buffer(1)]],
    constant SiloMitchellParams &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.in_w || gid.y >= p.in_h)
        return;

    float y_val = in_y.read(gid).x * p.bit_scale;
    float u = (float(gid.x) + 0.5f) / float(p.in_w) + p.dv_chroma_dx;
    float v = (float(gid.y) + 0.5f) / float(p.in_h) + p.dv_chroma_dy;
    float2 uv_val = in_uv.sample(s2d_lin, float2(u, v)).xy * p.bit_scale;

    float3 sig = eval_dovi_reshape(r.dovi, float3(y_val, uv_val.x, uv_val.y));
    float3 lmspq_dv = mat3_apply_c(r.yuv_to_rgb, sig) +
                      float3(r.yuv_to_rgb_offset[0], r.yuv_to_rgb_offset[1], r.yuv_to_rgb_offset[2]);
    float3 lms_dv = float3(
        pq_eotf_10k(lmspq_dv.x),
        pq_eotf_10k(lmspq_dv.y),
        pq_eotf_10k(lmspq_dv.z)
    );
    float3 rgb_lin = mat3_apply_c(r.dovi_lms_to_bt2020, lms_dv);
    /* Store PQ-encoded BT.2020 R'G'B' [0..1] (exact match to libplacebo pl_shader_decode_color) */
    size_t idx = size_t(gid.y) * size_t(p.in_w) + size_t(gid.x);
    size_t ps  = size_t(p.dovi_in_plane_stride);
    dst_rgb[idx]          = pq_oetf_10k(rgb_lin.x);
    dst_rgb[ps + idx]     = pq_oetf_10k(rgb_lin.y);
    dst_rgb[2 * ps + idx] = pq_oetf_10k(rgb_lin.z);
}

kernel void silo_mitchell_h_rgb_metal(
    device const float *src_rgb [[buffer(0)]],
    device float *dst_hrgb [[buffer(1)]],
    constant SiloMitchellParams &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.out_w || gid.y >= p.in_h)
        return;

    float scale_x = float(p.in_w) / float(p.out_w);
    float fs_x    = max(scale_x, 1.0f);
    float inv_fs  = 1.0f / fs_x;
    float rad     = 2.0f * fs_x;
    float cx      = (float(gid.x) + 0.5f) * scale_x - 0.5f;
    int x0        = int(ceil(cx - rad));
    int x1        = int(floor(cx + rad));
    int max_x     = int(p.in_w) - 1;

    size_t ips = size_t(p.dovi_in_plane_stride);
    size_t row = size_t(gid.y) * size_t(p.in_w);
    float sr = 0.0f, sg = 0.0f, sb = 0.0f, wsum = 0.0f;
    for (int ix = x0; ix <= x1; ix++) {
        float w = mitchell_w_metal((cx - float(ix)) * inv_fs);
        size_t sidx = row + size_t(clamp(ix, 0, max_x));
        sr = fma(w, src_rgb[sidx],           sr);
        sg = fma(w, src_rgb[ips + sidx],     sg);
        sb = fma(w, src_rgb[2 * ips + sidx], sb);
        wsum += w;
    }

    float inv = (wsum > 1e-6f) ? (1.0f / wsum) : 0.0f;
    size_t hps = size_t(p.dovi_h_plane_stride);
    size_t dst_idx = size_t(gid.y) * size_t(p.out_w) + size_t(gid.x);
    dst_hrgb[dst_idx]           = sr * inv;
    dst_hrgb[hps + dst_idx]     = sg * inv;
    dst_hrgb[2 * hps + dst_idx] = sb * inv;
}

kernel void silo_mitchell_v_tonemap_rgb_metal(
    device const float *src_hrgb [[buffer(0)]],
    device float2 *dst_tm_uv [[buffer(1)]],
    constant SiloColorResolved &r [[buffer(2)]],
    constant SiloMitchellParams &p [[buffer(3)]],
    texture2d<float, access::write> out_y [[texture(0)]],
    texture3d<float, access::sample> gamut_lut [[texture(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.out_w || gid.y >= p.out_h)
        return;

    float scale_y = float(p.in_h) / float(p.out_h);
    float fs_y    = max(scale_y, 1.0f);
    float inv_fsy = 1.0f / fs_y;
    float rad_y   = 2.0f * fs_y;
    float cy      = (float(gid.y) + 0.5f) * scale_y - 0.5f;
    int y0        = int(ceil(cy - rad_y));
    int y1        = int(floor(cy + rad_y));
    int max_y     = int(p.in_h) - 1;

    size_t hps = size_t(p.dovi_h_plane_stride);
    float sr = 0.0f, sg = 0.0f, sb = 0.0f, wsum = 0.0f;
    for (int iy = y0; iy <= y1; iy++) {
        float w = mitchell_w_metal((cy - float(iy)) * inv_fsy);
        size_t sidx = size_t(clamp(iy, 0, max_y)) * size_t(p.out_w) + size_t(gid.x);
        sr = fma(w, src_hrgb[sidx],           sr);
        sg = fma(w, src_hrgb[hps + sidx],     sg);
        sb = fma(w, src_hrgb[2 * hps + sidx], sb);
        wsum += w;
    }

    float inv = (wsum > 1e-6f) ? (1.0f / wsum) : 0.0f;
    float3 rgb10k = float3(
        pq_eotf_10k(sr * inv),
        pq_eotf_10k(sg * inv),
        pq_eotf_10k(sb * inv)
    );
    float3 lms10k = mat3_apply_c(r.src_rgb_to_lms, rgb10k);
    float3 out_yuv = eval_from_lms10k_metal(r, lms10k, gamut_lut);

    float y_out = out_yuv.x;
    if (k_enable_dither)
        y_out = saturate(y_out + float(bayer_offset(gid.x, gid.y)));

    out_y.write(float4(y_out, 0.0f, 0.0f, 1.0f), gid);
    dst_tm_uv[size_t(gid.y) * size_t(p.out_w) + size_t(gid.x)] = trunc_half2(out_yuv.yz);
}
