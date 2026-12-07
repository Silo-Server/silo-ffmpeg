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

static inline float safe_pow(float x, float y)
{
    return (x > 0.0f) ? pow(x, y) : 0.0f;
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

/*
 * Generate N x N x N RGBA16F 3D LUT in flat staging buffer.
 * Layout matches clEnqueueCopyBufferToImage(width=N, height=N, depth=N):
 *   x = icb (Cb axis), y = icr (Cr axis), z = iy (Y axis)
 *   texel = [Y_out, Cb_out, Cr_out, 0] in IEEE-754 half4.
 */
__kernel void silo_lut_gen_cl(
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
        float C = sqrt(ipt.y * ipt.y + ipt.z * ipt.z);
        float h = (C > 1e-7f) ? atan2(ipt.z, ipt.y) : 0.0f;
        float maxC = eval_hue_max_c(r, h);

        float3 src_rgb = ipt_to_rgb10k(r->src_lms_to_rgb, ipt);
        float3 mapped  = rgb10k_to_ipt(r->dst_rgb_to_lms, src_rgb);

        float k = smoothstep_cl(r->perceptual_deadzone, 1.0f, C / maxC) * r->perceptual_strength;
        ipt = mix(ipt, mapped, k);

        dst_rgb10k = ipt_to_rgb10k(r->dst_lms_to_rgb, ipt);
        float maxRGB = fmax(dst_rgb10k.x, fmax(dst_rgb10k.y, dst_rgb10k.z));
        dst_rgb10k.x = fmax(softclip_val(dst_rgb10k.x, maxRGB, r->gamut_max_rgb, r->softclip_knee), r->gamut_min_rgb);
        dst_rgb10k.y = fmax(softclip_val(dst_rgb10k.y, maxRGB, r->gamut_max_rgb, r->softclip_knee), r->gamut_min_rgb);
        dst_rgb10k.z = fmax(softclip_val(dst_rgb10k.z, maxRGB, r->gamut_max_rgb, r->softclip_knee), r->gamut_min_rgb);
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
    yuv = clamp(yuv, 0.0f, 1.0f);

    lut_out[idx] = (ushort4)(f32_to_f16(yuv.x), f32_to_f16(yuv.y), f32_to_f16(yuv.z), (ushort)0);
}

/* ---- Samplers for 3D LUT and 2D source images ---- */
__constant sampler_t lut_sampler =
    CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;

__constant sampler_t linear_sampler =
    CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;

__constant sampler_t nearest_sampler =
    CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_NEAREST;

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
