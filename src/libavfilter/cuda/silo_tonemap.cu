/*
 * Silo CUDA HDR-to-SDR tone-mapping & fused scaling kernels.
 *
 * Compiled via clang --enable-cuda-llvm with compat/cuda/cuda_runtime.h
 * (no external CUDA SDK headers required).
 *
 * 3D LUT storage formats:
 *   1. Linear-Residual RGBA8 (default high / fast):
 *      - 32-bit/voxel (1.10 MB @ 65^3, 470 KB @ 49^3) -> full 32-bit TMU rate!
 *      - R = round(Y_out * 255), A = round((Y_out * 255 - R) * 254 + 127).
 *        By linearity of trilinear interpolation T:
 *          T(R) + T(Y_exact - R) == T(Y_exact)
 *        yielding ~17-bit effective luma precision with zero wrap artifacts.
 *      - G, B = C-infinity algebraic-companded Cb, Cr centered at exact 128
 *        (q = a*d / sqrt(1 + k*d^2), a=3.0 -> ~0.33 LSB precision near neutral
 *        gray with zero curvature bias at 128 and 1-cycle rsqrtf decode).
 *   2. Pre-scaled RGBA16F (ultra):
 *      - 64-bit/voxel half4 storing [Y*255, Cb*255, Cr*255, 0] for full
 *        floating-point precision across all three channels.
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

#include "../silo_color.h"

typedef unsigned long long cudaSurfaceObject_t;

#define SILO_PQ_M1 (2610.0f / 16384.0f)
#define SILO_PQ_M2 (2523.0f / 32.0f)
#define SILO_PQ_C1 (3424.0f / 4096.0f)
#define SILO_PQ_C2 (2413.0f / 128.0f)
#define SILO_PQ_C3 (2392.0f / 128.0f)

#define SILO_HLG_A 0.17883277f
#define SILO_HLG_B 0.28466892f
#define SILO_HLG_C 0.55991073f

#define SILO_PI       3.14159265358979323846f
#define SILO_HALF_PI  1.57079632679489661923f
#define SILO_LOG2E    1.44269504088896340736f

#define SILO_FMT_P010    0
#define SILO_FMT_P016    1
#define SILO_FMT_NV12    2
#define SILO_FMT_YUV420P 3

/* C-infinity algebraic chroma compander centered at exact 128:
 *   q = (A * d) / sqrt(1 + K * d^2),  d = c255 - 128
 *   d = q * rsqrt(A^2 - K * q^2)
 * Maps d=0 -> q=0 (g8=127, exact 128), d=+127 -> q=+126 (g8=253, exact 255),
 * and gives 3x finer quantization (~0.33 LSB) in the critical neutral/skin band. */
#define SILO_U8C_A  3.0f
#define SILO_U8C_A2 (SILO_U8C_A * SILO_U8C_A)
#define SILO_U8C_K  ((SILO_U8C_A2 / (126.0f * 126.0f)) - (1.0f / (127.0f * 127.0f)))

/* ---- Low-level PTX helpers ---- */

static __inline__ __device__ float silo_fminf(float a, float b)
{
    return a < b ? a : b;
}

static __inline__ __device__ float silo_fmaxf(float a, float b)
{
    return a > b ? a : b;
}

static __inline__ __device__ float silo_clampf(float x, float lo, float hi)
{
    return silo_fminf(silo_fmaxf(x, lo), hi);
}

static __inline__ __device__ float silo_mixf(float a, float b, float t)
{
    return a + (b - a) * t;
}

static __inline__ __device__ float silo_fmaf(float a, float b, float c)
{
    return __builtin_fmaf(a, b, c);
}

static __inline__ __device__ float silo_expf(float a)
{
    return __nvvm_ex2_approx_f(a * SILO_LOG2E);
}

static __inline__ __device__ float silo_powf(float a, float b)
{
    if (a <= 0.0f)
        return (b == 0.0f) ? 1.0f : 0.0f;
    return __nvvm_ex2_approx_f(__nvvm_lg2_approx_f(a) * b);
}

static __inline__ __device__ float silo_atan_unit(float x)
{
    float x2 = x * x;
    return x * (0.99997726f + x2 * (-0.33262347f + x2 * (0.19354346f +
           x2 * (-0.11643287f + x2 * (0.05265332f - 0.01172120f * x2)))));
}

static __inline__ __device__ float silo_atan2f(float y, float x)
{
    float ax = fabsf(x);
    float ay = fabsf(y);
    if (ax == 0.0f && ay == 0.0f)
        return 0.0f;
    if (ax >= ay) {
        float a = silo_atan_unit(y / x);
        if (x < 0.0f)
            a += (y >= 0.0f) ? SILO_PI : -SILO_PI;
        return a;
    } else {
        float base = (y >= 0.0f) ? SILO_HALF_PI : -SILO_HALF_PI;
        return base - silo_atan_unit(x / y);
    }
}

#define SILO_GAMUT_LUT_I 48
#define SILO_GAMUT_LUT_C 32
#define SILO_GAMUT_LUT_H 256

static __inline__ __device__ float silo_sinf(float x)
{
    float r;
    asm("sin.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

static __inline__ __device__ float silo_cosf(float x)
{
    float r;
    asm("cos.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

static __inline__ __device__ unsigned short silo_f2u16(float v)
{
    float c = __saturatef(v) * 65535.0f;
    unsigned int r;
    asm("cvt.rni.u32.f32 %0, %1;" : "=r"(r) : "f"(c));
    return (unsigned short)r;
}

static __inline__ __device__ unsigned short silo_float_to_half_rn(float f)
{
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

/* Truncate (round toward zero) to half-float precision. A renderer that keeps its scaled image in a
 * 16-bit float target stores it this way; matching it decides which way flat areas round in 8 bits. */
static __inline__ __device__ float silo_trunc_half(float f)
{
    unsigned short h;
    float r;
    asm("cvt.rz.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
    return r;
}

static __inline__ __device__ unsigned int silo_f2u8_fast(float v)
{
    unsigned int r;
    asm("cvt.rni.u32.f32 %0, %1;" : "=r"(r) : "f"(v));
    return r;
}

static __inline__ __device__ unsigned int silo_f2u8_255(float v)
{
    float c = silo_clampf(v, 0.0f, 255.0f);
    unsigned int r;
    asm("cvt.rni.u32.f32 %0, %1;" : "=r"(r) : "f"(c));
    return r;
}

static __inline__ __device__ float silo_rsqrtf(float x)
{
    float r;
    asm("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

static __inline__ __device__ float silo_decode_u8c_from_q(float q)
{
    return silo_fmaf(q, silo_rsqrtf(silo_fmaf(-SILO_U8C_K, q * q, SILO_U8C_A2)), 128.0f);
}

static __inline__ __device__ unsigned int silo_encode_u8c(float c_norm)
{
    float d = __saturatef(c_norm) * 255.0f - 128.0f;
    float q = (SILO_U8C_A * d) * silo_rsqrtf(silo_fmaf(SILO_U8C_K, d * d, 1.0f));
    return silo_f2u8_255(q + 127.0f);
}

static __inline__ __device__ float4 silo_tex3d_f4(cudaTextureObject_t tex, float x, float y, float z)
{
    float4 ret;
    float zero = 0.0f;
    asm("tex.3d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %8}];"
        : "=f"(ret.x), "=f"(ret.y), "=f"(ret.z), "=f"(ret.w)
        : "l"(tex), "f"(x), "f"(y), "f"(z), "f"(zero));
    return ret;
}

static __inline__ __device__ float silo_shfl_down_f32(float v, int delta)
{
    float out;
    asm volatile("shfl.sync.down.b32 %0, %1, %2, 31, 0xffffffff;"
                 : "=f"(out) : "f"(v), "r"(delta));
    return out;
}

static __inline__ __device__ void silo_surf3d_write_half4(
    cudaSurfaceObject_t surf, int x, int y, int z,
    unsigned short h0, unsigned short h1, unsigned short h2, unsigned short h3)
{
    int xb = x << 3;
    int zero = 0;
    unsigned int lo = (unsigned int)h0 | ((unsigned int)h1 << 16);
    unsigned int hi = (unsigned int)h2 | ((unsigned int)h3 << 16);
    asm volatile("sust.b.3d.v2.b32.trap [%0, {%1, %2, %3, %4}], {%5, %6};"
                 :
                 : "l"(surf), "r"(xb), "r"(y), "r"(z), "r"(zero),
                   "r"(lo), "r"(hi));
}

static __inline__ __device__ void silo_surf3d_write_u8x4(
    cudaSurfaceObject_t surf, int x, int y, int z,
    unsigned int packed_rgba8)
{
    int xb = x << 2;
    int zero = 0;
    asm volatile("sust.b.3d.b32.trap [%0, {%1, %2, %3, %4}], %5;"
                 :
                 : "l"(surf), "r"(xb), "r"(y), "r"(z), "r"(zero),
                   "r"(packed_rgba8));
}

static __inline__ __device__ float silo_bayer8x8(int x, int y)
{
    static const unsigned char bayer[64] = {
         0, 32,  8, 40,  2, 34, 10, 42,
        48, 16, 56, 24, 50, 18, 58, 26,
        12, 44,  4, 36, 14, 46,  6, 38,
        60, 28, 52, 20, 62, 30, 54, 22,
         3, 35, 11, 43,  1, 33,  9, 41,
        51, 19, 59, 27, 49, 17, 57, 25,
        15, 47,  7, 39, 13, 45,  5, 37,
        63, 31, 55, 23, 61, 29, 53, 21
    };
    unsigned int idx = ((unsigned int)(y & 7) << 3) | (unsigned int)(x & 7);
    return ((float)bayer[idx] + 0.5f) * (1.0f / 64.0f) - 0.5f;
}

/* Decode 3D LUT texel to [0..255] float3 for both u8res and RGBA16F formats */
static __inline__ __device__ float3 silo_decode_lut_255(float4 p, int is_u8res)
{
    if (is_u8res) {
        const float a_sc = 255.0f / 254.0f;
        const float a_of = -127.0f / 254.0f;
        float qu = silo_fmaf(p.y, 255.0f, -127.0f);
        float qv = silo_fmaf(p.z, 255.0f, -127.0f);
        return make_float3(
            silo_fmaf(p.x, 255.0f, silo_fmaf(p.w, a_sc, a_of)),
            silo_decode_u8c_from_q(qu),
            silo_decode_u8c_from_q(qv));
    }
    return make_float3(p.x, p.y, p.z);
}

/* ---- Exact device replica of silo_color_eval_ycbcr() ---- */

static __inline__ __device__ float dev_smoothstepf(float e0, float e1, float x)
{
    if (e0 == e1)
        return x < e0 ? 0.0f : 1.0f;
    float t = __saturatef((x - e0) / (e1 - e0));
    return t * t * (3.0f - 2.0f * t);
}

static __inline__ __device__ float dev_pq_eotf_10k(float x)
{
    x = __saturatef(x);
    float xp = silo_powf(x, 1.0f / SILO_PQ_M2);
    float num = silo_fmaxf(xp - SILO_PQ_C1, 0.0f);
    float den = silo_fmaxf(SILO_PQ_C2 - SILO_PQ_C3 * xp, 1e-12f);
    return silo_powf(num / den, 1.0f / SILO_PQ_M1);
}

static __inline__ __device__ float dev_pq_oetf_10k(float x)
{
    x = silo_fmaxf(x, 0.0f);
    float xp = silo_powf(x, SILO_PQ_M1);
    float v = (SILO_PQ_C1 + SILO_PQ_C2 * xp) / (1.0f + SILO_PQ_C3 * xp);
    return silo_powf(silo_fmaxf(v, 0.0f), SILO_PQ_M2);
}

static __inline__ __device__ void dev_mat3_apply(const float m[3][3], const float in[3], float out[3])
{
    float x = m[0][0] * in[0] + m[0][1] * in[1] + m[0][2] * in[2];
    float y = m[1][0] * in[0] + m[1][1] * in[1] + m[1][2] * in[2];
    float z = m[2][0] * in[0] + m[2][1] * in[1] + m[2][2] * in[2];
    out[0] = x;
    out[1] = y;
    out[2] = z;
}

static __inline__ __device__ void dev_lms2ipt(const float lmspq[3], float ipt[3])
{
    ipt[0] =  0.4000f * lmspq[0] +  0.4000f * lmspq[1] +  0.2000f * lmspq[2];
    ipt[1] =  4.4550f * lmspq[0] -  4.8510f * lmspq[1] +  0.3960f * lmspq[2];
    ipt[2] =  0.8056f * lmspq[0] +  0.3572f * lmspq[1] -  1.1628f * lmspq[2];
}

static __inline__ __device__ void dev_ipt2lms(const float ipt[3], float lmspq[3])
{
    lmspq[0] = ipt[0] + 0.0975689f * ipt[1] + 0.205226f * ipt[2];
    lmspq[1] = ipt[0] - 0.1138760f * ipt[1] + 0.133217f * ipt[2];
    lmspq[2] = ipt[0] + 0.0326151f * ipt[1] - 0.676887f * ipt[2];
}

static __inline__ __device__ void dev_rgb10k_to_ipt(const float rgb2lms[3][3], const float rgb[3], float ipt[3])
{
    float lms[3];
    dev_mat3_apply(rgb2lms, rgb, lms);
    float lmspq[3] = {
        dev_pq_oetf_10k(lms[0]),
        dev_pq_oetf_10k(lms[1]),
        dev_pq_oetf_10k(lms[2]),
    };
    dev_lms2ipt(lmspq, ipt);
}

static __inline__ __device__ void dev_ipt_to_rgb10k(const float lms2rgb[3][3], const float ipt[3], float rgb[3])
{
    float lmspq[3];
    dev_ipt2lms(ipt, lmspq);
    float lms[3] = {
        dev_pq_eotf_10k(lmspq[0]),
        dev_pq_eotf_10k(lmspq[1]),
        dev_pq_eotf_10k(lmspq[2]),
    };
    dev_mat3_apply(lms2rgb, lms, rgb);
}

static __inline__ __device__ float dev_eval_eetf_lut(const SiloColorResolved *r, float x_pq)
{
    float u = __saturatef(x_pq * r->tm_lut_scale + r->tm_lut_offset);
    float f = u * (float)(SILO_EETF_LUT_SIZE - 1);
    int idx = (int)f;
    if (idx < 0)
        return r->eetf_lut[0];
    if (idx >= SILO_EETF_LUT_SIZE - 1)
        return r->eetf_lut[SILO_EETF_LUT_SIZE - 1];
    float frac = f - (float)idx;
    return silo_mixf(r->eetf_lut[idx], r->eetf_lut[idx + 1], frac);
}

static __inline__ __device__ float dev_eval_hue_max_c(const SiloColorResolved *r, float hue)
{
    float u = hue * (0.5f / SILO_PI) + 0.5f;
    u = u - floorf(u);
    float f = u * (float)(SILO_HUE_LUT_SIZE - 1);
    int idx = (int)f;
    if (idx < 0)
        return r->hue_max_c[0];
    if (idx >= SILO_HUE_LUT_SIZE - 1)
        return r->hue_max_c[SILO_HUE_LUT_SIZE - 1];
    float frac = f - (float)idx;
    return silo_mixf(r->hue_max_c[idx], r->hue_max_c[idx + 1], frac);
}

static __inline__ __device__ float dev_softclip_val(float value, float source, float target, float knee)
{
    if (target <= 0.0f)
        return 0.0f;
    float peak = source / target;
    float x = silo_fminf(value / target, peak);
    if (x <= knee || peak <= 1.0f)
        return value;
    float a = -knee * knee * (peak - 1.0f) / silo_fmaxf(knee * knee - 2.0f * knee + peak, 1e-6f);
    float b = (knee * knee - 2.0f * knee * peak + peak) / silo_fmaxf(peak - 1.0f, 1e-6f);
    float sc = (b * b + 2.0f * b * knee + knee * knee) / silo_fmaxf(b - a, 1e-6f);
    return sc * (x + a) / silo_fmaxf(x + b, 1e-6f) * target;
}

static __inline__ __device__ void dev_eval_dovi_reshape(const SiloDoviParams *dv, float sig[3])
{
    float in[3] = {
        __saturatef(sig[0]),
        __saturatef(sig[1]),
        __saturatef(sig[2]),
    };
    for (int c = 0; c < 3; c++) {
        const SiloDoviComp *comp = &dv->comp[c];
        if (comp->num_pivots < 2) {
            sig[c] = in[c];
            continue;
        }
        float s = in[c];
        int seg = 0;
        for (int i = 1; i < comp->num_pivots - 1; i++) {
            if (s >= comp->pivots[i])
                seg = i;
        }
        float out;
        if (comp->method[seg] == 0) {
            out = (comp->poly_coeffs[seg][2] * s + comp->poly_coeffs[seg][1]) * s +
                  comp->poly_coeffs[seg][0];
        } else {
            int order = comp->mmr_order[seg];
            float r0 = in[0], r1 = in[1], r2 = in[2];
            float rr0 = r0 * r1;
            float rr1 = r0 * r2;
            float rr2 = r1 * r2;
            float rr3 = rr0 * r2;
            float v0 = r0, v1 = r1, v2 = r2;
            float w0 = rr0, w1 = rr1, w2 = rr2, w3 = rr3;
            out = comp->mmr_constant[seg];
            for (int j = 0; j < order && j < 3; j++) {
                const float *mc = comp->mmr_coeffs[seg][j];
                out += mc[0] * v0 + mc[1] * v1 + mc[2] * v2 +
                       mc[3] * w0 + mc[4] * w1 + mc[5] * w2 + mc[6] * w3;
                v0 *= r0; v1 *= r1; v2 *= r2;
                w0 *= rr0; w1 *= rr1; w2 *= rr2; w3 *= rr3;
            }
        }
        sig[c] = silo_clampf(out, comp->pivots[0], comp->pivots[comp->num_pivots - 1]);
    }
}

static __inline__ __device__ void dev_eval_lms10k_to_sdr_lin(
    const SiloColorResolved * __restrict__ r,
    const float lms10k[3],
    cudaTextureObject_t gamut_tex,
    float sdr_lin[3])
{
    float lmspq[3] = {
        dev_pq_oetf_10k(lms10k[0]),
        dev_pq_oetf_10k(lms10k[1]),
        dev_pq_oetf_10k(lms10k[2]),
    };
    float ipt[3];
    dev_lms2ipt(lmspq, ipt);

    if (r->need_tone_map) {
        float i_orig = ipt[0];
        float i_new = dev_eval_eetf_lut(r, i_orig);
        ipt[0] = i_new;

        float h_orig = ((i_orig - 6.0f) * i_orig + 9.0f) * i_orig;
        float h_new  = ((i_new  - 6.0f) * i_new  + 9.0f) * i_new;
        float sat = 1.0f;
        if (i_new > 1e-6f && h_orig > 1e-6f)
            sat = silo_fminf(i_orig / i_new, h_new / h_orig);
        else if (i_new <= 1e-6f)
            sat = 0.0f;
        ipt[1] *= sat;
        ipt[2] *= sat;
    }

    float dst_rgb10k[3];
    if (r->need_gamut_map && r->gamut_mode == SILO_GAMUT_PERCEPTUAL) {
        if (gamut_tex != 0) {
            float rng = silo_fmaxf(r->gamut_max_pq - r->gamut_min_pq, 1e-6f);
            float uI = __saturatef((ipt[0] - r->gamut_min_pq) / rng);
            float uC = __saturatef(2.0f * sqrtf(ipt[1] * ipt[1] + ipt[2] * ipt[2]));
            float uH = __saturatef(silo_atan2f(ipt[2], ipt[1]) * (0.5f / SILO_PI) + 0.5f);

            float tx = uI * ((float)(SILO_GAMUT_LUT_I - 1) / (float)SILO_GAMUT_LUT_I) + (0.5f / (float)SILO_GAMUT_LUT_I);
            float ty = uC * ((float)(SILO_GAMUT_LUT_C - 1) / (float)SILO_GAMUT_LUT_C) + (0.5f / (float)SILO_GAMUT_LUT_C);
            float tz = uH * ((float)(SILO_GAMUT_LUT_H - 1) / (float)SILO_GAMUT_LUT_H) + (0.5f / (float)SILO_GAMUT_LUT_H);
            float4 g = silo_tex3d_f4(gamut_tex, tx, ty, tz);
            ipt[0] = g.x;
            ipt[1] = g.y - (32768.0f / 65535.0f);
            ipt[2] = g.z - (32768.0f / 65535.0f);
            dev_ipt_to_rgb10k(r->dst_lms_to_rgb, ipt, dst_rgb10k);
        } else {
            float C = sqrtf(ipt[1] * ipt[1] + ipt[2] * ipt[2]);
            float h = silo_atan2f(ipt[2], ipt[1]);
            float maxC = dev_eval_hue_max_c(r, h);

            float src_rgb[3], mapped[3];
            dev_ipt_to_rgb10k(r->src_lms_to_rgb, ipt, src_rgb);
            dev_rgb10k_to_ipt(r->dst_rgb_to_lms, src_rgb, mapped);

            float k = dev_smoothstepf(r->perceptual_deadzone, 1.0f, C / maxC) * r->perceptual_strength;
            ipt[0] = silo_mixf(ipt[0], mapped[0], k);
            ipt[1] = silo_mixf(ipt[1], mapped[1], k);
            ipt[2] = silo_mixf(ipt[2], mapped[2], k);

            dev_ipt_to_rgb10k(r->dst_lms_to_rgb, ipt, dst_rgb10k);
            float maxRGB = silo_fmaxf(dst_rgb10k[0], silo_fmaxf(dst_rgb10k[1], dst_rgb10k[2]));
            for (int c = 0; c < 3; c++) {
                dst_rgb10k[c] = silo_fmaxf(
                    dev_softclip_val(dst_rgb10k[c], maxRGB, r->gamut_max_rgb, r->softclip_knee),
                    r->gamut_min_rgb);
            }
        }
    } else {
        dev_ipt_to_rgb10k(r->dst_lms_to_rgb, ipt, dst_rgb10k);
    }

    const float k10k_to_sdr = 10000.0f / SILO_SDR_WHITE_NITS;
    sdr_lin[0] = dst_rgb10k[0] * k10k_to_sdr;
    sdr_lin[1] = dst_rgb10k[1] * k10k_to_sdr;
    sdr_lin[2] = dst_rgb10k[2] * k10k_to_sdr;
}

static __inline__ __device__ void dev_encode_sdr_lin_to_ycbcr(
    const SiloColorResolved * __restrict__ r,
    const float sdr_lin[3],
    float *y_out, float *cb_out, float *cr_out)
{
    float rgb_out[3];
    for (int c = 0; c < 3; c++) {
        float lin = sdr_lin[c];
        if (r->dst_trc == SILO_OUT_TRC_BT1886) {
            float v = __saturatef(lin);
            rgb_out[c] = __saturatef(silo_powf(v * r->bt1886_inv_a, 1.0f / 2.4f) - r->bt1886_b);
        } else if (r->dst_trc == SILO_OUT_TRC_BT709) {
            float v = __saturatef((lin - r->dst_min_norm) / (r->dst_max_norm - r->dst_min_norm));
            rgb_out[c] = (v < 0.018f) ? (4.5f * v) : (1.099f * silo_powf(v, 0.45f) - 0.099f);
        } else if (r->dst_trc == SILO_OUT_TRC_SRGB) {
            float v = __saturatef((lin - r->dst_min_norm) / (r->dst_max_norm - r->dst_min_norm));
            rgb_out[c] = (v < 0.0031308f) ? (12.92f * v) : (1.055f * silo_powf(v, 1.0f / 2.4f) - 0.055f);
        } else {
            float v = __saturatef((lin - r->dst_min_norm) / (r->dst_max_norm - r->dst_min_norm));
            rgb_out[c] = silo_powf(v, 1.0f / 2.2f);
        }
    }

    float yuv[3];
    dev_mat3_apply(r->rgb_to_yuv, rgb_out, yuv);
    *y_out  = __saturatef(yuv[0] + r->rgb_to_yuv_offset[0]);
    *cb_out = __saturatef(yuv[1] + r->rgb_to_yuv_offset[1]);
    *cr_out = __saturatef(yuv[2] + r->rgb_to_yuv_offset[2]);
}

static __inline__ __device__ void dev_eval_from_lms10k(
    const SiloColorResolved * __restrict__ r,
    const float lms10k[3],
    cudaTextureObject_t gamut_tex,
    float *y_out, float *cb_out, float *cr_out)
{
    float sdr_lin[3];
    dev_eval_lms10k_to_sdr_lin(r, lms10k, gamut_tex, sdr_lin);
    dev_encode_sdr_lin_to_ycbcr(r, sdr_lin, y_out, cb_out, cr_out);
}

static __inline__ __device__ void dev_eval_ycbcr(
    const SiloColorResolved * __restrict__ r,
    cudaTextureObject_t gamut_tex,
    float y_in, float cb_in, float cr_in,
    float *y_out, float *cb_out, float *cr_out)
{
    float sig[3] = {y_in, cb_in, cr_in};
    float lms10k[3];

    if (r->src_is_dovi_ipt) {
        dev_eval_dovi_reshape(&r->dovi, sig);
        float lmspq_dv[3];
        dev_mat3_apply(r->yuv_to_rgb, sig, lmspq_dv);
        lmspq_dv[0] += r->yuv_to_rgb_offset[0];
        lmspq_dv[1] += r->yuv_to_rgb_offset[1];
        lmspq_dv[2] += r->yuv_to_rgb_offset[2];

        float lms_dv[3] = {
            dev_pq_eotf_10k(lmspq_dv[0]),
            dev_pq_eotf_10k(lmspq_dv[1]),
            dev_pq_eotf_10k(lmspq_dv[2]),
        };
        float rgb_bt2020[3];
        dev_mat3_apply(r->dovi_lms_to_bt2020, lms_dv, rgb_bt2020);
        rgb_bt2020[0] = silo_fmaxf(rgb_bt2020[0], 0.0f);
        rgb_bt2020[1] = silo_fmaxf(rgb_bt2020[1], 0.0f);
        rgb_bt2020[2] = silo_fmaxf(rgb_bt2020[2], 0.0f);
        dev_mat3_apply(r->src_rgb_to_lms, rgb_bt2020, lms10k);
    } else {
        float rgb_nl[3];
        dev_mat3_apply(r->yuv_to_rgb, sig, rgb_nl);
        rgb_nl[0] += r->yuv_to_rgb_offset[0];
        rgb_nl[1] += r->yuv_to_rgb_offset[1];
        rgb_nl[2] += r->yuv_to_rgb_offset[2];

        float rgb10k[3];
        if (r->src_trc == SILO_TRC_PQ) {
            rgb10k[0] = dev_pq_eotf_10k(rgb_nl[0]);
            rgb10k[1] = dev_pq_eotf_10k(rgb_nl[1]);
            rgb10k[2] = dev_pq_eotf_10k(rgb_nl[2]);
        } else if (r->src_trc == SILO_TRC_HLG) {
            const float b = r->hlg_black_lift;
            const float scale_b = 1.0f - b;
            float e[3];
            for (int c = 0; c < 3; c++) {
                float v = scale_b * silo_fmaxf(rgb_nl[c], 0.0f) + b;
                if (v <= 0.5f)
                    e[c] = 4.0f * v * v;
                else
                    e[c] = silo_expf((v - SILO_HLG_C) / SILO_HLG_A) + SILO_HLG_B;
                e[c] *= (1.0f / 12.0f);
            }
            float ys = silo_fmaxf(r->src_luma_coeffs[0] * e[0] +
                                  r->src_luma_coeffs[1] * e[1] +
                                  r->src_luma_coeffs[2] * e[2], 0.0f);
            float ootf = r->hlg_peak_norm * silo_powf(ys, r->hlg_gamma - 1.0f) *
                         (SILO_SDR_WHITE_NITS / 10000.0f);
            rgb10k[0] = e[0] * ootf;
            rgb10k[1] = e[1] * ootf;
            rgb10k[2] = e[2] * ootf;
        } else {
            const float sdr_to_10k = SILO_SDR_WHITE_NITS / 10000.0f;
            for (int c = 0; c < 3; c++) {
                float v = __saturatef(rgb_nl[c]);
                rgb10k[c] = silo_powf(v, 2.4f) * sdr_to_10k;
            }
        }
        dev_mat3_apply(r->src_rgb_to_lms, rgb10k, lms10k);
    }

    dev_eval_from_lms10k(r, lms10k, gamut_tex, y_out, cb_out, cr_out);
}

/* ============================================================================
 * KERNEL 0: On-GPU 48x32x256 ICh Perceptual Gamut 3D LUT (RGBA16_UNORM)
 * Built once per stream (primaries/target change); replaces 18 powf()/px with 1 tex3D!
 * ============================================================================ */

extern "C" __global__ void silo_gamut_lut_gen_u16(
    cudaSurfaceObject_t surf3d,
    const SiloColorResolved * __restrict__ r)
{
    int ii = blockIdx.x * blockDim.x + threadIdx.x;
    int ic = blockIdx.y * blockDim.y + threadIdx.y;
    int ih = blockIdx.z * blockDim.z + threadIdx.z;
    if (ii >= SILO_GAMUT_LUT_I || ic >= SILO_GAMUT_LUT_C || ih >= SILO_GAMUT_LUT_H)
        return;

    float I = silo_mixf(r->gamut_min_pq, r->gamut_max_pq, (float)ii / (float)(SILO_GAMUT_LUT_I - 1));
    float C = 0.5f * ((float)ic / (float)(SILO_GAMUT_LUT_C - 1));
    float h = -SILO_PI + 2.0f * SILO_PI * ((float)ih / (float)(SILO_GAMUT_LUT_H - 1));

    float ipt[3] = { I, C * silo_cosf(h), C * silo_sinf(h) };
    float maxC = dev_eval_hue_max_c(r, h);

    float src_rgb[3], mapped[3];
    dev_ipt_to_rgb10k(r->src_lms_to_rgb, ipt, src_rgb);
    dev_rgb10k_to_ipt(r->dst_rgb_to_lms, src_rgb, mapped);

    float k = dev_smoothstepf(r->perceptual_deadzone, 1.0f, C / maxC) * r->perceptual_strength;
    ipt[0] = silo_mixf(ipt[0], mapped[0], k);
    ipt[1] = silo_mixf(ipt[1], mapped[1], k);
    ipt[2] = silo_mixf(ipt[2], mapped[2], k);

    float dst_rgb[3];
    dev_ipt_to_rgb10k(r->dst_lms_to_rgb, ipt, dst_rgb);
    float maxRGB = silo_fmaxf(dst_rgb[0], silo_fmaxf(dst_rgb[1], dst_rgb[2]));
    for (int c = 0; c < 3; c++) {
        dst_rgb[c] = silo_fmaxf(
            dev_softclip_val(dst_rgb[c], maxRGB, r->gamut_max_rgb, r->softclip_knee),
            r->gamut_min_rgb);
    }

    float out_ipt[3];
    dev_rgb10k_to_ipt(r->dst_rgb_to_lms, dst_rgb, out_ipt);

    unsigned short uI = silo_f2u16(out_ipt[0]);
    unsigned short uP = silo_f2u16(out_ipt[1] + (32768.0f / 65535.0f));
    unsigned short uT = silo_f2u16(out_ipt[2] + (32768.0f / 65535.0f));
    silo_surf3d_write_half4(surf3d, ii, ic, ih, uI, uP, uT, 65535);
}

/* ============================================================================
 * KERNEL 1A: On-GPU N^3 3D LUT generator — Linear-Residual RGBA8 (32-bit/voxel)
 * ============================================================================ */

extern "C" __global__ void silo_lut_gen_u8res(
    cudaSurfaceObject_t surf3d,
    const SiloColorResolved * __restrict__ params,
    cudaTextureObject_t gamut_tex,
    int lut_n)
{
    int icb = blockIdx.x * blockDim.x + threadIdx.x;
    int icr = blockIdx.y * blockDim.y + threadIdx.y;
    int iy  = blockIdx.z * blockDim.z + threadIdx.z;
    if (icb >= lut_n || icr >= lut_n || iy >= lut_n)
        return;

    float inv_n1 = 1.0f / (float)(lut_n - 1);
    float y  = params->lut_min[0] + ((float)iy  * inv_n1) * (params->lut_max[0] - params->lut_min[0]);
    float cb = params->lut_min[1] + ((float)icb * inv_n1) * (params->lut_max[1] - params->lut_min[1]);
    float cr = params->lut_min[2] + ((float)icr * inv_n1) * (params->lut_max[2] - params->lut_min[2]);

    float oy, ocb, ocr;
    dev_eval_ycbcr(params, gamut_tex, y, cb, cr, &oy, &ocb, &ocr);

    /* Exact linear-residual Y split: R in [0..255], A in [0..254] (center 127 = 0.0) */
    float y255 = __saturatef(oy) * 255.0f;
    float yq = floorf(y255 + 0.5f);
    float yerr = y255 - yq;
    unsigned int r8 = (unsigned int)yq;
    unsigned int a8 = silo_f2u8_255(yerr * 254.0f + 127.0f);

    /* C-infinity algebraic-companded Cb/Cr centered at exact 128 -> g8/b8=127 */
    unsigned int g8 = silo_encode_u8c(ocb);
    unsigned int b8 = silo_encode_u8c(ocr);

    unsigned int packed = r8 | (g8 << 8) | (b8 << 16) | (a8 << 24);
    silo_surf3d_write_u8x4(surf3d, icb, icr, iy, packed);
}

/* ============================================================================
 * KERNEL 1B: On-GPU N^3 3D LUT generator — Pre-scaled RGBA16F (64-bit/voxel)
 * ============================================================================ */

extern "C" __global__ void silo_lut_gen_f16(
    cudaSurfaceObject_t surf3d,
    const SiloColorResolved * __restrict__ params,
    cudaTextureObject_t gamut_tex,
    int lut_n)
{
    int icb = blockIdx.x * blockDim.x + threadIdx.x;
    int icr = blockIdx.y * blockDim.y + threadIdx.y;
    int iy  = blockIdx.z * blockDim.z + threadIdx.z;
    if (icb >= lut_n || icr >= lut_n || iy >= lut_n)
        return;

    float inv_n1 = 1.0f / (float)(lut_n - 1);
    float y  = params->lut_min[0] + ((float)iy  * inv_n1) * (params->lut_max[0] - params->lut_min[0]);
    float cb = params->lut_min[1] + ((float)icb * inv_n1) * (params->lut_max[1] - params->lut_min[1]);
    float cr = params->lut_min[2] + ((float)icr * inv_n1) * (params->lut_max[2] - params->lut_min[2]);

    float oy, ocb, ocr;
    dev_eval_ycbcr(params, gamut_tex, y, cb, cr, &oy, &ocb, &ocr);

    unsigned short h0 = silo_float_to_half_rn(oy  * 255.0f);
    unsigned short h1 = silo_float_to_half_rn(ocb * 255.0f);
    unsigned short h2 = silo_float_to_half_rn(ocr * 255.0f);
    silo_surf3d_write_half4(surf3d, icb, icr, iy, h0, h1, h2, 0);
}

/* ============================================================================
 * KERNEL 2A: Default Hero 4x2 P010 -> NV12 (u8res + 2D LEFT bilinear chroma + warp shuffle)
 * ============================================================================ */

extern "C" __global__ void silo_tonemap_p010_nv12_4x2_u8res_bilerp(
    const unsigned char * __restrict__ src_y,
    const unsigned char * __restrict__ src_uv,
    unsigned char * __restrict__ dst_y,
    unsigned char * __restrict__ dst_uv,
    int src_y_stride,
    int src_uv_stride,
    int dst_y_stride,
    int dst_uv_stride,
    int width,
    int height,
    cudaTextureObject_t lut_tex,
    float sy, float oy,
    float su, float ou,
    float sv, float ov)
{
    int x4 = blockIdx.x * blockDim.x + threadIdx.x;
    int y2 = blockIdx.y * blockDim.y + threadIdx.y;
    int x  = x4 << 2;
    int y  = y2 << 1;

    if (x >= width || y >= height)
        return;

    int cw = width >> 1;
    int ch = height >> 1;
    int cx = x4 << 1;

    const float a_sc = 255.0f / 254.0f;
    const float a_of = -127.0f / 254.0f;

    /* Uniform full-warp fast path: all 32 lanes active for shfl.sync.down */
    int warp_end_x = (((blockIdx.x * blockDim.x + (threadIdx.x & ~31)) + 31) << 2) + 3;
    if ((blockDim.x & 31) == 0 && warp_end_x < width && y + 1 < height) {
        const ushort4 ly0 = *(const ushort4 *)(src_y + y       * src_y_stride + (x << 1));
        const ushort4 ly1 = *(const ushort4 *)(src_y + (y + 1) * src_y_stride + (x << 1));

        int cy_u = (y2 > 0) ? (y2 - 1) : 0;
        int cy_d = (y2 + 1 < ch) ? (y2 + 1) : (ch - 1);

        const ushort4 c_c = *(const ushort4 *)(src_uv + y2   * src_uv_stride + (x4 << 3));
        const ushort4 c_u = *(const ushort4 *)(src_uv + cy_u * src_uv_stride + (x4 << 3));
        const ushort4 c_d = *(const ushort4 *)(src_uv + cy_d * src_uv_stride + (x4 << 3));

        float su4 = 0.25f * su, sv4 = 0.25f * sv;
        float u0_t = silo_fmaf((float)(3u * c_c.x + c_u.x), su4, ou);
        float v0_t = silo_fmaf((float)(3u * c_c.y + c_u.y), sv4, ov);
        float u1_t = silo_fmaf((float)(3u * c_c.z + c_u.z), su4, ou);
        float v1_t = silo_fmaf((float)(3u * c_c.w + c_u.w), sv4, ov);

        float u0_b = silo_fmaf((float)(3u * c_c.x + c_d.x), su4, ou);
        float v0_b = silo_fmaf((float)(3u * c_c.y + c_d.y), sv4, ov);
        float u1_b = silo_fmaf((float)(3u * c_c.z + c_d.z), su4, ou);
        float v1_b = silo_fmaf((float)(3u * c_c.w + c_d.w), sv4, ov);

        float u2_t = silo_shfl_down_f32(u0_t, 1);
        float v2_t = silo_shfl_down_f32(v0_t, 1);
        float u2_b = silo_shfl_down_f32(u0_b, 1);
        float v2_b = silo_shfl_down_f32(v0_b, 1);
        if ((threadIdx.x & 31) == 31) {
            int cx2 = (cx + 2 < cw) ? (cx + 2) : (cw - 1);
            const ushort2 c_cr = *(const ushort2 *)(src_uv + y2   * src_uv_stride + (cx2 << 2));
            const ushort2 c_ur = *(const ushort2 *)(src_uv + cy_u * src_uv_stride + (cx2 << 2));
            const ushort2 c_dr = *(const ushort2 *)(src_uv + cy_d * src_uv_stride + (cx2 << 2));
            u2_t = silo_fmaf((float)(3u * c_cr.x + c_ur.x), su4, ou);
            v2_t = silo_fmaf((float)(3u * c_cr.y + c_ur.y), sv4, ov);
            u2_b = silo_fmaf((float)(3u * c_cr.x + c_dr.x), su4, ou);
            v2_b = silo_fmaf((float)(3u * c_cr.y + c_dr.y), sv4, ov);
        }

        float4 p00 = silo_tex3d_f4(lut_tex, u0_t,             v0_t,             silo_fmaf((float)ly0.x, sy, oy));
        float4 p01 = silo_tex3d_f4(lut_tex, u0_b,             v0_b,             silo_fmaf((float)ly1.x, sy, oy));
        float4 p10 = silo_tex3d_f4(lut_tex, 0.5f*(u0_t+u1_t), 0.5f*(v0_t+v1_t), silo_fmaf((float)ly0.y, sy, oy));
        float4 p11 = silo_tex3d_f4(lut_tex, 0.5f*(u0_b+u1_b), 0.5f*(v0_b+v1_b), silo_fmaf((float)ly1.y, sy, oy));

        unsigned int oy0 = silo_f2u8_fast(silo_fmaf(p00.x, 255.0f, silo_fmaf(p00.w, a_sc, a_of)))
                         | (silo_f2u8_fast(silo_fmaf(p10.x, 255.0f, silo_fmaf(p10.w, a_sc, a_of))) << 8);
        unsigned int oy1 = silo_f2u8_fast(silo_fmaf(p01.x, 255.0f, silo_fmaf(p01.w, a_sc, a_of)))
                         | (silo_f2u8_fast(silo_fmaf(p11.x, 255.0f, silo_fmaf(p11.w, a_sc, a_of))) << 8);
        unsigned int ouv = silo_f2u8_255(silo_decode_u8c_from_q(silo_fmaf(p00.y + p01.y, 127.5f, -127.0f)))
                         | (silo_f2u8_255(silo_decode_u8c_from_q(silo_fmaf(p00.z + p01.z, 127.5f, -127.0f))) << 8);

        float4 p20 = silo_tex3d_f4(lut_tex, u1_t,             v1_t,             silo_fmaf((float)ly0.z, sy, oy));
        float4 p21 = silo_tex3d_f4(lut_tex, u1_b,             v1_b,             silo_fmaf((float)ly1.z, sy, oy));
        float4 p30 = silo_tex3d_f4(lut_tex, 0.5f*(u1_t+u2_t), 0.5f*(v1_t+v2_t), silo_fmaf((float)ly0.w, sy, oy));
        float4 p31 = silo_tex3d_f4(lut_tex, 0.5f*(u1_b+u2_b), 0.5f*(v1_b+v2_b), silo_fmaf((float)ly1.w, sy, oy));

        oy0 |= (silo_f2u8_fast(silo_fmaf(p20.x, 255.0f, silo_fmaf(p20.w, a_sc, a_of))) << 16)
            |  (silo_f2u8_fast(silo_fmaf(p30.x, 255.0f, silo_fmaf(p30.w, a_sc, a_of))) << 24);
        oy1 |= (silo_f2u8_fast(silo_fmaf(p21.x, 255.0f, silo_fmaf(p21.w, a_sc, a_of))) << 16)
            |  (silo_f2u8_fast(silo_fmaf(p31.x, 255.0f, silo_fmaf(p31.w, a_sc, a_of))) << 24);
        ouv |= (silo_f2u8_255(silo_decode_u8c_from_q(silo_fmaf(p20.y + p21.y, 127.5f, -127.0f))) << 16)
            |  (silo_f2u8_255(silo_decode_u8c_from_q(silo_fmaf(p20.z + p21.z, 127.5f, -127.0f))) << 24);

        *(unsigned int *)(dst_y  + y       * dst_y_stride  + x) = oy0;
        *(unsigned int *)(dst_y  + (y + 1) * dst_y_stride  + x) = oy1;
        *(unsigned int *)(dst_uv + y2      * dst_uv_stride + x) = ouv;
        return;
    }

    for (int dx = 0; dx < 4 && (x + dx) < width; dx += 2) {
        int px = x + dx;
        int cur_cx = px >> 1;
        int next_cx = (cur_cx + 1 < cw) ? (cur_cx + 1) : (cw - 1);
        const ushort2 c0 = *(const ushort2 *)(src_uv + y2 * src_uv_stride + (cur_cx << 2));
        const ushort2 c1 = *(const ushort2 *)(src_uv + y2 * src_uv_stride + (next_cx << 2));
        float u0 = silo_fmaf((float)c0.x, su, ou);
        float v0 = silo_fmaf((float)c0.y, sv, ov);
        float u1 = 0.5f * (u0 + silo_fmaf((float)c1.x, su, ou));
        float v1 = 0.5f * (v0 + silo_fmaf((float)c1.y, sv, ov));
        int y_bot = (y + 1 < height) ? (y + 1) : y;
        int px1 = (px + 1 < width) ? (px + 1) : px;
        const unsigned short *row0 = (const unsigned short *)(src_y + y * src_y_stride);
        const unsigned short *row1 = (const unsigned short *)(src_y + y_bot * src_y_stride);
        float4 p00 = silo_tex3d_f4(lut_tex, u0, v0, silo_fmaf((float)row0[px],  sy, oy));
        float4 p10 = silo_tex3d_f4(lut_tex, u1, v1, silo_fmaf((float)row0[px1], sy, oy));
        float4 p01 = silo_tex3d_f4(lut_tex, u0, v0, silo_fmaf((float)row1[px],  sy, oy));
        float4 p11 = silo_tex3d_f4(lut_tex, u1, v1, silo_fmaf((float)row1[px1], sy, oy));
        dst_y[y * dst_y_stride + px] = (unsigned char)silo_f2u8_255(silo_fmaf(p00.x, 255.0f, silo_fmaf(p00.w, a_sc, a_of)));
        if (px + 1 < width)
            dst_y[y * dst_y_stride + px + 1] = (unsigned char)silo_f2u8_255(silo_fmaf(p10.x, 255.0f, silo_fmaf(p10.w, a_sc, a_of)));
        if (y + 1 < height) {
            dst_y[(y + 1) * dst_y_stride + px] = (unsigned char)silo_f2u8_255(silo_fmaf(p01.x, 255.0f, silo_fmaf(p01.w, a_sc, a_of)));
            if (px + 1 < width)
                dst_y[(y + 1) * dst_y_stride + px + 1] = (unsigned char)silo_f2u8_255(silo_fmaf(p11.x, 255.0f, silo_fmaf(p11.w, a_sc, a_of)));
        }
        dst_uv[y2 * dst_uv_stride + px]     = (unsigned char)silo_f2u8_255(silo_decode_u8c_from_q(silo_fmaf(p00.y + p01.y, 127.5f, -127.0f)));
        dst_uv[y2 * dst_uv_stride + px + 1] = (unsigned char)silo_f2u8_255(silo_decode_u8c_from_q(silo_fmaf(p00.z + p01.z, 127.5f, -127.0f)));
    }
}

/* ============================================================================
 * KERNEL 2B: Fast preset 4x2 P010 -> NV12 (u8res + horizontal LEFT chroma + warp shuffle)
 * ============================================================================ */

extern "C" __global__ void silo_tonemap_p010_nv12_4x2_u8res_fast(
    const unsigned char * __restrict__ src_y,
    const unsigned char * __restrict__ src_uv,
    unsigned char * __restrict__ dst_y,
    unsigned char * __restrict__ dst_uv,
    int src_y_stride,
    int src_uv_stride,
    int dst_y_stride,
    int dst_uv_stride,
    int width,
    int height,
    cudaTextureObject_t lut_tex,
    float sy, float oy,
    float su, float ou,
    float sv, float ov)
{
    int x4 = blockIdx.x * blockDim.x + threadIdx.x;
    int y2 = blockIdx.y * blockDim.y + threadIdx.y;
    int x  = x4 << 2;
    int y  = y2 << 1;

    if (x >= width || y >= height)
        return;

    int cw = width >> 1;
    int cx = x4 << 1;

    const float a_sc = 255.0f / 254.0f;
    const float a_of = -127.0f / 254.0f;

    int warp_end_x = (((blockIdx.x * blockDim.x + (threadIdx.x & ~31)) + 31) << 2) + 3;
    if ((blockDim.x & 31) == 0 && warp_end_x < width && y + 1 < height) {
        const ushort4 ly0 = *(const ushort4 *)(src_y  + y       * src_y_stride  + (x << 1));
        const ushort4 ly1 = *(const ushort4 *)(src_y  + (y + 1) * src_y_stride  + (x << 1));
        const ushort4 cuv = *(const ushort4 *)(src_uv + y2      * src_uv_stride + (x4 << 3));

        float u0 = silo_fmaf((float)cuv.x, su, ou);
        float v0 = silo_fmaf((float)cuv.y, sv, ov);
        float u1 = silo_fmaf((float)cuv.z, su, ou);
        float v1 = silo_fmaf((float)cuv.w, sv, ov);

        float u2 = silo_shfl_down_f32(u0, 1);
        float v2 = silo_shfl_down_f32(v0, 1);
        if ((threadIdx.x & 31) == 31) {
            int cx2 = (cx + 2 < cw) ? (cx + 2) : (cw - 1);
            const ushort2 cuv_r = *(const ushort2 *)(src_uv + y2 * src_uv_stride + (cx2 << 2));
            u2 = silo_fmaf((float)cuv_r.x, su, ou);
            v2 = silo_fmaf((float)cuv_r.y, sv, ov);
        }

        float u01 = 0.5f * (u0 + u1);
        float v01 = 0.5f * (v0 + v1);
        float u12 = 0.5f * (u1 + u2);
        float v12 = 0.5f * (v1 + v2);

        float4 p00 = silo_tex3d_f4(lut_tex, u0,  v0,  silo_fmaf((float)ly0.x, sy, oy));
        float4 p01 = silo_tex3d_f4(lut_tex, u0,  v0,  silo_fmaf((float)ly1.x, sy, oy));
        float4 p10 = silo_tex3d_f4(lut_tex, u01, v01, silo_fmaf((float)ly0.y, sy, oy));
        float4 p11 = silo_tex3d_f4(lut_tex, u01, v01, silo_fmaf((float)ly1.y, sy, oy));

        unsigned int oy0 = silo_f2u8_fast(silo_fmaf(p00.x, 255.0f, silo_fmaf(p00.w, a_sc, a_of)))
                         | (silo_f2u8_fast(silo_fmaf(p10.x, 255.0f, silo_fmaf(p10.w, a_sc, a_of))) << 8);
        unsigned int oy1 = silo_f2u8_fast(silo_fmaf(p01.x, 255.0f, silo_fmaf(p01.w, a_sc, a_of)))
                         | (silo_f2u8_fast(silo_fmaf(p11.x, 255.0f, silo_fmaf(p11.w, a_sc, a_of))) << 8);
        unsigned int ouv = silo_f2u8_255(silo_decode_u8c_from_q(silo_fmaf(p00.y + p01.y, 127.5f, -127.0f)))
                         | (silo_f2u8_255(silo_decode_u8c_from_q(silo_fmaf(p00.z + p01.z, 127.5f, -127.0f))) << 8);

        float4 p20 = silo_tex3d_f4(lut_tex, u1,  v1,  silo_fmaf((float)ly0.z, sy, oy));
        float4 p21 = silo_tex3d_f4(lut_tex, u1,  v1,  silo_fmaf((float)ly1.z, sy, oy));
        float4 p30 = silo_tex3d_f4(lut_tex, u12, v12, silo_fmaf((float)ly0.w, sy, oy));
        float4 p31 = silo_tex3d_f4(lut_tex, u12, v12, silo_fmaf((float)ly1.w, sy, oy));

        oy0 |= (silo_f2u8_fast(silo_fmaf(p20.x, 255.0f, silo_fmaf(p20.w, a_sc, a_of))) << 16)
            |  (silo_f2u8_fast(silo_fmaf(p30.x, 255.0f, silo_fmaf(p30.w, a_sc, a_of))) << 24);
        oy1 |= (silo_f2u8_fast(silo_fmaf(p21.x, 255.0f, silo_fmaf(p21.w, a_sc, a_of))) << 16)
            |  (silo_f2u8_fast(silo_fmaf(p31.x, 255.0f, silo_fmaf(p31.w, a_sc, a_of))) << 24);
        ouv |= (silo_f2u8_255(silo_decode_u8c_from_q(silo_fmaf(p20.y + p21.y, 127.5f, -127.0f))) << 16)
            |  (silo_f2u8_255(silo_decode_u8c_from_q(silo_fmaf(p20.z + p21.z, 127.5f, -127.0f))) << 24);

        *(unsigned int *)(dst_y  + y       * dst_y_stride  + x) = oy0;
        *(unsigned int *)(dst_y  + (y + 1) * dst_y_stride  + x) = oy1;
        *(unsigned int *)(dst_uv + y2      * dst_uv_stride + x) = ouv;
        return;
    }

    for (int dx = 0; dx < 4 && (x + dx) < width; dx += 2) {
        int px = x + dx;
        int cur_cx = px >> 1;
        int next_cx = (cur_cx + 1 < cw) ? (cur_cx + 1) : (cw - 1);
        const ushort2 c0 = *(const ushort2 *)(src_uv + y2 * src_uv_stride + (cur_cx << 2));
        const ushort2 c1 = *(const ushort2 *)(src_uv + y2 * src_uv_stride + (next_cx << 2));
        float u0 = silo_fmaf((float)c0.x, su, ou);
        float v0 = silo_fmaf((float)c0.y, sv, ov);
        float u1 = 0.5f * (u0 + silo_fmaf((float)c1.x, su, ou));
        float v1 = 0.5f * (v0 + silo_fmaf((float)c1.y, sv, ov));
        int y_bot = (y + 1 < height) ? (y + 1) : y;
        int px1 = (px + 1 < width) ? (px + 1) : px;
        const unsigned short *row0 = (const unsigned short *)(src_y + y * src_y_stride);
        const unsigned short *row1 = (const unsigned short *)(src_y + y_bot * src_y_stride);
        float4 p00 = silo_tex3d_f4(lut_tex, u0, v0, silo_fmaf((float)row0[px],  sy, oy));
        float4 p10 = silo_tex3d_f4(lut_tex, u1, v1, silo_fmaf((float)row0[px1], sy, oy));
        float4 p01 = silo_tex3d_f4(lut_tex, u0, v0, silo_fmaf((float)row1[px],  sy, oy));
        float4 p11 = silo_tex3d_f4(lut_tex, u1, v1, silo_fmaf((float)row1[px1], sy, oy));
        dst_y[y * dst_y_stride + px] = (unsigned char)silo_f2u8_255(silo_fmaf(p00.x, 255.0f, silo_fmaf(p00.w, a_sc, a_of)));
        if (px + 1 < width)
            dst_y[y * dst_y_stride + px + 1] = (unsigned char)silo_f2u8_255(silo_fmaf(p10.x, 255.0f, silo_fmaf(p10.w, a_sc, a_of)));
        if (y + 1 < height) {
            dst_y[(y + 1) * dst_y_stride + px] = (unsigned char)silo_f2u8_255(silo_fmaf(p01.x, 255.0f, silo_fmaf(p01.w, a_sc, a_of)));
            if (px + 1 < width)
                dst_y[(y + 1) * dst_y_stride + px + 1] = (unsigned char)silo_f2u8_255(silo_fmaf(p11.x, 255.0f, silo_fmaf(p11.w, a_sc, a_of)));
        }
        dst_uv[y2 * dst_uv_stride + px]     = (unsigned char)silo_f2u8_255(silo_decode_u8c_from_q(silo_fmaf(p00.y + p01.y, 127.5f, -127.0f)));
        dst_uv[y2 * dst_uv_stride + px + 1] = (unsigned char)silo_f2u8_255(silo_decode_u8c_from_q(silo_fmaf(p00.z + p01.z, 127.5f, -127.0f)));
    }
}

/* ============================================================================
 * KERNEL 2C: Ultra preset 4x2 P010 -> NV12 (RGBA16F + 2D LEFT bilinear chroma + warp shuffle)
 * ============================================================================ */

extern "C" __global__ void silo_tonemap_p010_nv12_4x2_f16_ultra(
    const unsigned char * __restrict__ src_y,
    const unsigned char * __restrict__ src_uv,
    unsigned char * __restrict__ dst_y,
    unsigned char * __restrict__ dst_uv,
    int src_y_stride,
    int src_uv_stride,
    int dst_y_stride,
    int dst_uv_stride,
    int width,
    int height,
    cudaTextureObject_t lut_tex,
    float sy, float oy,
    float su, float ou,
    float sv, float ov)
{
    int x4 = blockIdx.x * blockDim.x + threadIdx.x;
    int y2 = blockIdx.y * blockDim.y + threadIdx.y;
    int x  = x4 << 2;
    int y  = y2 << 1;

    if (x >= width || y >= height)
        return;

    int cw = width >> 1;
    int ch = height >> 1;
    int cx = x4 << 1;

    int warp_end_x = (((blockIdx.x * blockDim.x + (threadIdx.x & ~31)) + 31) << 2) + 3;
    if ((blockDim.x & 31) == 0 && warp_end_x < width && y + 1 < height) {
        const ushort4 ly0 = *(const ushort4 *)(src_y + y       * src_y_stride + (x << 1));
        const ushort4 ly1 = *(const ushort4 *)(src_y + (y + 1) * src_y_stride + (x << 1));

        int cy_u = (y2 > 0) ? (y2 - 1) : 0;
        int cy_d = (y2 + 1 < ch) ? (y2 + 1) : (ch - 1);

        const ushort4 c_c = *(const ushort4 *)(src_uv + y2   * src_uv_stride + (x4 << 3));
        const ushort4 c_u = *(const ushort4 *)(src_uv + cy_u * src_uv_stride + (x4 << 3));
        const ushort4 c_d = *(const ushort4 *)(src_uv + cy_d * src_uv_stride + (x4 << 3));

        float su4 = 0.25f * su, sv4 = 0.25f * sv;
        float u0_t = silo_fmaf((float)(3u * c_c.x + c_u.x), su4, ou);
        float v0_t = silo_fmaf((float)(3u * c_c.y + c_u.y), sv4, ov);
        float u1_t = silo_fmaf((float)(3u * c_c.z + c_u.z), su4, ou);
        float v1_t = silo_fmaf((float)(3u * c_c.w + c_u.w), sv4, ov);

        float u0_b = silo_fmaf((float)(3u * c_c.x + c_d.x), su4, ou);
        float v0_b = silo_fmaf((float)(3u * c_c.y + c_d.y), sv4, ov);
        float u1_b = silo_fmaf((float)(3u * c_c.z + c_d.z), su4, ou);
        float v1_b = silo_fmaf((float)(3u * c_c.w + c_d.w), sv4, ov);

        float u2_t = silo_shfl_down_f32(u0_t, 1);
        float v2_t = silo_shfl_down_f32(v0_t, 1);
        float u2_b = silo_shfl_down_f32(u0_b, 1);
        float v2_b = silo_shfl_down_f32(v0_b, 1);
        if ((threadIdx.x & 31) == 31) {
            int cx2 = (cx + 2 < cw) ? (cx + 2) : (cw - 1);
            const ushort2 c_cr = *(const ushort2 *)(src_uv + y2   * src_uv_stride + (cx2 << 2));
            const ushort2 c_ur = *(const ushort2 *)(src_uv + cy_u * src_uv_stride + (cx2 << 2));
            const ushort2 c_dr = *(const ushort2 *)(src_uv + cy_d * src_uv_stride + (cx2 << 2));
            u2_t = silo_fmaf((float)(3u * c_cr.x + c_ur.x), su4, ou);
            v2_t = silo_fmaf((float)(3u * c_cr.y + c_ur.y), sv4, ov);
            u2_b = silo_fmaf((float)(3u * c_cr.x + c_dr.x), su4, ou);
            v2_b = silo_fmaf((float)(3u * c_cr.y + c_dr.y), sv4, ov);
        }

        float4 p00 = silo_tex3d_f4(lut_tex, u0_t,             v0_t,             silo_fmaf((float)ly0.x, sy, oy));
        float4 p01 = silo_tex3d_f4(lut_tex, u0_b,             v0_b,             silo_fmaf((float)ly1.x, sy, oy));
        float4 p10 = silo_tex3d_f4(lut_tex, 0.5f*(u0_t+u1_t), 0.5f*(v0_t+v1_t), silo_fmaf((float)ly0.y, sy, oy));
        float4 p11 = silo_tex3d_f4(lut_tex, 0.5f*(u0_b+u1_b), 0.5f*(v0_b+v1_b), silo_fmaf((float)ly1.y, sy, oy));

        unsigned int oy0 = silo_f2u8_fast(p00.x) | (silo_f2u8_fast(p10.x) << 8);
        unsigned int oy1 = silo_f2u8_fast(p01.x) | (silo_f2u8_fast(p11.x) << 8);
        unsigned int ouv = silo_f2u8_fast(0.5f * (p00.y + p01.y))
                         | (silo_f2u8_fast(0.5f * (p00.z + p01.z)) << 8);

        float4 p20 = silo_tex3d_f4(lut_tex, u1_t,             v1_t,             silo_fmaf((float)ly0.z, sy, oy));
        float4 p21 = silo_tex3d_f4(lut_tex, u1_b,             v1_b,             silo_fmaf((float)ly1.z, sy, oy));
        float4 p30 = silo_tex3d_f4(lut_tex, 0.5f*(u1_t+u2_t), 0.5f*(v1_t+v2_t), silo_fmaf((float)ly0.w, sy, oy));
        float4 p31 = silo_tex3d_f4(lut_tex, 0.5f*(u1_b+u2_b), 0.5f*(v1_b+v2_b), silo_fmaf((float)ly1.w, sy, oy));

        oy0 |= (silo_f2u8_fast(p20.x) << 16) | (silo_f2u8_fast(p30.x) << 24);
        oy1 |= (silo_f2u8_fast(p21.x) << 16) | (silo_f2u8_fast(p31.x) << 24);
        ouv |= (silo_f2u8_fast(0.5f * (p20.y + p21.y)) << 16)
            |  (silo_f2u8_fast(0.5f * (p20.z + p21.z)) << 24);

        *(unsigned int *)(dst_y  + y       * dst_y_stride  + x) = oy0;
        *(unsigned int *)(dst_y  + (y + 1) * dst_y_stride  + x) = oy1;
        *(unsigned int *)(dst_uv + y2      * dst_uv_stride + x) = ouv;
        return;
    }

    for (int dx = 0; dx < 4 && (x + dx) < width; dx += 2) {
        int px = x + dx;
        int cur_cx = px >> 1;
        int next_cx = (cur_cx + 1 < cw) ? (cur_cx + 1) : (cw - 1);
        const ushort2 c0 = *(const ushort2 *)(src_uv + y2 * src_uv_stride + (cur_cx << 2));
        const ushort2 c1 = *(const ushort2 *)(src_uv + y2 * src_uv_stride + (next_cx << 2));
        float u0 = silo_fmaf((float)c0.x, su, ou);
        float v0 = silo_fmaf((float)c0.y, sv, ov);
        float u1 = 0.5f * (u0 + silo_fmaf((float)c1.x, su, ou));
        float v1 = 0.5f * (v0 + silo_fmaf((float)c1.y, sv, ov));
        int y_bot = (y + 1 < height) ? (y + 1) : y;
        int px1 = (px + 1 < width) ? (px + 1) : px;
        const unsigned short *row0 = (const unsigned short *)(src_y + y * src_y_stride);
        const unsigned short *row1 = (const unsigned short *)(src_y + y_bot * src_y_stride);
        float4 p00 = silo_tex3d_f4(lut_tex, u0, v0, silo_fmaf((float)row0[px],  sy, oy));
        float4 p10 = silo_tex3d_f4(lut_tex, u1, v1, silo_fmaf((float)row0[px1], sy, oy));
        float4 p01 = silo_tex3d_f4(lut_tex, u0, v0, silo_fmaf((float)row1[px],  sy, oy));
        float4 p11 = silo_tex3d_f4(lut_tex, u1, v1, silo_fmaf((float)row1[px1], sy, oy));
        dst_y[y * dst_y_stride + px] = (unsigned char)silo_f2u8_fast(p00.x);
        if (px + 1 < width)
            dst_y[y * dst_y_stride + px + 1] = (unsigned char)silo_f2u8_fast(p10.x);
        if (y + 1 < height) {
            dst_y[(y + 1) * dst_y_stride + px] = (unsigned char)silo_f2u8_fast(p01.x);
            if (px + 1 < width)
                dst_y[(y + 1) * dst_y_stride + px + 1] = (unsigned char)silo_f2u8_fast(p11.x);
        }
        dst_uv[y2 * dst_uv_stride + px]     = (unsigned char)silo_f2u8_fast(0.5f * (p00.y + p01.y));
        dst_uv[y2 * dst_uv_stride + px + 1] = (unsigned char)silo_f2u8_fast(0.5f * (p00.z + p01.z));
    }
}

/* ============================================================================
 * KERNEL 3: Generic 1:1 2x2 kernel (P010/P016/NV12/YUV420P -> NV12/YUV420P, dither)
 * ============================================================================ */

static __inline__ __device__ float read_luma_fmt(
    const unsigned char *src_y, int stride, int x, int y, int in_fmt)
{
    if (in_fmt == SILO_FMT_P010) {
        const unsigned short *row = (const unsigned short *)(src_y + y * stride);
        return (float)(row[x] >> 6);
    } else if (in_fmt == SILO_FMT_P016) {
        const unsigned short *row = (const unsigned short *)(src_y + y * stride);
        return (float)row[x];
    } else {
        return (float)src_y[y * stride + x];
    }
}

static __inline__ __device__ float2 read_chroma_fmt(
    const unsigned char *src_u, const unsigned char *src_v,
    int u_stride, int v_stride, int cx, int cy, int in_fmt)
{
    if (in_fmt == SILO_FMT_P010) {
        const ushort2 uv = *(const ushort2 *)(src_u + cy * u_stride + (cx << 2));
        return make_float2((float)(uv.x >> 6), (float)(uv.y >> 6));
    } else if (in_fmt == SILO_FMT_P016) {
        const ushort2 uv = *(const ushort2 *)(src_u + cy * u_stride + (cx << 2));
        return make_float2((float)uv.x, (float)uv.y);
    } else if (in_fmt == SILO_FMT_NV12) {
        const unsigned char *p = src_u + cy * u_stride + (cx << 1);
        return make_float2((float)p[0], (float)p[1]);
    } else {
        return make_float2((float)src_u[cy * u_stride + cx],
                           (float)src_v[cy * v_stride + cx]);
    }
}

extern "C" __global__ void silo_tonemap_generic_2x2(
    const unsigned char * __restrict__ src_y,
    const unsigned char * __restrict__ src_u,
    const unsigned char * __restrict__ src_v,
    unsigned char * __restrict__ dst_y,
    unsigned char * __restrict__ dst_u,
    unsigned char * __restrict__ dst_v,
    int src_y_stride, int src_u_stride, int src_v_stride,
    int dst_y_stride, int dst_u_stride, int dst_v_stride,
    int width, int height,
    int in_fmt, int out_fmt, int enable_dither, int is_u8res,
    cudaTextureObject_t lut_tex,
    float sy, float oy,
    float su, float ou,
    float sv, float ov)
{
    int cx = blockIdx.x * blockDim.x + threadIdx.x;
    int cy = blockIdx.y * blockDim.y + threadIdx.y;
    int x = cx << 1;
    int y = cy << 1;

    if (x >= width || y >= height)
        return;

    int cw = (width + 1) >> 1;
    int cx_r = (cx + 1 < cw) ? (cx + 1) : (cw - 1);
    int x1 = (x + 1 < width) ? (x + 1) : x;
    int y1 = (y + 1 < height) ? (y + 1) : y;

    float2 c0 = read_chroma_fmt(src_u, src_v, src_u_stride, src_v_stride, cx, cy, in_fmt);
    float2 c1 = read_chroma_fmt(src_u, src_v, src_u_stride, src_v_stride, cx_r, cy, in_fmt);

    float u0 = silo_fmaf(c0.x, su, ou);
    float v0 = silo_fmaf(c0.y, sv, ov);
    float u1 = 0.5f * (u0 + silo_fmaf(c1.x, su, ou));
    float v1 = 0.5f * (v0 + silo_fmaf(c1.y, sv, ov));

    float y00 = silo_fmaf(read_luma_fmt(src_y, src_y_stride, x,  y,  in_fmt), sy, oy);
    float y10 = silo_fmaf(read_luma_fmt(src_y, src_y_stride, x1, y,  in_fmt), sy, oy);
    float y01 = silo_fmaf(read_luma_fmt(src_y, src_y_stride, x,  y1, in_fmt), sy, oy);
    float y11 = silo_fmaf(read_luma_fmt(src_y, src_y_stride, x1, y1, in_fmt), sy, oy);

    float3 p00 = silo_decode_lut_255(silo_tex3d_f4(lut_tex, u0, v0, y00), is_u8res);
    float3 p10 = silo_decode_lut_255(silo_tex3d_f4(lut_tex, u1, v1, y10), is_u8res);
    float3 p01 = silo_decode_lut_255(silo_tex3d_f4(lut_tex, u0, v0, y01), is_u8res);
    float3 p11 = silo_decode_lut_255(silo_tex3d_f4(lut_tex, u1, v1, y11), is_u8res);

    float d00 = 0.0f, d10 = 0.0f, d01 = 0.0f, d11 = 0.0f, dc = 0.0f;
    if (enable_dither) {
        d00 = silo_bayer8x8(x,  y);
        d10 = silo_bayer8x8(x1, y);
        d01 = silo_bayer8x8(x,  y1);
        d11 = silo_bayer8x8(x1, y1);
        dc  = silo_bayer8x8(cx, cy);
    }

    dst_y[y * dst_y_stride + x] = (unsigned char)silo_f2u8_255(p00.x + d00);
    if (x + 1 < width)
        dst_y[y * dst_y_stride + x + 1] = (unsigned char)silo_f2u8_255(p10.x + d10);
    if (y + 1 < height) {
        dst_y[(y + 1) * dst_y_stride + x] = (unsigned char)silo_f2u8_255(p01.x + d01);
        if (x + 1 < width)
            dst_y[(y + 1) * dst_y_stride + x + 1] = (unsigned char)silo_f2u8_255(p11.x + d11);
    }

    unsigned char out_cb = (unsigned char)silo_f2u8_255(0.5f * (p00.y + p01.y) + dc);
    unsigned char out_cr = (unsigned char)silo_f2u8_255(0.5f * (p00.z + p01.z) + dc);

    if (out_fmt == SILO_FMT_NV12) {
        dst_u[cy * dst_u_stride + (cx << 1)]     = out_cb;
        dst_u[cy * dst_u_stride + (cx << 1) + 1] = out_cr;
    } else {
        dst_u[cy * dst_u_stride + cx] = out_cb;
        dst_v[cy * dst_v_stride + cx] = out_cr;
    }
}

/* ============================================================================
 * KERNEL 4: Fast Vectorized Fused Scaling + Tone Mapping (4x2 output/thread!)
 * ============================================================================ */

static __inline__ __device__ float sample_y_bilerp_p010_rows(
    const unsigned short * __restrict__ r0,
    const unsigned short * __restrict__ r1,
    int in_w, float sx, float fy)
{
    sx = silo_clampf(sx, 0.0f, (float)(in_w - 1));
    int x0 = (int)floorf(sx);
    int x1 = (x0 + 1 < in_w) ? (x0 + 1) : x0;
    float fx = sx - (float)x0;
    float top = silo_mixf((float)r0[x0], (float)r0[x1], fx);
    float bot = silo_mixf((float)r1[x0], (float)r1[x1], fx);
    return silo_mixf(top, bot, fy);
}

static __inline__ __device__ float2 sample_uv_bilerp_p010_rows(
    const unsigned char * __restrict__ row0,
    const unsigned char * __restrict__ row1,
    int cw, float csx, float fy)
{
    csx = silo_clampf(csx, 0.0f, (float)(cw - 1));
    int x0 = (int)floorf(csx);
    int x1 = (x0 + 1 < cw) ? (x0 + 1) : x0;
    float fx = csx - (float)x0;

    const ushort2 c00 = *(const ushort2 *)(row0 + (x0 << 2));
    const ushort2 c10 = *(const ushort2 *)(row0 + (x1 << 2));
    const ushort2 c01 = *(const ushort2 *)(row1 + (x0 << 2));
    const ushort2 c11 = *(const ushort2 *)(row1 + (x1 << 2));

    float u = silo_mixf(silo_mixf((float)c00.x, (float)c10.x, fx),
                        silo_mixf((float)c01.x, (float)c11.x, fx), fy);
    float v = silo_mixf(silo_mixf((float)c00.y, (float)c10.y, fx),
                        silo_mixf((float)c01.y, (float)c11.y, fx), fy);
    return make_float2(u, v);
}

extern "C" __global__ void silo_tonemap_scale_p010_nv12(
    const unsigned char * __restrict__ src_y,
    const unsigned char * __restrict__ src_uv,
    unsigned char * __restrict__ dst_y,
    unsigned char * __restrict__ dst_uv,
    int src_y_stride, int src_uv_stride,
    int dst_y_stride, int dst_uv_stride,
    int in_w, int in_h,
    int out_w, int out_h,
    int enable_dither, int is_u8res,
    cudaTextureObject_t lut_tex,
    float sy, float oy,
    float su, float ou,
    float sv, float ov)
{
    int x4 = blockIdx.x * blockDim.x + threadIdx.x;
    int y2 = blockIdx.y * blockDim.y + threadIdx.y;
    int ox = x4 << 2;
    int oy_px = y2 << 1;

    if (ox >= out_w || oy_px >= out_h)
        return;

    float scale_x = (float)in_w / (float)out_w;
    float scale_y = (float)in_h / (float)out_h;
    int in_cw = (in_w + 1) >> 1;
    int in_ch = (in_h + 1) >> 1;

    /* Precompute row pointers & vertical weights once for all 4 columns */
    float sy0 = silo_clampf(((float)oy_px + 0.5f) * scale_y - 0.5f, 0.0f, (float)(in_h - 1));
    int y0_a = (int)floorf(sy0);
    int y0_b = (y0_a + 1 < in_h) ? (y0_a + 1) : y0_a;
    float fy0 = sy0 - (float)y0_a;
    const unsigned short *yr0_a = (const unsigned short *)(src_y + y0_a * src_y_stride);
    const unsigned short *yr0_b = (const unsigned short *)(src_y + y0_b * src_y_stride);

    float sy1 = silo_clampf(((float)(oy_px + 1) + 0.5f) * scale_y - 0.5f, 0.0f, (float)(in_h - 1));
    int y1_a = (int)floorf(sy1);
    int y1_b = (y1_a + 1 < in_h) ? (y1_a + 1) : y1_a;
    float fy1 = sy1 - (float)y1_a;
    const unsigned short *yr1_a = (const unsigned short *)(src_y + y1_a * src_y_stride);
    const unsigned short *yr1_b = (const unsigned short *)(src_y + y1_b * src_y_stride);

    float csy_m = silo_clampf(((float)oy_px + 1.0f) * scale_y * 0.5f - 0.5f, 0.0f, (float)(in_ch - 1));
    int cy_a = (int)floorf(csy_m);
    int cy_b = (cy_a + 1 < in_ch) ? (cy_a + 1) : cy_a;
    float cfy = csy_m - (float)cy_a;
    const unsigned char *uvr_a = src_uv + cy_a * src_uv_stride;
    const unsigned char *uvr_b = src_uv + cy_b * src_uv_stride;

    if (ox + 3 < out_w && oy_px + 1 < out_h && !enable_dither) {
        unsigned int out_y0 = 0, out_y1 = 0, out_uv = 0;

        for (int g = 0; g < 2; g++) {
            int px = ox + (g << 1);
            float sx0 = ((float)px + 0.5f) * scale_x - 0.5f;
            float sx1 = ((float)(px + 1) + 0.5f) * scale_x - 0.5f;

            float2 uv0 = sample_uv_bilerp_p010_rows(uvr_a, uvr_b, in_cw, sx0 * 0.5f, cfy);
            float2 uv1 = sample_uv_bilerp_p010_rows(uvr_a, uvr_b, in_cw, sx1 * 0.5f, cfy);
            float u0 = silo_fmaf(uv0.x, su, ou), v0 = silo_fmaf(uv0.y, sv, ov);
            float u1 = silo_fmaf(uv1.x, su, ou), v1 = silo_fmaf(uv1.y, sv, ov);

            float y00 = sample_y_bilerp_p010_rows(yr0_a, yr0_b, in_w, sx0, fy0);
            float y10 = sample_y_bilerp_p010_rows(yr0_a, yr0_b, in_w, sx1, fy0);
            float y01 = sample_y_bilerp_p010_rows(yr1_a, yr1_b, in_w, sx0, fy1);
            float y11 = sample_y_bilerp_p010_rows(yr1_a, yr1_b, in_w, sx1, fy1);

            float3 p00 = silo_decode_lut_255(silo_tex3d_f4(lut_tex, u0, v0, silo_fmaf(y00, sy, oy)), is_u8res);
            float3 p01 = silo_decode_lut_255(silo_tex3d_f4(lut_tex, u0, v0, silo_fmaf(y01, sy, oy)), is_u8res);
            float3 p10 = silo_decode_lut_255(silo_tex3d_f4(lut_tex, u1, v1, silo_fmaf(y10, sy, oy)), is_u8res);
            float3 p11 = silo_decode_lut_255(silo_tex3d_f4(lut_tex, u1, v1, silo_fmaf(y11, sy, oy)), is_u8res);

            int sh = g << 4;
            out_y0 |= (silo_f2u8_fast(p00.x) << sh) | (silo_f2u8_fast(p10.x) << (sh + 8));
            out_y1 |= (silo_f2u8_fast(p01.x) << sh) | (silo_f2u8_fast(p11.x) << (sh + 8));
            out_uv |= (silo_f2u8_fast(0.5f * (p00.y + p01.y)) << sh)
                   |  (silo_f2u8_fast(0.5f * (p00.z + p01.z)) << (sh + 8));
        }

        *(unsigned int *)(dst_y  + oy_px       * dst_y_stride  + ox) = out_y0;
        *(unsigned int *)(dst_y  + (oy_px + 1) * dst_y_stride  + ox) = out_y1;
        *(unsigned int *)(dst_uv + y2          * dst_uv_stride + ox) = out_uv;
        return;
    }

    for (int g = 0; g < 2; g++) {
        int px = ox + (g << 1);
        if (px >= out_w) break;
        int cx = px >> 1;
        float sx0 = ((float)px + 0.5f) * scale_x - 0.5f;
        float sx1 = ((float)(px + 1) + 0.5f) * scale_x - 0.5f;
        float2 uv0 = sample_uv_bilerp_p010_rows(uvr_a, uvr_b, in_cw, sx0 * 0.5f, cfy);
        float2 uv1 = sample_uv_bilerp_p010_rows(uvr_a, uvr_b, in_cw, sx1 * 0.5f, cfy);
        float u0 = silo_fmaf(uv0.x, su, ou), v0 = silo_fmaf(uv0.y, sv, ov);
        float u1 = silo_fmaf(uv1.x, su, ou), v1 = silo_fmaf(uv1.y, sv, ov);

        float3 p00 = silo_decode_lut_255(silo_tex3d_f4(lut_tex, u0, v0, silo_fmaf(sample_y_bilerp_p010_rows(yr0_a, yr0_b, in_w, sx0, fy0), sy, oy)), is_u8res);
        float3 p10 = silo_decode_lut_255(silo_tex3d_f4(lut_tex, u1, v1, silo_fmaf(sample_y_bilerp_p010_rows(yr0_a, yr0_b, in_w, sx1, fy0), sy, oy)), is_u8res);
        float3 p01 = silo_decode_lut_255(silo_tex3d_f4(lut_tex, u0, v0, silo_fmaf(sample_y_bilerp_p010_rows(yr1_a, yr1_b, in_w, sx0, fy1), sy, oy)), is_u8res);
        float3 p11 = silo_decode_lut_255(silo_tex3d_f4(lut_tex, u1, v1, silo_fmaf(sample_y_bilerp_p010_rows(yr1_a, yr1_b, in_w, sx1, fy1), sy, oy)), is_u8res);

        float d00 = 0.0f, d10 = 0.0f, d01 = 0.0f, d11 = 0.0f, dc = 0.0f;
        if (enable_dither) {
            d00 = silo_bayer8x8(px,     oy_px);
            d10 = silo_bayer8x8(px + 1, oy_px);
            d01 = silo_bayer8x8(px,     oy_px + 1);
            d11 = silo_bayer8x8(px + 1, oy_px + 1);
            dc  = silo_bayer8x8(cx,     y2);
        }
        dst_y[oy_px * dst_y_stride + px] = (unsigned char)silo_f2u8_255(p00.x + d00);
        if (px + 1 < out_w)
            dst_y[oy_px * dst_y_stride + px + 1] = (unsigned char)silo_f2u8_255(p10.x + d10);
        if (oy_px + 1 < out_h) {
            dst_y[(oy_px + 1) * dst_y_stride + px] = (unsigned char)silo_f2u8_255(p01.x + d01);
            if (px + 1 < out_w)
                dst_y[(oy_px + 1) * dst_y_stride + px + 1] = (unsigned char)silo_f2u8_255(p11.x + d11);
        }
        dst_uv[y2 * dst_uv_stride + px]     = (unsigned char)silo_f2u8_255(0.5f * (p00.y + p01.y) + dc);
        dst_uv[y2 * dst_uv_stride + px + 1] = (unsigned char)silo_f2u8_255(0.5f * (p00.z + p01.z) + dc);
    }
}

static __inline__ __device__ float sample_y_bilerp_fmt(
    const unsigned char *src_y, int stride,
    int in_w, int in_h, float sx, float sy, int in_fmt)
{
    sx = silo_clampf(sx, 0.0f, (float)(in_w - 1));
    sy = silo_clampf(sy, 0.0f, (float)(in_h - 1));
    int x0 = (int)floorf(sx);
    int y0 = (int)floorf(sy);
    int x1 = (x0 + 1 < in_w) ? (x0 + 1) : x0;
    int y1 = (y0 + 1 < in_h) ? (y0 + 1) : y0;
    float fx = sx - (float)x0;
    float fy = sy - (float)y0;

    float s00 = read_luma_fmt(src_y, stride, x0, y0, in_fmt);
    float s10 = read_luma_fmt(src_y, stride, x1, y0, in_fmt);
    float s01 = read_luma_fmt(src_y, stride, x0, y1, in_fmt);
    float s11 = read_luma_fmt(src_y, stride, x1, y1, in_fmt);
    return silo_mixf(silo_mixf(s00, s10, fx), silo_mixf(s01, s11, fx), fy);
}

static __inline__ __device__ float2 sample_uv_bilerp_fmt(
    const unsigned char *src_u, const unsigned char *src_v,
    int u_stride, int v_stride, int cw, int ch,
    float csx, float csy, int in_fmt)
{
    csx = silo_clampf(csx, 0.0f, (float)(cw - 1));
    csy = silo_clampf(csy, 0.0f, (float)(ch - 1));
    int x0 = (int)floorf(csx);
    int y0 = (int)floorf(csy);
    int x1 = (x0 + 1 < cw) ? (x0 + 1) : x0;
    int y1 = (y0 + 1 < ch) ? (y0 + 1) : y0;
    float fx = csx - (float)x0;
    float fy = csy - (float)y0;

    float2 c00 = read_chroma_fmt(src_u, src_v, u_stride, v_stride, x0, y0, in_fmt);
    float2 c10 = read_chroma_fmt(src_u, src_v, u_stride, v_stride, x1, y0, in_fmt);
    float2 c01 = read_chroma_fmt(src_u, src_v, u_stride, v_stride, x0, y1, in_fmt);
    float2 c11 = read_chroma_fmt(src_u, src_v, u_stride, v_stride, x1, y1, in_fmt);
    return make_float2(
        silo_mixf(silo_mixf(c00.x, c10.x, fx), silo_mixf(c01.x, c11.x, fx), fy),
        silo_mixf(silo_mixf(c00.y, c10.y, fx), silo_mixf(c01.y, c11.y, fx), fy));
}

extern "C" __global__ void silo_tonemap_scale_generic(
    const unsigned char * __restrict__ src_y,
    const unsigned char * __restrict__ src_u,
    const unsigned char * __restrict__ src_v,
    unsigned char * __restrict__ dst_y,
    unsigned char * __restrict__ dst_u,
    unsigned char * __restrict__ dst_v,
    int src_y_stride, int src_u_stride, int src_v_stride,
    int dst_y_stride, int dst_u_stride, int dst_v_stride,
    int in_w, int in_h,
    int out_w, int out_h,
    int in_fmt, int out_fmt, int enable_dither, int is_u8res,
    cudaTextureObject_t lut_tex,
    float sy, float oy,
    float su, float ou,
    float sv, float ov)
{
    int cx = blockIdx.x * blockDim.x + threadIdx.x;
    int cy = blockIdx.y * blockDim.y + threadIdx.y;
    int ox = cx << 1;
    int oy_px = cy << 1;

    if (ox >= out_w || oy_px >= out_h)
        return;

    float scale_x = (float)in_w / (float)out_w;
    float scale_y = (float)in_h / (float)out_h;
    int in_cw = (in_w + 1) >> 1;
    int in_ch = (in_h + 1) >> 1;

    float sx0 = ((float)ox + 0.5f) * scale_x - 0.5f;
    float sx1 = ((float)(ox + 1) + 0.5f) * scale_x - 0.5f;
    float sy0 = ((float)oy_px + 0.5f) * scale_y - 0.5f;
    float sy1 = ((float)(oy_px + 1) + 0.5f) * scale_y - 0.5f;
    float csy_m = ((float)oy_px + 1.0f) * scale_y * 0.5f - 0.5f;

    float2 uv0 = sample_uv_bilerp_fmt(src_u, src_v, src_u_stride, src_v_stride, in_cw, in_ch, sx0 * 0.5f, csy_m, in_fmt);
    float2 uv1 = sample_uv_bilerp_fmt(src_u, src_v, src_u_stride, src_v_stride, in_cw, in_ch, sx1 * 0.5f, csy_m, in_fmt);
    float u0 = silo_fmaf(uv0.x, su, ou), v0 = silo_fmaf(uv0.y, sv, ov);
    float u1 = silo_fmaf(uv1.x, su, ou), v1 = silo_fmaf(uv1.y, sv, ov);

    float y00 = sample_y_bilerp_fmt(src_y, src_y_stride, in_w, in_h, sx0, sy0, in_fmt);
    float y10 = sample_y_bilerp_fmt(src_y, src_y_stride, in_w, in_h, sx1, sy0, in_fmt);
    float y01 = sample_y_bilerp_fmt(src_y, src_y_stride, in_w, in_h, sx0, sy1, in_fmt);
    float y11 = sample_y_bilerp_fmt(src_y, src_y_stride, in_w, in_h, sx1, sy1, in_fmt);

    float3 p00 = silo_decode_lut_255(silo_tex3d_f4(lut_tex, u0, v0, silo_fmaf(y00, sy, oy)), is_u8res);
    float3 p10 = silo_decode_lut_255(silo_tex3d_f4(lut_tex, u1, v1, silo_fmaf(y10, sy, oy)), is_u8res);
    float3 p01 = silo_decode_lut_255(silo_tex3d_f4(lut_tex, u0, v0, silo_fmaf(y01, sy, oy)), is_u8res);
    float3 p11 = silo_decode_lut_255(silo_tex3d_f4(lut_tex, u1, v1, silo_fmaf(y11, sy, oy)), is_u8res);

    float d00 = 0.0f, d10 = 0.0f, d01 = 0.0f, d11 = 0.0f, dc = 0.0f;
    if (enable_dither) {
        d00 = silo_bayer8x8(ox,     oy_px);
        d10 = silo_bayer8x8(ox + 1, oy_px);
        d01 = silo_bayer8x8(ox,     oy_px + 1);
        d11 = silo_bayer8x8(ox + 1, oy_px + 1);
        dc  = silo_bayer8x8(cx,     cy);
    }

    dst_y[oy_px * dst_y_stride + ox] = (unsigned char)silo_f2u8_255(p00.x + d00);
    if (ox + 1 < out_w)
        dst_y[oy_px * dst_y_stride + ox + 1] = (unsigned char)silo_f2u8_255(p10.x + d10);
    if (oy_px + 1 < out_h) {
        dst_y[(oy_px + 1) * dst_y_stride + ox] = (unsigned char)silo_f2u8_255(p01.x + d01);
        if (ox + 1 < out_w)
            dst_y[(oy_px + 1) * dst_y_stride + ox + 1] = (unsigned char)silo_f2u8_255(p11.x + d11);
    }

    unsigned char out_cb = (unsigned char)silo_f2u8_255(0.5f * (p00.y + p01.y) + dc);
    unsigned char out_cr = (unsigned char)silo_f2u8_255(0.5f * (p00.z + p01.z) + dc);

    if (out_fmt == SILO_FMT_NV12) {
        dst_u[cy * dst_u_stride + (cx << 1)]     = out_cb;
        dst_u[cy * dst_u_stride + (cx << 1) + 1] = out_cr;
    } else {
        dst_u[cy * dst_u_stride + cx] = out_cb;
        dst_v[cy * dst_v_stride + cx] = out_cr;
    }
}

/* ============================================================================
 * KERNELS 5 & 6: Reference-Grade Separable Mitchell-Netravali 4:4:4 +
 *                Exact Analytical Tone/Gamut Mapping + Mitchell 4:2:0
 *                (plus linear-light RPU-first scaling for Dolby Vision P5)
 * ============================================================================ */

static __inline__ __device__ float silo_ceilf(float x)
{
    return -floorf(-x);
}

static __inline__ __device__ float dev_mitchell_w(float x)
{
    x = fabsf(x);
    if (x < 1.0f)
        return ((21.0f * x - 36.0f) * x * x + 16.0f) * (1.0f / 18.0f);
    if (x < 2.0f)
        return (((-7.0f * x + 36.0f) * x - 60.0f) * x + 32.0f) * (1.0f / 18.0f);
    return 0.0f;
}

static __inline__ __device__ int silo_clamp_i(int v, int lo, int hi)
{
    return v < lo ? lo : (v > hi ? hi : v);
}

extern "C" __global__ void silo_mitchell_h_y(
    const unsigned char * __restrict__ src_y,
    int src_y_stride,
    float * __restrict__ dst_hy,
    int in_w, int in_h, int out_w,
    int in_fmt, float in_inv_max)
{
    int ox = blockIdx.x * blockDim.x + threadIdx.x;
    int y  = blockIdx.y * blockDim.y + threadIdx.y;
    if (ox >= out_w || y >= in_h)
        return;

    float scale_x = (float)in_w / (float)out_w;
    float fs_x    = silo_fmaxf(scale_x, 1.0f);
    float inv_fs  = 1.0f / fs_x;
    float rad     = 2.0f * fs_x;
    float cx      = ((float)ox + 0.5f) * scale_x - 0.5f;
    int x0        = (int)silo_ceilf(cx - rad);
    int x1        = (int)floorf(cx + rad);

    float sum = 0.0f;
    float wsum = 0.0f;

    if (in_fmt == SILO_FMT_P010) {
        const unsigned short *row = (const unsigned short *)(src_y + (size_t)y * src_y_stride);
        for (int ix = x0; ix <= x1; ix++) {
            float w = dev_mitchell_w((cx - (float)ix) * inv_fs);
            int sx = silo_clamp_i(ix, 0, in_w - 1);
            sum = silo_fmaf(w, (float)(row[sx] >> 6), sum);
            wsum += w;
        }
    } else if (in_fmt == SILO_FMT_P016) {
        const unsigned short *row = (const unsigned short *)(src_y + (size_t)y * src_y_stride);
        for (int ix = x0; ix <= x1; ix++) {
            float w = dev_mitchell_w((cx - (float)ix) * inv_fs);
            int sx = silo_clamp_i(ix, 0, in_w - 1);
            sum = silo_fmaf(w, (float)row[sx], sum);
            wsum += w;
        }
    } else {
        const unsigned char *row = src_y + (size_t)y * src_y_stride;
        for (int ix = x0; ix <= x1; ix++) {
            float w = dev_mitchell_w((cx - (float)ix) * inv_fs);
            int sx = silo_clamp_i(ix, 0, in_w - 1);
            sum = silo_fmaf(w, (float)row[sx], sum);
            wsum += w;
        }
    }

    dst_hy[(size_t)y * out_w + ox] = (wsum > 1e-6f) ? silo_trunc_half((sum / wsum) * in_inv_max) : 0.0f;
}

extern "C" __global__ void silo_mitchell_h_uv(
    const unsigned char * __restrict__ src_u,
    const unsigned char * __restrict__ src_v,
    int src_u_stride, int src_v_stride,
    float2 * __restrict__ dst_huv,
    int in_cw, int in_ch, int out_w,
    int in_fmt, float in_inv_max,
    float chroma_shift_x)
{
    int ox = blockIdx.x * blockDim.x + threadIdx.x;
    int cy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ox >= out_w || cy >= in_ch)
        return;

    float scale_x = (float)in_cw / (float)out_w;
    float fs_x    = silo_fmaxf(scale_x, 1.0f);
    float inv_fs  = 1.0f / fs_x;
    float rad     = 2.0f * fs_x;
    float ccx     = ((float)ox + 0.5f) * scale_x - 0.5f + chroma_shift_x;
    int x0        = (int)silo_ceilf(ccx - rad);
    int x1        = (int)floorf(ccx + rad);

    float sum_u = 0.0f, sum_v = 0.0f, wsum = 0.0f;

    if (in_fmt == SILO_FMT_P010) {
        const ushort2 *row = (const ushort2 *)(src_u + (size_t)cy * src_u_stride);
        for (int ix = x0; ix <= x1; ix++) {
            float w = dev_mitchell_w((ccx - (float)ix) * inv_fs);
            int sx = silo_clamp_i(ix, 0, in_cw - 1);
            ushort2 c = row[sx];
            sum_u = silo_fmaf(w, (float)(c.x >> 6), sum_u);
            sum_v = silo_fmaf(w, (float)(c.y >> 6), sum_v);
            wsum += w;
        }
    } else if (in_fmt == SILO_FMT_P016) {
        const ushort2 *row = (const ushort2 *)(src_u + (size_t)cy * src_u_stride);
        for (int ix = x0; ix <= x1; ix++) {
            float w = dev_mitchell_w((ccx - (float)ix) * inv_fs);
            int sx = silo_clamp_i(ix, 0, in_cw - 1);
            ushort2 c = row[sx];
            sum_u = silo_fmaf(w, (float)c.x, sum_u);
            sum_v = silo_fmaf(w, (float)c.y, sum_v);
            wsum += w;
        }
    } else if (in_fmt == SILO_FMT_NV12) {
        const unsigned char *row = src_u + (size_t)cy * src_u_stride;
        for (int ix = x0; ix <= x1; ix++) {
            float w = dev_mitchell_w((ccx - (float)ix) * inv_fs);
            int sx = silo_clamp_i(ix, 0, in_cw - 1);
            sum_u = silo_fmaf(w, (float)row[sx << 1], sum_u);
            sum_v = silo_fmaf(w, (float)row[(sx << 1) + 1], sum_v);
            wsum += w;
        }
    } else {
        const unsigned char *ru = src_u + (size_t)cy * src_u_stride;
        const unsigned char *rv = src_v + (size_t)cy * src_v_stride;
        for (int ix = x0; ix <= x1; ix++) {
            float w = dev_mitchell_w((ccx - (float)ix) * inv_fs);
            int sx = silo_clamp_i(ix, 0, in_cw - 1);
            sum_u = silo_fmaf(w, (float)ru[sx], sum_u);
            sum_v = silo_fmaf(w, (float)rv[sx], sum_v);
            wsum += w;
        }
    }

    float inv = (wsum > 1e-6f) ? (in_inv_max / wsum) : 0.0f;
    dst_huv[(size_t)cy * out_w + ox] = make_float2(silo_trunc_half(sum_u * inv), silo_trunc_half(sum_v * inv));
}

extern "C" __global__ void silo_mitchell_v_tonemap_444(
    const float * __restrict__ src_hy,
    const float2 * __restrict__ src_huv,
    unsigned char * __restrict__ dst_y,
    int dst_y_stride,
    float2 * __restrict__ dst_tm_uv,
    int in_h, int in_ch,
    int out_w, int out_h,
    int enable_dither,
    float chroma_shift_y,
    const SiloColorResolved * __restrict__ params,
    cudaTextureObject_t gamut_tex)
{
    int ox = blockIdx.x * blockDim.x + threadIdx.x;
    int oy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ox >= out_w || oy >= out_h)
        return;

    /* Vertical Mitchell on luma */
    float scale_y = (float)in_h / (float)out_h;
    float fs_y    = silo_fmaxf(scale_y, 1.0f);
    float inv_fsy = 1.0f / fs_y;
    float rad_y   = 2.0f * fs_y;
    float cy      = ((float)oy + 0.5f) * scale_y - 0.5f;
    int y0        = (int)silo_ceilf(cy - rad_y);
    int y1        = (int)floorf(cy + rad_y);

    float sum_y = 0.0f, wsum_y = 0.0f;
    for (int iy = y0; iy <= y1; iy++) {
        float w = dev_mitchell_w((cy - (float)iy) * inv_fsy);
        int sy = silo_clamp_i(iy, 0, in_h - 1);
        sum_y = silo_fmaf(w, src_hy[(size_t)sy * out_w + ox], sum_y);
        wsum_y += w;
    }
    float y_val = (wsum_y > 1e-6f) ? (sum_y / wsum_y) : 0.0f;

    /* Vertical Mitchell on chroma */
    float scale_cy = (float)in_ch / (float)out_h;
    float fs_cy    = silo_fmaxf(scale_cy, 1.0f);
    float inv_fscy = 1.0f / fs_cy;
    float rad_cy   = 2.0f * fs_cy;
    float ccy      = ((float)oy + 0.5f) * scale_cy - 0.5f + chroma_shift_y;
    int cy0        = (int)silo_ceilf(ccy - rad_cy);
    int cy1        = (int)floorf(ccy + rad_cy);

    float sum_u = 0.0f, sum_v = 0.0f, wsum_c = 0.0f;
    for (int iy = cy0; iy <= cy1; iy++) {
        float w = dev_mitchell_w((ccy - (float)iy) * inv_fscy);
        int sy = silo_clamp_i(iy, 0, in_ch - 1);
        float2 c = src_huv[(size_t)sy * out_w + ox];
        sum_u = silo_fmaf(w, c.x, sum_u);
        sum_v = silo_fmaf(w, c.y, sum_v);
        wsum_c += w;
    }
    float inv_wc = (wsum_c > 1e-6f) ? (1.0f / wsum_c) : 0.0f;
    float cb_val = silo_trunc_half(sum_u * inv_wc);
    float cr_val = silo_trunc_half(sum_v * inv_wc);
    y_val = silo_trunc_half(y_val);

    float out_y, out_cb, out_cr;
    dev_eval_ycbcr(params, gamut_tex, y_val, cb_val, cr_val, &out_y, &out_cb, &out_cr);

    float dy = enable_dither ? silo_bayer8x8(ox, oy) : 0.0f;
    dst_y[(size_t)oy * dst_y_stride + ox] = (unsigned char)silo_f2u8_255(silo_trunc_half(out_y) * 255.0f + dy);
    dst_tm_uv[(size_t)oy * out_w + ox]    = make_float2(silo_trunc_half(out_cb) * 255.0f, silo_trunc_half(out_cr) * 255.0f);
}

extern "C" __global__ void silo_chroma_h_mitchell_420(
    const float2 * __restrict__ src_uv,
    float2 * __restrict__ dst_uv_h,
    int out_w, int out_h, int out_cw)
{
    int cx = blockIdx.x * blockDim.x + threadIdx.x;
    int y  = blockIdx.y * blockDim.y + threadIdx.y;
    if (cx >= out_cw || y >= out_h)
        return;

    const float w0 = 128.0f / 288.0f;
    const float w1 =  77.0f / 288.0f;
    const float w2 =   8.0f / 288.0f;
    const float w3 =  -5.0f / 288.0f;

    const float2 *row = src_uv + (size_t)y * out_w;
    int x = cx << 1;
    float2 xm3 = row[silo_clamp_i(x - 3, 0, out_w - 1)];
    float2 xm2 = row[silo_clamp_i(x - 2, 0, out_w - 1)];
    float2 xm1 = row[silo_clamp_i(x - 1, 0, out_w - 1)];
    float2 x0  = row[silo_clamp_i(x,     0, out_w - 1)];
    float2 xp1 = row[silo_clamp_i(x + 1, 0, out_w - 1)];
    float2 xp2 = row[silo_clamp_i(x + 2, 0, out_w - 1)];
    float2 xp3 = row[silo_clamp_i(x + 3, 0, out_w - 1)];

    float u = w0 * x0.x + w1 * (xm1.x + xp1.x) + w2 * (xm2.x + xp2.x) + w3 * (xm3.x + xp3.x);
    float v = w0 * x0.y + w1 * (xm1.y + xp1.y) + w2 * (xm2.y + xp2.y) + w3 * (xm3.y + xp3.y);
    dst_uv_h[(size_t)y * out_cw + cx] = make_float2(u, v);
}

extern "C" __global__ void silo_chroma_v_mitchell_420(
    const float2 * __restrict__ src_uv_h,
    unsigned char * __restrict__ dst_u,
    unsigned char * __restrict__ dst_v,
    int dst_u_stride, int dst_v_stride,
    int out_cw, int out_h, int out_ch,
    int out_fmt, int enable_dither)
{
    int cx = blockIdx.x * blockDim.x + threadIdx.x;
    int cy = blockIdx.y * blockDim.y + threadIdx.y;
    if (cx >= out_cw || cy >= out_ch)
        return;

    const float w0 = 901.0f / 2304.0f;
    const float w1 = 295.0f / 2304.0f;
    const float w2 = -27.0f / 2304.0f;
    const float w3 = -17.0f / 2304.0f;

    int y = cy << 1;
    float2 ym3 = src_uv_h[(size_t)silo_clamp_i(y - 3, 0, out_h - 1) * out_cw + cx];
    float2 ym2 = src_uv_h[(size_t)silo_clamp_i(y - 2, 0, out_h - 1) * out_cw + cx];
    float2 ym1 = src_uv_h[(size_t)silo_clamp_i(y - 1, 0, out_h - 1) * out_cw + cx];
    float2 y0  = src_uv_h[(size_t)silo_clamp_i(y,     0, out_h - 1) * out_cw + cx];
    float2 yp1 = src_uv_h[(size_t)silo_clamp_i(y + 1, 0, out_h - 1) * out_cw + cx];
    float2 yp2 = src_uv_h[(size_t)silo_clamp_i(y + 2, 0, out_h - 1) * out_cw + cx];
    float2 yp3 = src_uv_h[(size_t)silo_clamp_i(y + 3, 0, out_h - 1) * out_cw + cx];
    float2 yp4 = src_uv_h[(size_t)silo_clamp_i(y + 4, 0, out_h - 1) * out_cw + cx];

    float u = w0 * (y0.x + yp1.x) + w1 * (ym1.x + yp2.x) + w2 * (ym2.x + yp3.x) + w3 * (ym3.x + yp4.x);
    float v = w0 * (y0.y + yp1.y) + w1 * (ym1.y + yp2.y) + w2 * (ym2.y + yp3.y) + w3 * (ym3.y + yp4.y);

    float dc = enable_dither ? silo_bayer8x8(cx, cy) : 0.0f;
    unsigned char out_cb = (unsigned char)silo_f2u8_255(u + dc);
    unsigned char out_cr = (unsigned char)silo_f2u8_255(v + dc);

    if (out_fmt == SILO_FMT_NV12) {
        dst_u[(size_t)cy * dst_u_stride + (cx << 1)]     = out_cb;
        dst_u[(size_t)cy * dst_u_stride + (cx << 1) + 1] = out_cr;
    } else {
        dst_u[(size_t)cy * dst_u_stride + cx] = out_cb;
        dst_v[(size_t)cy * dst_v_stride + cx] = out_cr;
    }
}

/* ---- Dolby Vision P5 4K-reshape -> PQ-BT.2020 Mitchell scaling kernels ---- */

extern "C" __global__ void silo_dovi_linearize_4k(
    const unsigned char * __restrict__ src_y,
    const unsigned char * __restrict__ src_u,
    const unsigned char * __restrict__ src_v,
    int src_y_stride, int src_u_stride, int src_v_stride,
    float * __restrict__ dst_r,
    float * __restrict__ dst_g,
    float * __restrict__ dst_b,
    int in_w, int in_h,
    int in_fmt, float in_inv_max,
    float chroma_shift_x, float chroma_shift_y,
    const SiloColorResolved * __restrict__ params,
    cudaTextureObject_t gamut_tex)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= in_w || y >= in_h)
        return;

    int in_cw = (in_w + 1) >> 1;
    int in_ch = (in_h + 1) >> 1;

    float y_val = read_luma_fmt(src_y, src_y_stride, x, y, in_fmt) * in_inv_max;

    float csx = ((float)x + 0.5f) * 0.5f - 0.5f + chroma_shift_x;
    float csy = ((float)y + 0.5f) * 0.5f - 0.5f + chroma_shift_y;
    float2 uv = sample_uv_bilerp_fmt(src_u, src_v, src_u_stride, src_v_stride,
                                     in_cw, in_ch, csx, csy, in_fmt);

    float sig[3] = { y_val, uv.x * in_inv_max, uv.y * in_inv_max };
    dev_eval_dovi_reshape(&params->dovi, sig);

    float lmspq_dv[3];
    dev_mat3_apply(params->yuv_to_rgb, sig, lmspq_dv);
    lmspq_dv[0] += params->yuv_to_rgb_offset[0];
    lmspq_dv[1] += params->yuv_to_rgb_offset[1];
    lmspq_dv[2] += params->yuv_to_rgb_offset[2];

    float lms_dv[3] = {
        dev_pq_eotf_10k(lmspq_dv[0]),
        dev_pq_eotf_10k(lmspq_dv[1]),
        dev_pq_eotf_10k(lmspq_dv[2]),
    };

    float rgb_bt2020[3];
    dev_mat3_apply(params->dovi_lms_to_bt2020, lms_dv, rgb_bt2020);
    /* Store PQ-encoded BT.2020 R'G'B' [0..1] (exact match to libplacebo pl_shader_decode_color!) */
    size_t idx = (size_t)y * in_w + x;
    dst_r[idx] = dev_pq_oetf_10k(rgb_bt2020[0]);
    dst_g[idx] = dev_pq_oetf_10k(rgb_bt2020[1]);
    dst_b[idx] = dev_pq_oetf_10k(rgb_bt2020[2]);
}

extern "C" __global__ void silo_mitchell_h_rgb(
    const float * __restrict__ src_r,
    const float * __restrict__ src_g,
    const float * __restrict__ src_b,
    float * __restrict__ dst_hr,
    float * __restrict__ dst_hg,
    float * __restrict__ dst_hb,
    int in_w, int in_h, int out_w)
{
    int ox = blockIdx.x * blockDim.x + threadIdx.x;
    int y  = blockIdx.y * blockDim.y + threadIdx.y;
    if (ox >= out_w || y >= in_h)
        return;

    float scale_x = (float)in_w / (float)out_w;
    float fs_x    = silo_fmaxf(scale_x, 1.0f);
    float inv_fs  = 1.0f / fs_x;
    float rad     = 2.0f * fs_x;
    float cx      = ((float)ox + 0.5f) * scale_x - 0.5f;
    int x0        = (int)silo_ceilf(cx - rad);
    int x1        = (int)floorf(cx + rad);

    size_t row_off = (size_t)y * in_w;
    float sr = 0.0f, sg = 0.0f, sb = 0.0f, wsum = 0.0f;
    for (int ix = x0; ix <= x1; ix++) {
        float w = dev_mitchell_w((cx - (float)ix) * inv_fs);
        int sx = silo_clamp_i(ix, 0, in_w - 1);
        sr = silo_fmaf(w, src_r[row_off + sx], sr);
        sg = silo_fmaf(w, src_g[row_off + sx], sg);
        sb = silo_fmaf(w, src_b[row_off + sx], sb);
        wsum += w;
    }

    float inv = (wsum > 1e-6f) ? (1.0f / wsum) : 0.0f;
    size_t dst_idx = (size_t)y * out_w + ox;
    dst_hr[dst_idx] = silo_trunc_half(sr * inv);
    dst_hg[dst_idx] = silo_trunc_half(sg * inv);
    dst_hb[dst_idx] = silo_trunc_half(sb * inv);
}

extern "C" __global__ void silo_mitchell_v_tonemap_rgb(
    const float * __restrict__ src_hr,
    const float * __restrict__ src_hg,
    const float * __restrict__ src_hb,
    unsigned char * __restrict__ dst_y,
    int dst_y_stride,
    float2 * __restrict__ dst_tm_uv,
    int in_h, int out_w, int out_h,
    int enable_dither,
    const SiloColorResolved * __restrict__ params,
    cudaTextureObject_t gamut_tex)
{
    int ox = blockIdx.x * blockDim.x + threadIdx.x;
    int oy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ox >= out_w || oy >= out_h)
        return;

    float scale_y = (float)in_h / (float)out_h;
    float fs_y    = silo_fmaxf(scale_y, 1.0f);
    float inv_fsy = 1.0f / fs_y;
    float rad_y   = 2.0f * fs_y;
    float cy      = ((float)oy + 0.5f) * scale_y - 0.5f;
    int y0        = (int)silo_ceilf(cy - rad_y);
    int y1        = (int)floorf(cy + rad_y);

    float sr = 0.0f, sg = 0.0f, sb = 0.0f, wsum = 0.0f;
    for (int iy = y0; iy <= y1; iy++) {
        float w = dev_mitchell_w((cy - (float)iy) * inv_fsy);
        int sy = silo_clamp_i(iy, 0, in_h - 1);
        size_t idx = (size_t)sy * out_w + ox;
        sr = silo_fmaf(w, src_hr[idx], sr);
        sg = silo_fmaf(w, src_hg[idx], sg);
        sb = silo_fmaf(w, src_hb[idx], sb);
        wsum += w;
    }

    float inv = (wsum > 1e-6f) ? (1.0f / wsum) : 0.0f;
    float rgb10k[3] = {
        dev_pq_eotf_10k(silo_trunc_half(sr * inv)),
        dev_pq_eotf_10k(silo_trunc_half(sg * inv)),
        dev_pq_eotf_10k(silo_trunc_half(sb * inv)),
    };
    float lms10k[3];
    dev_mat3_apply(params->src_rgb_to_lms, rgb10k, lms10k);

    float out_y, out_cb, out_cr;
    dev_eval_from_lms10k(params, lms10k, gamut_tex, &out_y, &out_cb, &out_cr);

    float dy = enable_dither ? silo_bayer8x8(ox, oy) : 0.0f;
    dst_y[(size_t)oy * dst_y_stride + ox] = (unsigned char)silo_f2u8_255(silo_trunc_half(out_y) * 255.0f + dy);
    dst_tm_uv[(size_t)oy * out_w + ox]    = make_float2(silo_trunc_half(out_cb) * 255.0f, silo_trunc_half(out_cr) * 255.0f);
}

/* ============================================================================
 * KERNELS 7: Table-driven separable Mitchell (same filter as kernels 5 & 6)
 *
 * The host precomputes, per output sample, the first source index and the
 * normalised tap weights, zero-padded to a fixed tap count TP. Each kernel is
 * instantiated for fixed TP so the tap loops unroll and the weights stay in
 * registers. Horizontal kernels process SILO_TAB_ROWS source rows per thread
 * so the weights and clamped indices are set up once and reused.
 * Table row layout: [start, w0 .. w(TP-1)].
 * ============================================================================ */

#define SILO_TAB_ROWS 4

#define SILO_DEF_TAB_H_Y(TP)                                                                   \
extern "C" __global__ void silo_tab_h_y_##TP(                                                  \
    const unsigned char * __restrict__ src_y, int src_y_stride,                                \
    float * __restrict__ dst_hy, const float * __restrict__ tab,                               \
    int in_w, int in_h, int out_w, int in_fmt, float in_inv_max)                               \
{                                                                                              \
    int ox = blockIdx.x * blockDim.x + threadIdx.x;                                            \
    int y0 = (blockIdx.y * blockDim.y + threadIdx.y) * SILO_TAB_ROWS;                          \
    if (ox >= out_w || y0 >= in_h)                                                             \
        return;                                                                                \
    const float *t = tab + (size_t)ox * (TP + 1);                                              \
    const int x0 = (int)t[0];                                                                  \
    float w[TP];                                                                               \
    int sx[TP];                                                                                \
    _Pragma("unroll")                                                                          \
    for (int k = 0; k < TP; k++) {                                                             \
        w[k]  = t[1 + k] * in_inv_max;                                                         \
        sx[k] = silo_clamp_i(x0 + k, 0, in_w - 1);                                             \
    }                                                                                          \
    const int rows = (in_h - y0 < SILO_TAB_ROWS) ? (in_h - y0) : SILO_TAB_ROWS;                \
    if (in_fmt == SILO_FMT_P010 || in_fmt == SILO_FMT_P016) {                                  \
        const int sh = (in_fmt == SILO_FMT_P010) ? 6 : 0;                                      \
        for (int r = 0; r < rows; r++) {                                                       \
            const unsigned short *row = (const unsigned short *)(src_y + (size_t)(y0 + r) * src_y_stride); \
            float sum = 0.0f;                                                                  \
            _Pragma("unroll")                                                                  \
            for (int k = 0; k < TP; k++)                                                       \
                sum = silo_fmaf(w[k], (float)(row[sx[k]] >> sh), sum);                         \
            dst_hy[(size_t)(y0 + r) * out_w + ox] = silo_trunc_half(sum);                      \
        }                                                                                      \
    } else {                                                                                   \
        for (int r = 0; r < rows; r++) {                                                       \
            const unsigned char *row = src_y + (size_t)(y0 + r) * src_y_stride;                \
            float sum = 0.0f;                                                                  \
            _Pragma("unroll")                                                                  \
            for (int k = 0; k < TP; k++)                                                       \
                sum = silo_fmaf(w[k], (float)row[sx[k]], sum);                                 \
            dst_hy[(size_t)(y0 + r) * out_w + ox] = silo_trunc_half(sum);                      \
        }                                                                                      \
    }                                                                                          \
}

SILO_DEF_TAB_H_Y(8)
SILO_DEF_TAB_H_Y(12)
SILO_DEF_TAB_H_Y(16)

/* Horizontal chroma, 8 taps (covers every ratio the luma tables cover). */
extern "C" __global__ void silo_tab_h_uv_8(
    const unsigned char * __restrict__ src_u,
    const unsigned char * __restrict__ src_v,
    int src_u_stride, int src_v_stride,
    float2 * __restrict__ dst_huv, const float * __restrict__ tab,
    int in_cw, int in_ch, int out_w, int in_fmt, float in_inv_max)
{
    int ox  = blockIdx.x * blockDim.x + threadIdx.x;
    int cy0 = (blockIdx.y * blockDim.y + threadIdx.y) * SILO_TAB_ROWS;
    if (ox >= out_w || cy0 >= in_ch)
        return;
    const float *t = tab + (size_t)ox * 9;
    const int x0 = (int)t[0];
    float w[8];
    int sx[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        w[k]  = t[1 + k] * in_inv_max;
        sx[k] = silo_clamp_i(x0 + k, 0, in_cw - 1);
    }
    const int rows = (in_ch - cy0 < SILO_TAB_ROWS) ? (in_ch - cy0) : SILO_TAB_ROWS;
    for (int r = 0; r < rows; r++) {
        const int cy = cy0 + r;
        float su = 0.0f, sv = 0.0f;
        if (in_fmt == SILO_FMT_P010 || in_fmt == SILO_FMT_P016) {
            const int sh = (in_fmt == SILO_FMT_P010) ? 6 : 0;
            const ushort2 *row = (const ushort2 *)(src_u + (size_t)cy * src_u_stride);
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                const ushort2 c = row[sx[k]];
                su = silo_fmaf(w[k], (float)(c.x >> sh), su);
                sv = silo_fmaf(w[k], (float)(c.y >> sh), sv);
            }
        } else if (in_fmt == SILO_FMT_NV12) {
            const unsigned char *row = src_u + (size_t)cy * src_u_stride;
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                su = silo_fmaf(w[k], (float)row[sx[k] << 1], su);
                sv = silo_fmaf(w[k], (float)row[(sx[k] << 1) + 1], sv);
            }
        } else {
            const unsigned char *ru = src_u + (size_t)cy * src_u_stride;
            const unsigned char *rv = src_v + (size_t)cy * src_v_stride;
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                su = silo_fmaf(w[k], (float)ru[sx[k]], su);
                sv = silo_fmaf(w[k], (float)rv[sx[k]], sv);
            }
        }
        dst_huv[(size_t)cy * out_w + ox] = make_float2(silo_trunc_half(su), silo_trunc_half(sv));
    }
}

#define SILO_DEF_TAB_V_TM(NAME, TP, EVAL_LUT)                                                               \
extern "C" __global__ void NAME(                                                            \
    const float * __restrict__ src_hy,                                                         \
    const float2 * __restrict__ src_huv,                                                       \
    unsigned char * __restrict__ dst_y, int dst_y_stride,                                      \
    float2 * __restrict__ dst_tm_uv,                                                           \
    const float * __restrict__ tab_y, const float * __restrict__ tab_c,                        \
    int in_h, int in_ch, int out_w, int out_h, int enable_dither,                              \
    const SiloColorResolved * __restrict__ params,                                             \
    cudaTextureObject_t gamut_tex,                                                             \
    cudaTextureObject_t lut_tex,                                                               \
    float lsy, float loy, float lsu, float lou, float lsv, float lov)                          \
{                                                                                              \
    int ox = blockIdx.x * blockDim.x + threadIdx.x;                                            \
    int oy = blockIdx.y * blockDim.y + threadIdx.y;                                            \
    if (ox >= out_w || oy >= out_h)                                                            \
        return;                                                                                \
    const float *ty = tab_y + (size_t)oy * (TP + 1);                                           \
    const float *tc = tab_c + (size_t)oy * 9;                                                  \
    const int y0 = (int)ty[0];                                                                 \
    const int c0 = (int)tc[0];                                                                 \
    float y_val = 0.0f, cb_val = 0.0f, cr_val = 0.0f;                                          \
    _Pragma("unroll")                                                                          \
    for (int k = 0; k < TP; k++) {                                                             \
        const int sy = silo_clamp_i(y0 + k, 0, in_h - 1);                                      \
        y_val = silo_fmaf(ty[1 + k], src_hy[(size_t)sy * out_w + ox], y_val);                  \
    }                                                                                          \
    _Pragma("unroll")                                                                          \
    for (int k = 0; k < 8; k++) {                                                              \
        const int sy = silo_clamp_i(c0 + k, 0, in_ch - 1);                                     \
        const float2 c = src_huv[(size_t)sy * out_w + ox];                                     \
        cb_val = silo_fmaf(tc[1 + k], c.x, cb_val);                                            \
        cr_val = silo_fmaf(tc[1 + k], c.y, cr_val);                                            \
    }                                                                                          \
    float out_y, out_cb, out_cr;                                                               \
    if (EVAL_LUT) {                                                                            \
        const float4 p = silo_tex3d_f4(lut_tex, silo_fmaf(cb_val, lsu, lou),                   \
                                       silo_fmaf(cr_val, lsv, lov), silo_fmaf(y_val, lsy, loy)); \
        out_y = p.x * (1.0f / 255.0f); out_cb = p.y * (1.0f / 255.0f); out_cr = p.z * (1.0f / 255.0f); \
    } else {                                                                                   \
        y_val = silo_trunc_half(y_val); cb_val = silo_trunc_half(cb_val); cr_val = silo_trunc_half(cr_val); \
        dev_eval_ycbcr(params, gamut_tex, y_val, cb_val, cr_val, &out_y, &out_cb, &out_cr);    \
    }                                                                                          \
    float dy = enable_dither ? silo_bayer8x8(ox, oy) : 0.0f;                                   \
    dst_y[(size_t)oy * dst_y_stride + ox] = (unsigned char)silo_f2u8_255(silo_trunc_half(out_y) * 255.0f + dy); \
    dst_tm_uv[(size_t)oy * out_w + ox]    = make_float2(silo_trunc_half(out_cb) * 255.0f, silo_trunc_half(out_cr) * 255.0f);     \
}

SILO_DEF_TAB_V_TM(silo_tab_v_tonemap_444_8,  8,  0)
SILO_DEF_TAB_V_TM(silo_tab_v_tonemap_444_12, 12, 0)
SILO_DEF_TAB_V_TM(silo_tab_v_tonemap_444_16, 16, 0)
SILO_DEF_TAB_V_TM(silo_tab_v_tonemap_444_lut_8,  8,  1)
SILO_DEF_TAB_V_TM(silo_tab_v_tonemap_444_lut_12, 12, 1)
SILO_DEF_TAB_V_TM(silo_tab_v_tonemap_444_lut_16, 16, 1)
