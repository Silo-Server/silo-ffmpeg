/*
 * Silo high-speed pure-SDR CUDA scaling & 10-bit->8-bit dither kernels.
 *
 * Compiled via Clang --enable-cuda-llvm with FFmpeg's compat/cuda/cuda_runtime.h
 * (zero external CUDA SDK headers required).
 *
 * Key advantages over FFmpeg's stock scale_cuda:
 *   1. Zero per-frame cuTexObjectCreate/Destroy calls (direct coalesced device
 *      memory reads via CUdeviceptr).
 *   2. Proper anti-aliased downscale support widening (rad = a * max(scale, 1.0))
 *      via CPU-precomputed 1D tap tables (Lanczos-3, Mitchell-Netravali,
 *      Catmull-Rom, Spline36, Bicubic) instead of scale_cuda's hardcoded 4x4 grid.
 *   3. Exact 4:2:0 chroma siting preservation (AVCHROMA_LOC_LEFT/CENTER/TOPLEFT).
 *   4. Combined 2-launch separable pipeline (Y+UV concurrently via blockIdx.z)
 *      using compact FP16 intermediates, 4-way tap reuse, and coalesced 32-bit
 *      output stores, plus 1-launch 4x2 P010->NV12 dither and fast bilinear paths.
 *
 * Copyright (c) 2026 Silo Contributors
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#include <stddef.h>

#define SILO_SCALE_FMT_NV12    0
#define SILO_SCALE_FMT_YUV420P 1
#define SILO_SCALE_FMT_P010    2
#define SILO_SCALE_FMT_P016    3

static __inline__ __device__ float ss_fminf(float a, float b) { return a < b ? a : b; }
static __inline__ __device__ float ss_fmaxf(float a, float b) { return a > b ? a : b; }
static __inline__ __device__ float ss_clampf(float x, float lo, float hi) { return ss_fminf(ss_fmaxf(x, lo), hi); }
static __inline__ __device__ float ss_fmaf(float a, float b, float c) { return __builtin_fmaf(a, b, c); }
static __inline__ __device__ float ss_mixf(float a, float b, float t) { return a + (b - a) * t; }
static __inline__ __device__ int   ss_clamp_i(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

static __inline__ __device__ unsigned short ss_f32_to_f16(float f)
{
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

static __inline__ __device__ float ss_f16_to_f32(unsigned short h)
{
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

static __inline__ __device__ unsigned int ss_f2u8_255(float v)
{
    float c = ss_clampf(v, 0.0f, 255.0f);
    unsigned int r;
    asm("cvt.rni.u32.f32 %0, %1;" : "=r"(r) : "f"(c));
    return r;
}

static __inline__ __device__ float ss_bayer8x8(int x, int y)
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

/* ============================================================================
 * KERNEL 1: Combined Separable Horizontal Pass (z=0: Luma, z=1: Chroma)
 * 4 source rows per thread -> 4-way tap table reuse, FP16 intermediate output.
 * Input scaling (1.0 for 8-bit, 0.25 for P010>>6, 1/256 for P016) is baked
 * directly into weights so FP16 intermediate is always in [0..255] range.
 * ============================================================================ */

extern "C" __global__ void silo_scale_sep_h_combined(
    const unsigned char * __restrict__ src_y,
    const unsigned char * __restrict__ src_u,
    const unsigned char * __restrict__ src_v,
    int src_y_stride, int src_u_stride, int src_v_stride,
    unsigned short * __restrict__ dst_hy,
    ushort2 * __restrict__ dst_huv,
    const int4 * __restrict__ hy_spans,
    const float * __restrict__ hy_weights,
    const int4 * __restrict__ huv_spans,
    const float * __restrict__ huv_weights,
    int in_w, int in_h, int out_w,
    int in_cw, int in_ch, int out_cw,
    int in_fmt)
{
    if (blockIdx.z == 0) {
        int ox = blockIdx.x * blockDim.x + threadIdx.x;
        int y0 = (blockIdx.y * blockDim.y + threadIdx.y) << 2;
        if (ox >= out_w || y0 >= in_h)
            return;

        int4 sp = hy_spans[ox]; /* x=w_off, y=cnt, z=x0 */
        int y1 = (y0 + 1 < in_h) ? (y0 + 1) : (in_h - 1);
        int y2 = (y0 + 2 < in_h) ? (y0 + 2) : (in_h - 1);
        int y3 = (y0 + 3 < in_h) ? (y0 + 3) : (in_h - 1);

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;

        if (in_fmt == SILO_SCALE_FMT_P010) {
            const unsigned short *r0 = (const unsigned short *)(src_y + (size_t)y0 * src_y_stride);
            const unsigned short *r1 = (const unsigned short *)(src_y + (size_t)y1 * src_y_stride);
            const unsigned short *r2 = (const unsigned short *)(src_y + (size_t)y2 * src_y_stride);
            const unsigned short *r3 = (const unsigned short *)(src_y + (size_t)y3 * src_y_stride);
            for (int k = 0; k < sp.y; k++) {
                float w = hy_weights[sp.x + k];
                int sx = ss_clamp_i(sp.z + k, 0, in_w - 1);
                s0 = ss_fmaf(w, (float)(r0[sx] >> 6), s0);
                s1 = ss_fmaf(w, (float)(r1[sx] >> 6), s1);
                s2 = ss_fmaf(w, (float)(r2[sx] >> 6), s2);
                s3 = ss_fmaf(w, (float)(r3[sx] >> 6), s3);
            }
        } else if (in_fmt == SILO_SCALE_FMT_P016) {
            const unsigned short *r0 = (const unsigned short *)(src_y + (size_t)y0 * src_y_stride);
            const unsigned short *r1 = (const unsigned short *)(src_y + (size_t)y1 * src_y_stride);
            const unsigned short *r2 = (const unsigned short *)(src_y + (size_t)y2 * src_y_stride);
            const unsigned short *r3 = (const unsigned short *)(src_y + (size_t)y3 * src_y_stride);
            for (int k = 0; k < sp.y; k++) {
                float w = hy_weights[sp.x + k];
                int sx = ss_clamp_i(sp.z + k, 0, in_w - 1);
                s0 = ss_fmaf(w, (float)r0[sx], s0);
                s1 = ss_fmaf(w, (float)r1[sx], s1);
                s2 = ss_fmaf(w, (float)r2[sx], s2);
                s3 = ss_fmaf(w, (float)r3[sx], s3);
            }
        } else {
            const unsigned char *r0 = src_y + (size_t)y0 * src_y_stride;
            const unsigned char *r1 = src_y + (size_t)y1 * src_y_stride;
            const unsigned char *r2 = src_y + (size_t)y2 * src_y_stride;
            const unsigned char *r3 = src_y + (size_t)y3 * src_y_stride;
            for (int k = 0; k < sp.y; k++) {
                float w = hy_weights[sp.x + k];
                int sx = ss_clamp_i(sp.z + k, 0, in_w - 1);
                s0 = ss_fmaf(w, (float)r0[sx], s0);
                s1 = ss_fmaf(w, (float)r1[sx], s1);
                s2 = ss_fmaf(w, (float)r2[sx], s2);
                s3 = ss_fmaf(w, (float)r3[sx], s3);
            }
        }

        dst_hy[(size_t)y0 * out_w + ox] = ss_f32_to_f16(s0);
        if (y0 + 1 < in_h) dst_hy[(size_t)(y0 + 1) * out_w + ox] = ss_f32_to_f16(s1);
        if (y0 + 2 < in_h) dst_hy[(size_t)(y0 + 2) * out_w + ox] = ss_f32_to_f16(s2);
        if (y0 + 3 < in_h) dst_hy[(size_t)(y0 + 3) * out_w + ox] = ss_f32_to_f16(s3);
    } else {
        int ocx = blockIdx.x * blockDim.x + threadIdx.x;
        int cy0 = (blockIdx.y * blockDim.y + threadIdx.y) << 2;
        if (ocx >= out_cw || cy0 >= in_ch)
            return;

        int4 sp = huv_spans[ocx];
        int cy1 = (cy0 + 1 < in_ch) ? (cy0 + 1) : (in_ch - 1);
        int cy2 = (cy0 + 2 < in_ch) ? (cy0 + 2) : (in_ch - 1);
        int cy3 = (cy0 + 3 < in_ch) ? (cy0 + 3) : (in_ch - 1);

        float u0 = 0.0f, v0 = 0.0f, u1 = 0.0f, v1 = 0.0f;
        float u2 = 0.0f, v2 = 0.0f, u3 = 0.0f, v3 = 0.0f;

        if (in_fmt == SILO_SCALE_FMT_P010) {
            const ushort2 *r0 = (const ushort2 *)(src_u + (size_t)cy0 * src_u_stride);
            const ushort2 *r1 = (const ushort2 *)(src_u + (size_t)cy1 * src_u_stride);
            const ushort2 *r2 = (const ushort2 *)(src_u + (size_t)cy2 * src_u_stride);
            const ushort2 *r3 = (const ushort2 *)(src_u + (size_t)cy3 * src_u_stride);
            for (int k = 0; k < sp.y; k++) {
                float w = huv_weights[sp.x + k];
                int sx = ss_clamp_i(sp.z + k, 0, in_cw - 1);
                ushort2 c0 = r0[sx], c1 = r1[sx], c2 = r2[sx], c3 = r3[sx];
                u0 = ss_fmaf(w, (float)(c0.x >> 6), u0); v0 = ss_fmaf(w, (float)(c0.y >> 6), v0);
                u1 = ss_fmaf(w, (float)(c1.x >> 6), u1); v1 = ss_fmaf(w, (float)(c1.y >> 6), v1);
                u2 = ss_fmaf(w, (float)(c2.x >> 6), u2); v2 = ss_fmaf(w, (float)(c2.y >> 6), v2);
                u3 = ss_fmaf(w, (float)(c3.x >> 6), u3); v3 = ss_fmaf(w, (float)(c3.y >> 6), v3);
            }
        } else if (in_fmt == SILO_SCALE_FMT_P016) {
            const ushort2 *r0 = (const ushort2 *)(src_u + (size_t)cy0 * src_u_stride);
            const ushort2 *r1 = (const ushort2 *)(src_u + (size_t)cy1 * src_u_stride);
            const ushort2 *r2 = (const ushort2 *)(src_u + (size_t)cy2 * src_u_stride);
            const ushort2 *r3 = (const ushort2 *)(src_u + (size_t)cy3 * src_u_stride);
            for (int k = 0; k < sp.y; k++) {
                float w = huv_weights[sp.x + k];
                int sx = ss_clamp_i(sp.z + k, 0, in_cw - 1);
                ushort2 c0 = r0[sx], c1 = r1[sx], c2 = r2[sx], c3 = r3[sx];
                u0 = ss_fmaf(w, (float)c0.x, u0); v0 = ss_fmaf(w, (float)c0.y, v0);
                u1 = ss_fmaf(w, (float)c1.x, u1); v1 = ss_fmaf(w, (float)c1.y, v1);
                u2 = ss_fmaf(w, (float)c2.x, u2); v2 = ss_fmaf(w, (float)c2.y, v2);
                u3 = ss_fmaf(w, (float)c3.x, u3); v3 = ss_fmaf(w, (float)c3.y, v3);
            }
        } else if (in_fmt == SILO_SCALE_FMT_NV12) {
            const uchar2 *r0 = (const uchar2 *)(src_u + (size_t)cy0 * src_u_stride);
            const uchar2 *r1 = (const uchar2 *)(src_u + (size_t)cy1 * src_u_stride);
            const uchar2 *r2 = (const uchar2 *)(src_u + (size_t)cy2 * src_u_stride);
            const uchar2 *r3 = (const uchar2 *)(src_u + (size_t)cy3 * src_u_stride);
            for (int k = 0; k < sp.y; k++) {
                float w = huv_weights[sp.x + k];
                int sx = ss_clamp_i(sp.z + k, 0, in_cw - 1);
                uchar2 c0 = r0[sx], c1 = r1[sx], c2 = r2[sx], c3 = r3[sx];
                u0 = ss_fmaf(w, (float)c0.x, u0); v0 = ss_fmaf(w, (float)c0.y, v0);
                u1 = ss_fmaf(w, (float)c1.x, u1); v1 = ss_fmaf(w, (float)c1.y, v1);
                u2 = ss_fmaf(w, (float)c2.x, u2); v2 = ss_fmaf(w, (float)c2.y, v2);
                u3 = ss_fmaf(w, (float)c3.x, u3); v3 = ss_fmaf(w, (float)c3.y, v3);
            }
        } else {
            const unsigned char *ru0 = src_u + (size_t)cy0 * src_u_stride;
            const unsigned char *ru1 = src_u + (size_t)cy1 * src_u_stride;
            const unsigned char *ru2 = src_u + (size_t)cy2 * src_u_stride;
            const unsigned char *ru3 = src_u + (size_t)cy3 * src_u_stride;
            const unsigned char *rv0 = src_v + (size_t)cy0 * src_v_stride;
            const unsigned char *rv1 = src_v + (size_t)cy1 * src_v_stride;
            const unsigned char *rv2 = src_v + (size_t)cy2 * src_v_stride;
            const unsigned char *rv3 = src_v + (size_t)cy3 * src_v_stride;
            for (int k = 0; k < sp.y; k++) {
                float w = huv_weights[sp.x + k];
                int sx = ss_clamp_i(sp.z + k, 0, in_cw - 1);
                u0 = ss_fmaf(w, (float)ru0[sx], u0); v0 = ss_fmaf(w, (float)rv0[sx], v0);
                u1 = ss_fmaf(w, (float)ru1[sx], u1); v1 = ss_fmaf(w, (float)rv1[sx], v1);
                u2 = ss_fmaf(w, (float)ru2[sx], u2); v2 = ss_fmaf(w, (float)rv2[sx], v2);
                u3 = ss_fmaf(w, (float)ru3[sx], u3); v3 = ss_fmaf(w, (float)rv3[sx], v3);
            }
        }

        dst_huv[(size_t)cy0 * out_cw + ocx] = make_ushort2(ss_f32_to_f16(u0), ss_f32_to_f16(v0));
        if (cy0 + 1 < in_ch) dst_huv[(size_t)(cy0 + 1) * out_cw + ocx] = make_ushort2(ss_f32_to_f16(u1), ss_f32_to_f16(v1));
        if (cy0 + 2 < in_ch) dst_huv[(size_t)(cy0 + 2) * out_cw + ocx] = make_ushort2(ss_f32_to_f16(u2), ss_f32_to_f16(v2));
        if (cy0 + 3 < in_ch) dst_huv[(size_t)(cy0 + 3) * out_cw + ocx] = make_ushort2(ss_f32_to_f16(u3), ss_f32_to_f16(v3));
    }
}

/* ============================================================================
 * KERNEL 2: Combined Separable Vertical Pass (z=0: Luma, z=1: Chroma)
 * 4 output columns per thread (Luma) / 2 chroma pairs per thread (Chroma)
 * -> coalesced 64-bit FP16 loads + coalesced 32-bit uint stores + optional Bayer dither!
 * ============================================================================ */

extern "C" __global__ void silo_scale_sep_v_combined(
    const unsigned short * __restrict__ src_hy,
    const ushort2 * __restrict__ src_huv,
    unsigned char * __restrict__ dst_y,
    unsigned char * __restrict__ dst_u,
    unsigned char * __restrict__ dst_v,
    int dst_y_stride, int dst_u_stride, int dst_v_stride,
    const int4 * __restrict__ vy_spans,
    const float * __restrict__ vy_weights,
    const int4 * __restrict__ vuv_spans,
    const float * __restrict__ vuv_weights,
    int in_h, int out_w, int out_h,
    int in_ch, int out_cw, int out_ch,
    int out_fmt, int enable_dither)
{
    if (blockIdx.z == 0) {
        int ox0 = (blockIdx.x * blockDim.x + threadIdx.x) << 2;
        int oy  = blockIdx.y * blockDim.y + threadIdx.y;
        if (ox0 >= out_w || oy >= out_h)
            return;

        int4 sp = vy_spans[oy];
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;

        if (ox0 + 3 < out_w && ((out_w & 3) == 0) &&
            ((((size_t)dst_y & 3) == 0) && ((dst_y_stride & 3) == 0))) {
            for (int k = 0; k < sp.y; k++) {
                float w = vy_weights[sp.x + k];
                int sy = ss_clamp_i(sp.z + k, 0, in_h - 1);
                ushort4 h = *(const ushort4 *)(src_hy + (size_t)sy * out_w + ox0);
                s0 = ss_fmaf(w, ss_f16_to_f32(h.x), s0);
                s1 = ss_fmaf(w, ss_f16_to_f32(h.y), s1);
                s2 = ss_fmaf(w, ss_f16_to_f32(h.z), s2);
                s3 = ss_fmaf(w, ss_f16_to_f32(h.w), s3);
            }
            if (enable_dither) {
                s0 += ss_bayer8x8(ox0,     oy);
                s1 += ss_bayer8x8(ox0 + 1, oy);
                s2 += ss_bayer8x8(ox0 + 2, oy);
                s3 += ss_bayer8x8(ox0 + 3, oy);
            }
            unsigned int packed = ss_f2u8_255(s0)
                                | (ss_f2u8_255(s1) << 8)
                                | (ss_f2u8_255(s2) << 16)
                                | (ss_f2u8_255(s3) << 24);
            *(unsigned int *)(dst_y + (size_t)oy * dst_y_stride + ox0) = packed;
        } else {
            for (int c = 0; c < 4 && ox0 + c < out_w; c++) {
                int ox = ox0 + c;
                float s = 0.0f;
                for (int k = 0; k < sp.y; k++) {
                    float w = vy_weights[sp.x + k];
                    int sy = ss_clamp_i(sp.z + k, 0, in_h - 1);
                    s = ss_fmaf(w, ss_f16_to_f32(src_hy[(size_t)sy * out_w + ox]), s);
                }
                if (enable_dither)
                    s += ss_bayer8x8(ox, oy);
                dst_y[(size_t)oy * dst_y_stride + ox] = (unsigned char)ss_f2u8_255(s);
            }
        }
    } else {
        int ocx0 = (blockIdx.x * blockDim.x + threadIdx.x) << 1;
        int ocy  = blockIdx.y * blockDim.y + threadIdx.y;
        if (ocx0 >= out_cw || ocy >= out_ch)
            return;

        int4 sp = vuv_spans[ocy];
        if (ocx0 + 1 < out_cw && ((out_cw & 1) == 0) &&
            (out_fmt != SILO_SCALE_FMT_NV12 ||
             ((((size_t)dst_u & 3) == 0) && ((dst_u_stride & 3) == 0)))) {
            float u0 = 0.0f, v0 = 0.0f, u1 = 0.0f, v1 = 0.0f;
            for (int k = 0; k < sp.y; k++) {
                float w = vuv_weights[sp.x + k];
                int sy = ss_clamp_i(sp.z + k, 0, in_ch - 1);
                ushort4 h = *(const ushort4 *)(src_huv + (size_t)sy * out_cw + ocx0);
                u0 = ss_fmaf(w, ss_f16_to_f32(h.x), u0);
                v0 = ss_fmaf(w, ss_f16_to_f32(h.y), v0);
                u1 = ss_fmaf(w, ss_f16_to_f32(h.z), u1);
                v1 = ss_fmaf(w, ss_f16_to_f32(h.w), v1);
            }
            if (enable_dither) {
                float d0 = ss_bayer8x8(ocx0,     ocy);
                float d1 = ss_bayer8x8(ocx0 + 1, ocy);
                u0 += d0; v0 += d0;
                u1 += d1; v1 += d1;
            }
            unsigned int bu0 = ss_f2u8_255(u0), bv0 = ss_f2u8_255(v0);
            unsigned int bu1 = ss_f2u8_255(u1), bv1 = ss_f2u8_255(v1);
            if (out_fmt == SILO_SCALE_FMT_NV12) {
                unsigned int packed = bu0 | (bv0 << 8) | (bu1 << 16) | (bv1 << 24);
                *(unsigned int *)(dst_u + (size_t)ocy * dst_u_stride + (ocx0 << 1)) = packed;
            } else {
                dst_u[(size_t)ocy * dst_u_stride + ocx0]     = (unsigned char)bu0;
                dst_u[(size_t)ocy * dst_u_stride + ocx0 + 1] = (unsigned char)bu1;
                dst_v[(size_t)ocy * dst_v_stride + ocx0]     = (unsigned char)bv0;
                dst_v[(size_t)ocy * dst_v_stride + ocx0 + 1] = (unsigned char)bv1;
            }
        } else {
            for (int c = 0; c < 2 && ocx0 + c < out_cw; c++) {
                int ocx = ocx0 + c;
                float u = 0.0f, v = 0.0f;
                for (int k = 0; k < sp.y; k++) {
                    float w = vuv_weights[sp.x + k];
                    int sy = ss_clamp_i(sp.z + k, 0, in_ch - 1);
                    ushort2 h = src_huv[(size_t)sy * out_cw + ocx];
                    u = ss_fmaf(w, ss_f16_to_f32(h.x), u);
                    v = ss_fmaf(w, ss_f16_to_f32(h.y), v);
                }
                if (enable_dither) {
                    float d = ss_bayer8x8(ocx, ocy);
                    u += d; v += d;
                }
                unsigned char bu = (unsigned char)ss_f2u8_255(u);
                unsigned char bv = (unsigned char)ss_f2u8_255(v);
                if (out_fmt == SILO_SCALE_FMT_NV12) {
                    dst_u[(size_t)ocy * dst_u_stride + (ocx << 1)]     = bu;
                    dst_u[(size_t)ocy * dst_u_stride + (ocx << 1) + 1] = bv;
                } else {
                    dst_u[(size_t)ocy * dst_u_stride + ocx] = bu;
                    dst_v[(size_t)ocy * dst_v_stride + ocx] = bv;
                }
            }
        }
    }
}

/* ============================================================================
 * KERNEL 3: Ultra-fast 1-Launch 1:1 P010 -> NV12 Dither (4x2 block / thread)
 * Coalesced ushort4 reads + 8x8 Bayer dither + coalesced uint32 stores!
 * ============================================================================ */

extern "C" __global__ void silo_scale_1to1_p010_nv12_4x2(
    const unsigned char * __restrict__ src_y,
    const unsigned char * __restrict__ src_uv,
    unsigned char * __restrict__ dst_y,
    unsigned char * __restrict__ dst_uv,
    int src_y_stride, int src_uv_stride,
    int dst_y_stride, int dst_uv_stride,
    int width, int height,
    int enable_dither)
{
    int x4 = blockIdx.x * blockDim.x + threadIdx.x;
    int y2 = blockIdx.y * blockDim.y + threadIdx.y;
    int x  = x4 << 2;
    int y  = y2 << 1;
    if (x >= width || y >= height)
        return;

    if (x + 3 < width && y + 1 < height &&
        (((size_t)src_y & 7) == 0) && ((src_y_stride & 7) == 0) &&
        (((size_t)src_uv & 7) == 0) && ((src_uv_stride & 7) == 0) &&
        (((size_t)dst_y & 3) == 0) && ((dst_y_stride & 3) == 0) &&
        (((size_t)dst_uv & 3) == 0) && ((dst_uv_stride & 3) == 0)) {
        const ushort4 ly0 = *(const ushort4 *)(src_y + (size_t)y       * src_y_stride + (x << 1));
        const ushort4 ly1 = *(const ushort4 *)(src_y + (size_t)(y + 1) * src_y_stride + (x << 1));
        const ushort4 cuv = *(const ushort4 *)(src_uv + (size_t)y2     * src_uv_stride + (x4 << 3));

        float y00 = (float)(ly0.x >> 6) * 0.25f;
        float y10 = (float)(ly0.y >> 6) * 0.25f;
        float y20 = (float)(ly0.z >> 6) * 0.25f;
        float y30 = (float)(ly0.w >> 6) * 0.25f;

        float y01 = (float)(ly1.x >> 6) * 0.25f;
        float y11 = (float)(ly1.y >> 6) * 0.25f;
        float y21 = (float)(ly1.z >> 6) * 0.25f;
        float y31 = (float)(ly1.w >> 6) * 0.25f;

        float u0 = (float)(cuv.x >> 6) * 0.25f;
        float v0 = (float)(cuv.y >> 6) * 0.25f;
        float u1 = (float)(cuv.z >> 6) * 0.25f;
        float v1 = (float)(cuv.w >> 6) * 0.25f;

        if (enable_dither) {
            y00 += ss_bayer8x8(x,     y);
            y10 += ss_bayer8x8(x + 1, y);
            y20 += ss_bayer8x8(x + 2, y);
            y30 += ss_bayer8x8(x + 3, y);
            y01 += ss_bayer8x8(x,     y + 1);
            y11 += ss_bayer8x8(x + 1, y + 1);
            y21 += ss_bayer8x8(x + 2, y + 1);
            y31 += ss_bayer8x8(x + 3, y + 1);
            float d0 = ss_bayer8x8(x4 << 1,       y2);
            float d1 = ss_bayer8x8((x4 << 1) + 1, y2);
            u0 += d0; v0 += d0;
            u1 += d1; v1 += d1;
        }

        unsigned int py0 = ss_f2u8_255(y00) | (ss_f2u8_255(y10) << 8)
                         | (ss_f2u8_255(y20) << 16) | (ss_f2u8_255(y30) << 24);
        unsigned int py1 = ss_f2u8_255(y01) | (ss_f2u8_255(y11) << 8)
                         | (ss_f2u8_255(y21) << 16) | (ss_f2u8_255(y31) << 24);
        unsigned int puv = ss_f2u8_255(u0)  | (ss_f2u8_255(v0)  << 8)
                         | (ss_f2u8_255(u1) << 16)  | (ss_f2u8_255(v1) << 24);

        *(unsigned int *)(dst_y  + (size_t)y       * dst_y_stride  + x) = py0;
        *(unsigned int *)(dst_y  + (size_t)(y + 1) * dst_y_stride  + x) = py1;
        *(unsigned int *)(dst_uv + (size_t)y2      * dst_uv_stride + x) = puv;
        return;
    }

    for (int dy = 0; dy < 2 && y + dy < height; dy++) {
        const unsigned short *ry = (const unsigned short *)(src_y + (size_t)(y + dy) * src_y_stride);
        unsigned char *oy = dst_y + (size_t)(y + dy) * dst_y_stride;
        for (int dx = 0; dx < 4 && x + dx < width; dx++) {
            float v = (float)(ry[x + dx] >> 6) * 0.25f;
            if (enable_dither) v += ss_bayer8x8(x + dx, y + dy);
            oy[x + dx] = (unsigned char)ss_f2u8_255(v);
        }
    }
    int cw = (width + 1) >> 1;
    const ushort2 *ruv = (const ushort2 *)(src_uv + (size_t)y2 * src_uv_stride);
    unsigned char *ouv = dst_uv + (size_t)y2 * dst_uv_stride;
    for (int dc = 0; dc < 2 && (x4 << 1) + dc < cw; dc++) {
        int cx = (x4 << 1) + dc;
        ushort2 c = ruv[cx];
        float u = (float)(c.x >> 6) * 0.25f;
        float v = (float)(c.y >> 6) * 0.25f;
        if (enable_dither) {
            float d = ss_bayer8x8(cx, y2);
            u += d; v += d;
        }
        ouv[cx << 1]       = (unsigned char)ss_f2u8_255(u);
        ouv[(cx << 1) + 1] = (unsigned char)ss_f2u8_255(v);
    }
}

/* ============================================================================
 * KERNEL 4: Generic 1-Launch 1:1 Format Converter (NV12/YUV420P/P010/P016 -> NV12/YUV420P)
 * ============================================================================ */

static __inline__ __device__ float read_y_8bit_scale(const unsigned char *src_y, int stride, int x, int y, int in_fmt)
{
    if (in_fmt == SILO_SCALE_FMT_P010)
        return (float)(((const unsigned short *)(src_y + (size_t)y * stride))[x] >> 6) * 0.25f;
    if (in_fmt == SILO_SCALE_FMT_P016)
        return (float)(((const unsigned short *)(src_y + (size_t)y * stride))[x]) * (1.0f / 256.0f);
    return (float)src_y[(size_t)y * stride + x];
}

static __inline__ __device__ float2 read_uv_8bit_scale(const unsigned char *src_u, const unsigned char *src_v,
                                                       int su, int sv, int cx, int cy, int in_fmt)
{
    if (in_fmt == SILO_SCALE_FMT_P010) {
        ushort2 c = ((const ushort2 *)(src_u + (size_t)cy * su))[cx];
        return make_float2((float)(c.x >> 6) * 0.25f, (float)(c.y >> 6) * 0.25f);
    }
    if (in_fmt == SILO_SCALE_FMT_P016) {
        ushort2 c = ((const ushort2 *)(src_u + (size_t)cy * su))[cx];
        return make_float2((float)c.x * (1.0f / 256.0f), (float)c.y * (1.0f / 256.0f));
    }
    if (in_fmt == SILO_SCALE_FMT_NV12) {
        uchar2 c = ((const uchar2 *)(src_u + (size_t)cy * su))[cx];
        return make_float2((float)c.x, (float)c.y);
    }
    return make_float2((float)src_u[(size_t)cy * su + cx], (float)src_v[(size_t)cy * sv + cx]);
}

extern "C" __global__ void silo_scale_1to1_generic_2x2(
    const unsigned char * __restrict__ src_y,
    const unsigned char * __restrict__ src_u,
    const unsigned char * __restrict__ src_v,
    unsigned char * __restrict__ dst_y,
    unsigned char * __restrict__ dst_u,
    unsigned char * __restrict__ dst_v,
    int src_y_stride, int src_u_stride, int src_v_stride,
    int dst_y_stride, int dst_u_stride, int dst_v_stride,
    int width, int height,
    int in_fmt, int out_fmt, int enable_dither)
{
    int cx = blockIdx.x * blockDim.x + threadIdx.x;
    int cy = blockIdx.y * blockDim.y + threadIdx.y;
    int x = cx << 1;
    int y = cy << 1;
    if (x >= width || y >= height)
        return;

    for (int dy = 0; dy < 2 && y + dy < height; dy++) {
        for (int dx = 0; dx < 2 && x + dx < width; dx++) {
            float v = read_y_8bit_scale(src_y, src_y_stride, x + dx, y + dy, in_fmt);
            if (enable_dither) v += ss_bayer8x8(x + dx, y + dy);
            dst_y[(size_t)(y + dy) * dst_y_stride + x + dx] = (unsigned char)ss_f2u8_255(v);
        }
    }

    float2 uv = read_uv_8bit_scale(src_u, src_v, src_u_stride, src_v_stride, cx, cy, in_fmt);
    if (enable_dither) {
        float d = ss_bayer8x8(cx, cy);
        uv.x += d; uv.y += d;
    }
    unsigned char bu = (unsigned char)ss_f2u8_255(uv.x);
    unsigned char bv = (unsigned char)ss_f2u8_255(uv.y);
    if (out_fmt == SILO_SCALE_FMT_NV12) {
        dst_u[(size_t)cy * dst_u_stride + (cx << 1)]     = bu;
        dst_u[(size_t)cy * dst_u_stride + (cx << 1) + 1] = bv;
    } else {
        dst_u[(size_t)cy * dst_u_stride + cx] = bu;
        dst_v[(size_t)cy * dst_v_stride + cx] = bv;
    }
}

/* ============================================================================
 * KERNEL 5: Fast 1-Launch Bilinear / 2x2-Area Scaler (4x2 output/thread)
 * ============================================================================ */

static __inline__ __device__ float sample_y_bilerp(const unsigned char *src_y, int stride,
                                                   int in_w, int in_h, float sx, float sy, int in_fmt)
{
    sx = ss_clampf(sx, 0.0f, (float)(in_w - 1));
    sy = ss_clampf(sy, 0.0f, (float)(in_h - 1));
    int x0 = (int)floorf(sx), y0 = (int)floorf(sy);
    int x1 = (x0 + 1 < in_w) ? (x0 + 1) : x0;
    int y1 = (y0 + 1 < in_h) ? (y0 + 1) : y0;
    float fx = sx - (float)x0, fy = sy - (float)y0;
    float s00 = read_y_8bit_scale(src_y, stride, x0, y0, in_fmt);
    float s10 = read_y_8bit_scale(src_y, stride, x1, y0, in_fmt);
    float s01 = read_y_8bit_scale(src_y, stride, x0, y1, in_fmt);
    float s11 = read_y_8bit_scale(src_y, stride, x1, y1, in_fmt);
    return ss_mixf(ss_mixf(s00, s10, fx), ss_mixf(s01, s11, fx), fy);
}

static __inline__ __device__ float2 sample_uv_bilerp(const unsigned char *src_u, const unsigned char *src_v,
                                                     int su, int sv, int cw, int ch,
                                                     float csx, float csy, int in_fmt)
{
    csx = ss_clampf(csx, 0.0f, (float)(cw - 1));
    csy = ss_clampf(csy, 0.0f, (float)(ch - 1));
    int x0 = (int)floorf(csx), y0 = (int)floorf(csy);
    int x1 = (x0 + 1 < cw) ? (x0 + 1) : x0;
    int y1 = (y0 + 1 < ch) ? (y0 + 1) : y0;
    float fx = csx - (float)x0, fy = csy - (float)y0;
    float2 c00 = read_uv_8bit_scale(src_u, src_v, su, sv, x0, y0, in_fmt);
    float2 c10 = read_uv_8bit_scale(src_u, src_v, su, sv, x1, y0, in_fmt);
    float2 c01 = read_uv_8bit_scale(src_u, src_v, su, sv, x0, y1, in_fmt);
    float2 c11 = read_uv_8bit_scale(src_u, src_v, su, sv, x1, y1, in_fmt);
    return make_float2(
        ss_mixf(ss_mixf(c00.x, c10.x, fx), ss_mixf(c01.x, c11.x, fx), fy),
        ss_mixf(ss_mixf(c00.y, c10.y, fx), ss_mixf(c01.y, c11.y, fx), fy));
}

extern "C" __global__ void silo_scale_bilinear_2x2(
    const unsigned char * __restrict__ src_y,
    const unsigned char * __restrict__ src_u,
    const unsigned char * __restrict__ src_v,
    unsigned char * __restrict__ dst_y,
    unsigned char * __restrict__ dst_u,
    unsigned char * __restrict__ dst_v,
    int src_y_stride, int src_u_stride, int src_v_stride,
    int dst_y_stride, int dst_u_stride, int dst_v_stride,
    int in_w, int in_h, int out_w, int out_h,
    int in_fmt, int out_fmt, int enable_dither,
    float chroma_shift_x, float chroma_shift_y)
{
    int ocx = blockIdx.x * blockDim.x + threadIdx.x;
    int ocy = blockIdx.y * blockDim.y + threadIdx.y;
    int ox = ocx << 1;
    int oy = ocy << 1;
    if (ox >= out_w || oy >= out_h)
        return;

    float scale_x = (float)in_w / (float)out_w;
    float scale_y = (float)in_h / (float)out_h;
    int in_cw = (in_w + 1) >> 1;
    int in_ch = (in_h + 1) >> 1;
    int out_cw = out_w >> 1;
    int out_ch = out_h >> 1;

    float dx = (scale_x > 1.5f) ? (0.25f * scale_x) : 0.0f;
    float dy = (scale_y > 1.5f) ? (0.25f * scale_y) : 0.0f;

    for (int j = 0; j < 2 && oy + j < out_h; j++) {
        float sy = ((float)(oy + j) + 0.5f) * scale_y - 0.5f;
        for (int i = 0; i < 2 && ox + i < out_w; i++) {
            float sx = ((float)(ox + i) + 0.5f) * scale_x - 0.5f;
            float v;
            if (dx > 0.0f || dy > 0.0f) {
                v = 0.25f * (sample_y_bilerp(src_y, src_y_stride, in_w, in_h, sx - dx, sy - dy, in_fmt) +
                             sample_y_bilerp(src_y, src_y_stride, in_w, in_h, sx + dx, sy - dy, in_fmt) +
                             sample_y_bilerp(src_y, src_y_stride, in_w, in_h, sx - dx, sy + dy, in_fmt) +
                             sample_y_bilerp(src_y, src_y_stride, in_w, in_h, sx + dx, sy + dy, in_fmt));
            } else {
                v = sample_y_bilerp(src_y, src_y_stride, in_w, in_h, sx, sy, in_fmt);
            }
            if (enable_dither) v += ss_bayer8x8(ox + i, oy + j);
            dst_y[(size_t)(oy + j) * dst_y_stride + ox + i] = (unsigned char)ss_f2u8_255(v);
        }
    }

    float cscale_x = (float)in_cw / (float)out_cw;
    float cscale_y = (float)in_ch / (float)out_ch;
    float csx = ((float)ocx + 0.5f) * cscale_x - 0.5f + chroma_shift_x;
    float csy = ((float)ocy + 0.5f) * cscale_y - 0.5f + chroma_shift_y;
    float2 uv = sample_uv_bilerp(src_u, src_v, src_u_stride, src_v_stride, in_cw, in_ch, csx, csy, in_fmt);
    if (enable_dither) {
        float d = ss_bayer8x8(ocx, ocy);
        uv.x += d; uv.y += d;
    }
    unsigned char bu = (unsigned char)ss_f2u8_255(uv.x);
    unsigned char bv = (unsigned char)ss_f2u8_255(uv.y);
    if (out_fmt == SILO_SCALE_FMT_NV12) {
        dst_u[(size_t)ocy * dst_u_stride + (ocx << 1)]     = bu;
        dst_u[(size_t)ocy * dst_u_stride + (ocx << 1) + 1] = bv;
    } else {
        dst_u[(size_t)ocy * dst_u_stride + ocx] = bu;
        dst_v[(size_t)ocy * dst_v_stride + ocx] = bv;
    }
}
