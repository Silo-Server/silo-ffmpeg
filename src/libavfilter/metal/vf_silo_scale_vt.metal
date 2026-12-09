/*
 * Silo zero-copy VideoToolbox (IOSurface) Apple Silicon Metal SDR scaler.
 *
 * Implements high-quality separable 2-pass polyphase resampling (Lanczos3,
 * Lanczos2, Spline36, Catmull-Rom, Mitchell-Netravali, Bicubic, Bilinear)
 * directly on VideoToolbox NV12 / P010 IOSurfaces via CVMetalTextureCache,
 * with exact MPEG-2/H.264/HEVC chroma siting, optional anti-ringing, and
 * 8x8 Bayer ordered dithering for banding-free 10-bit -> 8-bit conversion.
 *
 * Copyright (c) 2026 Silo Contributors
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#include <metal_stdlib>
#include <metal_texture>

using namespace metal;

struct SiloAxisRow {
    int   start;
    uint  count;
    int   near0;
    int   near1;
};

struct SiloScalePassParams {
    uint  out_w;
    uint  out_h;
    uint  stride;       /* float weights stride per output coordinate */
    float antiring;     /* 0.0 = disabled, 0..1 = anti-ringing blend strength */
    float dither_scale; /* 0.0 = disabled, 1/255.0 for 8-bit NV12 output */
    float out_scale;    /* 1.0 for NV12, 65280/65535 for P010 output (legal 4x shift) */
    uint  is_p010_out;  /* 1 for P010 R16Unorm/RG16Unorm output, 0 for 8-bit NV12 */
    uint  src_y_off;    /* source row offset for H-pass active crop rectangle */
};

struct SiloCopyParams {
    uint  w;
    uint  h;
    float scale;        /* in_bit_scale * out_bit_scale */
    float dither_scale;
    uint  is_p010_out;  /* 1 for P010 R16Unorm/RG16Unorm output, 0 for 8-bit NV12 */
};

static inline float quantize_p010(float v)
{
    float v10 = clamp(rint(v * (65535.0f / 64.0f)), 0.0f, 1023.0f);
    return (v10 * 64.0f) / 65535.0f;
}

/* 8x8 Bayer ordered dithering matrix in [-0.5, +0.5) */
constant float k_bayer8x8[64] = {
     0.0f/64.0f - 0.5f, 32.0f/64.0f - 0.5f,  8.0f/64.0f - 0.5f, 40.0f/64.0f - 0.5f,
     2.0f/64.0f - 0.5f, 34.0f/64.0f - 0.5f, 10.0f/64.0f - 0.5f, 42.0f/64.0f - 0.5f,
    48.0f/64.0f - 0.5f, 16.0f/64.0f - 0.5f, 56.0f/64.0f - 0.5f, 24.0f/64.0f - 0.5f,
    50.0f/64.0f - 0.5f, 18.0f/64.0f - 0.5f, 58.0f/64.0f - 0.5f, 26.0f/64.0f - 0.5f,
    12.0f/64.0f - 0.5f, 44.0f/64.0f - 0.5f,  4.0f/64.0f - 0.5f, 36.0f/64.0f - 0.5f,
    14.0f/64.0f - 0.5f, 46.0f/64.0f - 0.5f,  6.0f/64.0f - 0.5f, 38.0f/64.0f - 0.5f,
    60.0f/64.0f - 0.5f, 28.0f/64.0f - 0.5f, 52.0f/64.0f - 0.5f, 20.0f/64.0f - 0.5f,
    62.0f/64.0f - 0.5f, 30.0f/64.0f - 0.5f, 54.0f/64.0f - 0.5f, 22.0f/64.0f - 0.5f,
     3.0f/64.0f - 0.5f, 35.0f/64.0f - 0.5f, 11.0f/64.0f - 0.5f, 43.0f/64.0f - 0.5f,
     1.0f/64.0f - 0.5f, 33.0f/64.0f - 0.5f,  9.0f/64.0f - 0.5f, 41.0f/64.0f - 0.5f,
    51.0f/64.0f - 0.5f, 19.0f/64.0f - 0.5f, 59.0f/64.0f - 0.5f, 27.0f/64.0f - 0.5f,
    49.0f/64.0f - 0.5f, 17.0f/64.0f - 0.5f, 57.0f/64.0f - 0.5f, 25.0f/64.0f - 0.5f,
    15.0f/64.0f - 0.5f, 47.0f/64.0f - 0.5f,  7.0f/64.0f - 0.5f, 39.0f/64.0f - 0.5f,
    13.0f/64.0f - 0.5f, 45.0f/64.0f - 0.5f,  5.0f/64.0f - 0.5f, 37.0f/64.0f - 0.5f,
    63.0f/64.0f - 0.5f, 31.0f/64.0f - 0.5f, 55.0f/64.0f - 0.5f, 23.0f/64.0f - 0.5f,
    61.0f/64.0f - 0.5f, 29.0f/64.0f - 0.5f, 53.0f/64.0f - 0.5f, 21.0f/64.0f - 0.5f,
};

static inline float bayer_val(uint x, uint y)
{
    return k_bayer8x8[((y & 7u) << 3) | (x & 7u)];
}

/*
 * Pass 1A: Horizontal luma resampling (in_y -> tmp_y R16Float).
 * Grid: (out_w, in_h)
 */
kernel void silo_scale_h_y(texture2d<float, access::read>  in_y    [[texture(0)]],
                           texture2d<float, access::write> tmp_y   [[texture(1)]],
                           constant SiloAxisRow *rows              [[buffer(0)]],
                           constant float *weights                 [[buffer(1)]],
                           constant SiloScalePassParams &p         [[buffer(2)]],
                           uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.out_w || gid.y >= p.out_h)
        return;

    SiloAxisRow row = rows[gid.x];
    constant float *w = weights + gid.x * p.stride;
    int sx = row.start;
    uint n = row.count;

    uint sy = gid.y + p.src_y_off;
    float acc = 0.0f;
    for (uint k = 0; k < n; k++) {
        float s = in_y.read(uint2(uint(sx + int(k)), sy)).x;
        acc = fma(s, w[k], acc);
    }

    if (p.antiring > 0.0f) {
        float n0 = in_y.read(uint2(uint(row.near0), sy)).x * p.out_scale;
        float n1 = in_y.read(uint2(uint(row.near1), sy)).x * p.out_scale;
        float lo = min(n0, n1);
        float hi = max(n0, n1);
        acc = mix(acc, clamp(acc, lo, hi), p.antiring);
    }

    tmp_y.write(float4(acc, 0.0f, 0.0f, 1.0f), gid);
}

/*
 * Pass 2A: Vertical luma resampling (tmp_y -> out_y R8Unorm/R16Unorm).
 * Grid: (out_w, out_h)
 */
kernel void silo_scale_v_y(texture2d<float, access::read>  tmp_y   [[texture(0)]],
                           texture2d<float, access::write> out_y   [[texture(1)]],
                           constant SiloAxisRow *rows              [[buffer(0)]],
                           constant float *weights                 [[buffer(1)]],
                           constant SiloScalePassParams &p         [[buffer(2)]],
                           uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.out_w || gid.y >= p.out_h)
        return;

    SiloAxisRow row = rows[gid.y];
    constant float *w = weights + gid.y * p.stride;
    int sy = row.start;
    uint n = row.count;

    float acc = 0.0f;
    for (uint k = 0; k < n; k++) {
        float s = tmp_y.read(uint2(gid.x, uint(sy + int(k)))).x;
        acc = fma(s, w[k], acc);
    }

    if (p.antiring > 0.0f) {
        float n0 = tmp_y.read(uint2(gid.x, uint(row.near0))).x * p.out_scale;
        float n1 = tmp_y.read(uint2(gid.x, uint(row.near1))).x * p.out_scale;
        float lo = min(n0, n1);
        float hi = max(n0, n1);
        acc = mix(acc, clamp(acc, lo, hi), p.antiring);
    }

    if (p.dither_scale > 0.0f) {
        acc += bayer_val(gid.x, gid.y) * p.dither_scale;
    }

    float oy = p.is_p010_out ? quantize_p010(acc) : saturate(acc);
    out_y.write(float4(oy, 0.0f, 0.0f, 1.0f), gid);
}

/*
 * Pass 1B: Horizontal chroma resampling (in_uv -> tmp_uv RG16Float/RG32Float).
 * Grid: (out_cw, in_ch)
 */
kernel void silo_scale_h_uv(texture2d<float, access::read>  in_uv   [[texture(0)]],
                            texture2d<float, access::write> tmp_uv  [[texture(1)]],
                            constant SiloAxisRow *rows              [[buffer(0)]],
                            constant float *weights                 [[buffer(1)]],
                            constant SiloScalePassParams &p         [[buffer(2)]],
                            uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.out_w || gid.y >= p.out_h)
        return;

    SiloAxisRow row = rows[gid.x];
    constant float *w = weights + gid.x * p.stride;
    int sx = row.start;
    uint n = row.count;

    uint sy = gid.y + p.src_y_off;
    float2 acc = float2(0.0f);
    for (uint k = 0; k < n; k++) {
        float2 s = in_uv.read(uint2(uint(sx + int(k)), sy)).xy;
        acc = fma(s, float2(w[k]), acc);
    }

    if (p.antiring > 0.0f) {
        float2 n0 = in_uv.read(uint2(uint(row.near0), sy)).xy * p.out_scale;
        float2 n1 = in_uv.read(uint2(uint(row.near1), sy)).xy * p.out_scale;
        float2 lo = min(n0, n1);
        float2 hi = max(n0, n1);
        acc = mix(acc, clamp(acc, lo, hi), p.antiring);
    }

    tmp_uv.write(float4(acc.x, acc.y, 0.0f, 1.0f), gid);
}

/*
 * Pass 2B: Vertical chroma resampling (tmp_uv -> out_uv RG8Unorm/RG16Unorm).
 * Grid: (out_cw, out_ch)
 */
kernel void silo_scale_v_uv(texture2d<float, access::read>  tmp_uv  [[texture(0)]],
                            texture2d<float, access::write> out_uv  [[texture(1)]],
                            constant SiloAxisRow *rows              [[buffer(0)]],
                            constant float *weights                 [[buffer(1)]],
                            constant SiloScalePassParams &p         [[buffer(2)]],
                            uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.out_w || gid.y >= p.out_h)
        return;

    SiloAxisRow row = rows[gid.y];
    constant float *w = weights + gid.y * p.stride;
    int sy = row.start;
    uint n = row.count;

    float2 acc = float2(0.0f);
    for (uint k = 0; k < n; k++) {
        float2 s = tmp_uv.read(uint2(gid.x, uint(sy + int(k)))).xy;
        acc = fma(s, float2(w[k]), acc);
    }

    if (p.antiring > 0.0f) {
        float2 n0 = tmp_uv.read(uint2(gid.x, uint(row.near0))).xy * p.out_scale;
        float2 n1 = tmp_uv.read(uint2(gid.x, uint(row.near1))).xy * p.out_scale;
        float2 lo = min(n0, n1);
        float2 hi = max(n0, n1);
        acc = mix(acc, clamp(acc, lo, hi), p.antiring);
    }

    if (p.dither_scale > 0.0f) {
        float d = bayer_val(gid.x, gid.y) * p.dither_scale;
        acc += float2(d, d);
    }

    float2 o = p.is_p010_out ? float2(quantize_p010(acc.x), quantize_p010(acc.y)) : saturate(acc);
    out_uv.write(float4(o.x, o.y, 0.0f, 1.0f), gid);
}

/*
 * Single-pass 1:1 format convert (e.g. P010 <-> NV12) without scaling.
 * Grid: (w / 2, h / 2)
 */
kernel void silo_scale_convert_1to1(texture2d<float, access::read>  in_y   [[texture(0)]],
                                    texture2d<float, access::read>  in_uv  [[texture(1)]],
                                    texture2d<float, access::write> out_y  [[texture(2)]],
                                    texture2d<float, access::write> out_uv [[texture(3)]],
                                    constant SiloCopyParams &p             [[buffer(0)]],
                                    uint2 gid [[thread_position_in_grid]])
{
    uint cw = p.w >> 1;
    uint ch = p.h >> 1;
    if (gid.x >= cw || gid.y >= ch)
        return;

    uint x = gid.x << 1;
    uint y = gid.y << 1;

    float y00 = in_y.read(uint2(x,     y    )).x * p.scale;
    float y10 = in_y.read(uint2(x + 1, y    )).x * p.scale;
    float y01 = in_y.read(uint2(x,     y + 1)).x * p.scale;
    float y11 = in_y.read(uint2(x + 1, y + 1)).x * p.scale;
    float2 uv = in_uv.read(gid).xy * p.scale;

    if (p.dither_scale > 0.0f) {
        y00 += bayer_val(x,     y    ) * p.dither_scale;
        y10 += bayer_val(x + 1, y    ) * p.dither_scale;
        y01 += bayer_val(x,     y + 1) * p.dither_scale;
        y11 += bayer_val(x + 1, y + 1) * p.dither_scale;
        float dc = bayer_val(gid.x, gid.y) * p.dither_scale;
        uv += float2(dc, dc);
    }

    if (p.is_p010_out) {
        y00 = quantize_p010(y00);
        y10 = quantize_p010(y10);
        y01 = quantize_p010(y01);
        y11 = quantize_p010(y11);
        uv  = float2(quantize_p010(uv.x), quantize_p010(uv.y));
    } else {
        y00 = saturate(y00);
        y10 = saturate(y10);
        y01 = saturate(y01);
        y11 = saturate(y11);
        uv  = saturate(uv);
    }

    out_y.write(float4(y00, 0.0f, 0.0f, 1.0f), uint2(x,     y    ));
    out_y.write(float4(y10, 0.0f, 0.0f, 1.0f), uint2(x + 1, y    ));
    out_y.write(float4(y01, 0.0f, 0.0f, 1.0f), uint2(x,     y + 1));
    out_y.write(float4(y11, 0.0f, 0.0f, 1.0f), uint2(x + 1, y + 1));
    out_uv.write(float4(uv.x, uv.y, 0.0f, 1.0f), gid);
}
