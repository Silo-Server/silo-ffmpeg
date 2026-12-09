/*
 * Silo high-speed pure-SDR OpenCL scaling & 10-bit->8-bit dither kernels.
 *
 * Portable across OpenCL 1.2 / 2.0 / 3.0 (Intel Arc NEO, UHD/Iris Xe, AMD, NVIDIA):
 *   - Hardware-bilinear tap-pair folding cuts texture fetches in half for
 *     anti-aliased separable Lanczos-3, Mitchell-Netravali, Catmull-Rom,
 *     Spline36, and Bicubic scaling.
 *   - Uses CLK_NORMALIZED_COORDS_FALSE with strictly clamped active-region
 *     coordinates so 16px-padded hardware decoder surfaces (e.g. VAAPI H.264
 *     1920x1088 backing texture with 1920x1080 active frame, UV 960x544 vs 540)
 *     NEVER drift or bleed padding rows/columns into active output pixels.
 *   - 4-rows/thread H-pass into 2D-tiled CL_HALF_FLOAT intermediates +
 *     4-cols/thread V-pass directly into NV12/YUV420P with 8x8 Bayer dither.
 *   - Exact 4:2:0 chroma siting preservation (AVCHROMA_LOC_LEFT/CENTER/TOPLEFT)
 *     and exact P010->NV12 limited-range norm scaling (65535 / 65280).
 *
 * Copyright (c) 2026 Silo Contributors
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

__constant sampler_t linear_sampler =
    CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;

__constant sampler_t nearest_sampler =
    CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_NEAREST;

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

static inline float bayer_dither(int x, int y)
{
    int b = (int)k_bayer8x8[((y & 7) << 3) | (x & 7)];
    return ((float)b * (1.0f / 64.0f) - (31.5f / 64.0f)) * (1.0f / 255.0f);
}

/* ---- 4-rows-per-thread Horizontal Separable Bilinear-Pair Pass ---- */
/* taps[k].x holds unnormalized src x center strictly inside [crop_x+0.5, crop_x+in_w-0.5] */

__kernel void silo_scale_h_y_cl(
    __read_only  image2d_t src_y,
    __write_only image2d_t dst_hy,
    __global const int2   *spans,
    __global const float2 *taps,
    int crop_y, int in_h, int out_w)
{
    int ox = (int)get_global_id(0);
    int y0 = (int)get_global_id(1) * 4;
    if (ox >= out_w || y0 >= in_h)
        return;

    int2 sp = spans[ox];
    int y1 = min(y0 + 1, in_h - 1);
    int y2 = min(y0 + 2, in_h - 1);
    int y3 = min(y0 + 3, in_h - 1);
    float v0 = (float)(crop_y + y0) + 0.5f;
    float v1 = (float)(crop_y + y1) + 0.5f;
    float v2 = (float)(crop_y + y2) + 0.5f;
    float v3 = (float)(crop_y + y3) + 0.5f;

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
    if (y0 + 1 < in_h) write_imagef(dst_hy, (int2)(ox, y0 + 1), (float4)(sum.y, 0.0f, 0.0f, 1.0f));
    if (y0 + 2 < in_h) write_imagef(dst_hy, (int2)(ox, y0 + 2), (float4)(sum.z, 0.0f, 0.0f, 1.0f));
    if (y0 + 3 < in_h) write_imagef(dst_hy, (int2)(ox, y0 + 3), (float4)(sum.w, 0.0f, 0.0f, 1.0f));
}

__kernel void silo_scale_h_uv_sp_cl(
    __read_only  image2d_t src_uv,
    __write_only image2d_t dst_huv,
    __global const int2   *spans,
    __global const float2 *taps,
    int crop_cy, int in_ch, int out_cw)
{
    int ocx = (int)get_global_id(0);
    int cy0 = (int)get_global_id(1) * 4;
    if (ocx >= out_cw || cy0 >= in_ch)
        return;

    int2 sp = spans[ocx];
    int cy1 = min(cy0 + 1, in_ch - 1);
    int cy2 = min(cy0 + 2, in_ch - 1);
    int cy3 = min(cy0 + 3, in_ch - 1);
    float v0 = (float)(crop_cy + cy0) + 0.5f;
    float v1 = (float)(crop_cy + cy1) + 0.5f;
    float v2 = (float)(crop_cy + cy2) + 0.5f;
    float v3 = (float)(crop_cy + cy3) + 0.5f;

    float2 s0 = (float2)(0.0f, 0.0f), s1 = (float2)(0.0f, 0.0f);
    float2 s2 = (float2)(0.0f, 0.0f), s3 = (float2)(0.0f, 0.0f);
    for (int k = 0; k < sp.y; k++) {
        float2 t = taps[sp.x + k];
        float u = t.x;
        float2 wv = (float2)(t.y, t.y);
        s0 = fma(wv, read_imagef(src_uv, linear_sampler, (float2)(u, v0)).xy, s0);
        s1 = fma(wv, read_imagef(src_uv, linear_sampler, (float2)(u, v1)).xy, s1);
        s2 = fma(wv, read_imagef(src_uv, linear_sampler, (float2)(u, v2)).xy, s2);
        s3 = fma(wv, read_imagef(src_uv, linear_sampler, (float2)(u, v3)).xy, s3);
    }

    write_imagef(dst_huv, (int2)(ocx, cy0), (float4)(s0.x, s0.y, 0.0f, 1.0f));
    if (cy0 + 1 < in_ch) write_imagef(dst_huv, (int2)(ocx, cy0 + 1), (float4)(s1.x, s1.y, 0.0f, 1.0f));
    if (cy0 + 2 < in_ch) write_imagef(dst_huv, (int2)(ocx, cy0 + 2), (float4)(s2.x, s2.y, 0.0f, 1.0f));
    if (cy0 + 3 < in_ch) write_imagef(dst_huv, (int2)(ocx, cy0 + 3), (float4)(s3.x, s3.y, 0.0f, 1.0f));
}

__kernel void silo_scale_h_uv_p_cl(
    __read_only  image2d_t src_u,
    __read_only  image2d_t src_v,
    __write_only image2d_t dst_huv,
    __global const int2   *spans,
    __global const float2 *taps,
    int crop_cy, int in_ch, int out_cw)
{
    int ocx = (int)get_global_id(0);
    int cy0 = (int)get_global_id(1) * 4;
    if (ocx >= out_cw || cy0 >= in_ch)
        return;

    int2 sp = spans[ocx];
    int cy1 = min(cy0 + 1, in_ch - 1);
    int cy2 = min(cy0 + 2, in_ch - 1);
    int cy3 = min(cy0 + 3, in_ch - 1);
    float v0 = (float)(crop_cy + cy0) + 0.5f;
    float v1 = (float)(crop_cy + cy1) + 0.5f;
    float v2 = (float)(crop_cy + cy2) + 0.5f;
    float v3 = (float)(crop_cy + cy3) + 0.5f;

    float2 s0 = (float2)(0.0f, 0.0f), s1 = (float2)(0.0f, 0.0f);
    float2 s2 = (float2)(0.0f, 0.0f), s3 = (float2)(0.0f, 0.0f);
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

    write_imagef(dst_huv, (int2)(ocx, cy0), (float4)(s0.x, s0.y, 0.0f, 1.0f));
    if (cy0 + 1 < in_ch) write_imagef(dst_huv, (int2)(ocx, cy0 + 1), (float4)(s1.x, s1.y, 0.0f, 1.0f));
    if (cy0 + 2 < in_ch) write_imagef(dst_huv, (int2)(ocx, cy0 + 2), (float4)(s2.x, s2.y, 0.0f, 1.0f));
    if (cy0 + 3 < in_ch) write_imagef(dst_huv, (int2)(ocx, cy0 + 3), (float4)(s3.x, s3.y, 0.0f, 1.0f));
}

/* ---- 4-columns-per-thread Vertical Separable Bilinear-Pair Pass ---- */
/* vy_taps[k].x holds unnormalized intermediate row center in [0.5, in_h-0.5] */

__kernel void silo_scale_v_y_cl(
    __read_only  image2d_t src_hy,
    __write_only image2d_t dst_y,
    __global const int2   *vy_spans,
    __global const float2 *vy_taps,
    int out_w, int out_h, int do_dither)
{
    int ox0 = (int)get_global_id(0) * 4;
    int oy  = (int)get_global_id(1);
    if (ox0 >= out_w || oy >= out_h)
        return;

    float u0 = (float)ox0 + 0.5f;
    float u1 = (float)min(ox0 + 1, out_w - 1) + 0.5f;
    float u2 = (float)min(ox0 + 2, out_w - 1) + 0.5f;
    float u3 = (float)min(ox0 + 3, out_w - 1) + 0.5f;

    int2 sp = vy_spans[oy];
    float4 yv = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
    for (int k = 0; k < sp.y; k++) {
        float2 t = vy_taps[sp.x + k];
        float v = t.x;
        float w = t.y;
        yv.x = fma(w, read_imagef(src_hy, linear_sampler, (float2)(u0, v)).x, yv.x);
        yv.y = fma(w, read_imagef(src_hy, linear_sampler, (float2)(u1, v)).x, yv.y);
        yv.z = fma(w, read_imagef(src_hy, linear_sampler, (float2)(u2, v)).x, yv.z);
        yv.w = fma(w, read_imagef(src_hy, linear_sampler, (float2)(u3, v)).x, yv.w);
    }

    if (do_dither) {
        yv.x += bayer_dither(ox0,     oy);
        yv.y += bayer_dither(ox0 + 1, oy);
        yv.z += bayer_dither(ox0 + 2, oy);
        yv.w += bayer_dither(ox0 + 3, oy);
    }
    yv = clamp(yv, 0.0f, 1.0f);

    write_imagef(dst_y, (int2)(ox0, oy), (float4)(yv.x, 0.0f, 0.0f, 1.0f));
    if (ox0 + 1 < out_w) write_imagef(dst_y, (int2)(ox0 + 1, oy), (float4)(yv.y, 0.0f, 0.0f, 1.0f));
    if (ox0 + 2 < out_w) write_imagef(dst_y, (int2)(ox0 + 2, oy), (float4)(yv.z, 0.0f, 0.0f, 1.0f));
    if (ox0 + 3 < out_w) write_imagef(dst_y, (int2)(ox0 + 3, oy), (float4)(yv.w, 0.0f, 0.0f, 1.0f));
}

__kernel void silo_scale_v_uv_sp_cl(
    __read_only  image2d_t src_huv,
    __write_only image2d_t dst_uv,
    __global const int2   *vuv_spans,
    __global const float2 *vuv_taps,
    int out_cw, int out_ch, int do_dither)
{
    int ocx0 = (int)get_global_id(0) * 4;
    int ocy  = (int)get_global_id(1);
    if (ocx0 >= out_cw || ocy >= out_ch)
        return;

    float u0 = (float)ocx0 + 0.5f;
    float u1 = (float)min(ocx0 + 1, out_cw - 1) + 0.5f;
    float u2 = (float)min(ocx0 + 2, out_cw - 1) + 0.5f;
    float u3 = (float)min(ocx0 + 3, out_cw - 1) + 0.5f;

    int2 sp = vuv_spans[ocy];
    float2 c0 = (float2)(0.0f, 0.0f), c1 = (float2)(0.0f, 0.0f);
    float2 c2 = (float2)(0.0f, 0.0f), c3 = (float2)(0.0f, 0.0f);
    for (int k = 0; k < sp.y; k++) {
        float2 t = vuv_taps[sp.x + k];
        float v = t.x;
        float2 wv = (float2)(t.y, t.y);
        c0 = fma(wv, read_imagef(src_huv, linear_sampler, (float2)(u0, v)).xy, c0);
        c1 = fma(wv, read_imagef(src_huv, linear_sampler, (float2)(u1, v)).xy, c1);
        c2 = fma(wv, read_imagef(src_huv, linear_sampler, (float2)(u2, v)).xy, c2);
        c3 = fma(wv, read_imagef(src_huv, linear_sampler, (float2)(u3, v)).xy, c3);
    }

    if (do_dither) {
        float d0 = bayer_dither(ocx0,     ocy);
        float d1 = bayer_dither(ocx0 + 1, ocy);
        float d2 = bayer_dither(ocx0 + 2, ocy);
        float d3 = bayer_dither(ocx0 + 3, ocy);
        c0 += (float2)(d0, d0);
        c1 += (float2)(d1, d1);
        c2 += (float2)(d2, d2);
        c3 += (float2)(d3, d3);
    }
    c0 = clamp(c0, 0.0f, 1.0f);
    c1 = clamp(c1, 0.0f, 1.0f);
    c2 = clamp(c2, 0.0f, 1.0f);
    c3 = clamp(c3, 0.0f, 1.0f);

    write_imagef(dst_uv, (int2)(ocx0, ocy), (float4)(c0.x, c0.y, 0.0f, 1.0f));
    if (ocx0 + 1 < out_cw) write_imagef(dst_uv, (int2)(ocx0 + 1, ocy), (float4)(c1.x, c1.y, 0.0f, 1.0f));
    if (ocx0 + 2 < out_cw) write_imagef(dst_uv, (int2)(ocx0 + 2, ocy), (float4)(c2.x, c2.y, 0.0f, 1.0f));
    if (ocx0 + 3 < out_cw) write_imagef(dst_uv, (int2)(ocx0 + 3, ocy), (float4)(c3.x, c3.y, 0.0f, 1.0f));
}

__kernel void silo_scale_v_uv_p_cl(
    __read_only  image2d_t src_huv,
    __write_only image2d_t dst_u,
    __write_only image2d_t dst_v,
    __global const int2   *vuv_spans,
    __global const float2 *vuv_taps,
    int out_cw, int out_ch, int do_dither)
{
    int ocx0 = (int)get_global_id(0) * 4;
    int ocy  = (int)get_global_id(1);
    if (ocx0 >= out_cw || ocy >= out_ch)
        return;

    float u0 = (float)ocx0 + 0.5f;
    float u1 = (float)min(ocx0 + 1, out_cw - 1) + 0.5f;
    float u2 = (float)min(ocx0 + 2, out_cw - 1) + 0.5f;
    float u3 = (float)min(ocx0 + 3, out_cw - 1) + 0.5f;

    int2 sp = vuv_spans[ocy];
    float2 c0 = (float2)(0.0f, 0.0f), c1 = (float2)(0.0f, 0.0f);
    float2 c2 = (float2)(0.0f, 0.0f), c3 = (float2)(0.0f, 0.0f);
    for (int k = 0; k < sp.y; k++) {
        float2 t = vuv_taps[sp.x + k];
        float v = t.x;
        float2 wv = (float2)(t.y, t.y);
        c0 = fma(wv, read_imagef(src_huv, linear_sampler, (float2)(u0, v)).xy, c0);
        c1 = fma(wv, read_imagef(src_huv, linear_sampler, (float2)(u1, v)).xy, c1);
        c2 = fma(wv, read_imagef(src_huv, linear_sampler, (float2)(u2, v)).xy, c2);
        c3 = fma(wv, read_imagef(src_huv, linear_sampler, (float2)(u3, v)).xy, c3);
    }

    if (do_dither) {
        float d0 = bayer_dither(ocx0,     ocy);
        float d1 = bayer_dither(ocx0 + 1, ocy);
        float d2 = bayer_dither(ocx0 + 2, ocy);
        float d3 = bayer_dither(ocx0 + 3, ocy);
        c0 += (float2)(d0, d0);
        c1 += (float2)(d1, d1);
        c2 += (float2)(d2, d2);
        c3 += (float2)(d3, d3);
    }
    c0 = clamp(c0, 0.0f, 1.0f);
    c1 = clamp(c1, 0.0f, 1.0f);
    c2 = clamp(c2, 0.0f, 1.0f);
    c3 = clamp(c3, 0.0f, 1.0f);

    write_imagef(dst_u, (int2)(ocx0, ocy), (float4)(c0.x, 0.0f, 0.0f, 1.0f));
    write_imagef(dst_v, (int2)(ocx0, ocy), (float4)(c0.y, 0.0f, 0.0f, 1.0f));
    if (ocx0 + 1 < out_cw) {
        write_imagef(dst_u, (int2)(ocx0 + 1, ocy), (float4)(c1.x, 0.0f, 0.0f, 1.0f));
        write_imagef(dst_v, (int2)(ocx0 + 1, ocy), (float4)(c1.y, 0.0f, 0.0f, 1.0f));
    }
    if (ocx0 + 2 < out_cw) {
        write_imagef(dst_u, (int2)(ocx0 + 2, ocy), (float4)(c2.x, 0.0f, 0.0f, 1.0f));
        write_imagef(dst_v, (int2)(ocx0 + 2, ocy), (float4)(c2.y, 0.0f, 0.0f, 1.0f));
    }
    if (ocx0 + 3 < out_cw) {
        write_imagef(dst_u, (int2)(ocx0 + 3, ocy), (float4)(c3.x, 0.0f, 0.0f, 1.0f));
        write_imagef(dst_v, (int2)(ocx0 + 3, ocy), (float4)(c3.y, 0.0f, 0.0f, 1.0f));
    }
}

/* ---- Single-pass 1:1 P010->NV12 Dither / Fast Area-Bilinear Kernel ---- */
/* Unnormalized coordinates strictly clamped to [crop+0.5, crop+active-0.5] */

static inline float sample_y_fast(__read_only image2d_t src_y,
                                  float u, float v, float du, float dv,
                                  float2 u_lim, float2 v_lim, float norm_scale)
{
    float yv;
    if (du > 0.0f || dv > 0.0f) {
        float ul = clamp(u - du, u_lim.x, u_lim.y);
        float ur = clamp(u + du, u_lim.x, u_lim.y);
        float vt = clamp(v - dv, v_lim.x, v_lim.y);
        float vb = clamp(v + dv, v_lim.x, v_lim.y);
        yv = 0.25f * (read_imagef(src_y, linear_sampler, (float2)(ul, vt)).x +
                      read_imagef(src_y, linear_sampler, (float2)(ur, vt)).x +
                      read_imagef(src_y, linear_sampler, (float2)(ul, vb)).x +
                      read_imagef(src_y, linear_sampler, (float2)(ur, vb)).x);
    } else {
        yv = read_imagef(src_y, linear_sampler,
                         (float2)(clamp(u, u_lim.x, u_lim.y), clamp(v, v_lim.x, v_lim.y))).x;
    }
    return yv * norm_scale;
}

__kernel void silo_scale_fast_sp_to_sp_cl(
    __write_only image2d_t dst_y,
    __write_only image2d_t dst_uv,
    __read_only  image2d_t src_y,
    __read_only  image2d_t src_uv,
    int4 in_crop,          /* x=crop_x, y=crop_y, z=active_in_w, w=active_in_h */
    float2 chroma_shift,   /* in unnormalized input chroma pixels */
    float2 tap_delta,      /* in unnormalized input luma pixels */
    float norm_scale,
    int out_w, int out_h, int is_1to1, int do_dither)
{
    int qi = (int)get_global_id(0);
    int qj = (int)get_global_id(1);
    int x = qi * 2;
    int y = qj * 2;
    if (x >= out_w || y >= out_h)
        return;

    int crop_x  = in_crop.x;
    int crop_y  = in_crop.y;
    int in_w    = in_crop.z;
    int in_h    = in_crop.w;
    int crop_cx = crop_x >> 1;
    int crop_cy = crop_y >> 1;
    int in_cw   = (in_w + 1) >> 1;
    int in_ch   = (in_h + 1) >> 1;

    float y00, y10, y01, y11;
    float2 uv;
    if (is_1to1) {
        int sx0 = crop_x + min(x,     in_w - 1);
        int sx1 = crop_x + min(x + 1, in_w - 1);
        int sy0 = crop_y + min(y,     in_h - 1);
        int sy1 = crop_y + min(y + 1, in_h - 1);
        y00 = read_imagef(src_y, nearest_sampler, (int2)(sx0, sy0)).x * norm_scale;
        y10 = read_imagef(src_y, nearest_sampler, (int2)(sx1, sy0)).x * norm_scale;
        y01 = read_imagef(src_y, nearest_sampler, (int2)(sx0, sy1)).x * norm_scale;
        y11 = read_imagef(src_y, nearest_sampler, (int2)(sx1, sy1)).x * norm_scale;
        int scx = crop_cx + min(qi, in_cw - 1);
        int scy = crop_cy + min(qj, in_ch - 1);
        uv  = read_imagef(src_uv, nearest_sampler, (int2)(scx, scy)).xy * norm_scale;
    } else {
        float scale_x = (float)in_w / (float)out_w;
        float scale_y = (float)in_h / (float)out_h;
        float2 u_lim = (float2)((float)crop_x + 0.5f, (float)(crop_x + in_w) - 0.5f);
        float2 v_lim = (float2)((float)crop_y + 0.5f, (float)(crop_y + in_h) - 0.5f);
        float u0 = (float)crop_x + ((float)x + 0.5f) * scale_x;
        float u1 = (float)crop_x + ((float)x + 1.5f) * scale_x;
        float v0 = (float)crop_y + ((float)y + 0.5f) * scale_y;
        float v1 = (float)crop_y + ((float)y + 1.5f) * scale_y;
        y00 = sample_y_fast(src_y, u0, v0, tap_delta.x, tap_delta.y, u_lim, v_lim, norm_scale);
        y10 = sample_y_fast(src_y, u1, v0, tap_delta.x, tap_delta.y, u_lim, v_lim, norm_scale);
        y01 = sample_y_fast(src_y, u0, v1, tap_delta.x, tap_delta.y, u_lim, v_lim, norm_scale);
        y11 = sample_y_fast(src_y, u1, v1, tap_delta.x, tap_delta.y, u_lim, v_lim, norm_scale);

        float cscale_x = (float)in_cw / (float)(out_w >> 1);
        float cscale_y = (float)in_ch / (float)(out_h >> 1);
        float cu = clamp((float)crop_cx + ((float)qi + 0.5f) * cscale_x + chroma_shift.x,
                         (float)crop_cx + 0.5f, (float)(crop_cx + in_cw) - 0.5f);
        float cv = clamp((float)crop_cy + ((float)qj + 0.5f) * cscale_y + chroma_shift.y,
                         (float)crop_cy + 0.5f, (float)(crop_cy + in_ch) - 0.5f);
        uv = read_imagef(src_uv, linear_sampler, (float2)(cu, cv)).xy * norm_scale;
    }

    if (do_dither) {
        y00 += bayer_dither(x,     y    );
        y10 += bayer_dither(x + 1, y    );
        y01 += bayer_dither(x,     y + 1);
        y11 += bayer_dither(x + 1, y + 1);
        float dc = bayer_dither(qi, qj);
        uv += (float2)(dc, dc);
    }

    write_imagef(dst_y,  (int2)(x,     y    ), (float4)(clamp(y00, 0.0f, 1.0f), 0.0f, 0.0f, 1.0f));
    write_imagef(dst_y,  (int2)(x + 1, y    ), (float4)(clamp(y10, 0.0f, 1.0f), 0.0f, 0.0f, 1.0f));
    write_imagef(dst_y,  (int2)(x,     y + 1), (float4)(clamp(y01, 0.0f, 1.0f), 0.0f, 0.0f, 1.0f));
    write_imagef(dst_y,  (int2)(x + 1, y + 1), (float4)(clamp(y11, 0.0f, 1.0f), 0.0f, 0.0f, 1.0f));
    write_imagef(dst_uv, (int2)(qi, qj),       (float4)(clamp(uv.x, 0.0f, 1.0f), clamp(uv.y, 0.0f, 1.0f), 0.0f, 1.0f));
}
