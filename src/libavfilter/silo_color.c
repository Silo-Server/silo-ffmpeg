/*
 * Silo unified HDR-to-SDR color science implementation.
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

#include "silo_color.h"

#include <math.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define PQ_M1 (2610.0f / 16384.0f)
#define PQ_M2 (2523.0f / 32.0f)
#define PQ_C1 (3424.0f / 4096.0f)
#define PQ_C2 (2413.0f / 128.0f)
#define PQ_C3 (2392.0f / 128.0f)

#define HLG_A 0.17883277f
#define HLG_B 0.28466892f
#define HLG_C 0.55991073f

static inline float clampf(float x, float lo, float hi)
{
    return fminf(fmaxf(x, lo), hi);
}

static inline float mixf(float a, float b, float t)
{
    return a + (b - a) * t;
}

static inline float smoothstepf(float e0, float e1, float x)
{
    if (e0 == e1)
        return x < e0 ? 0.0f : 1.0f;
    float t = clampf((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

/* Exact PQ EOTF: PQ [0..1] -> linear [0..1] (1.0 == 10000 nits) */
static inline float pq_eotf_10k(float x)
{
    x = clampf(x, 0.0f, 1.0f);
    float xp = powf(x, 1.0f / PQ_M2);
    float num = fmaxf(xp - PQ_C1, 0.0f);
    float den = fmaxf(PQ_C2 - PQ_C3 * xp, 1e-12f);
    return powf(num / den, 1.0f / PQ_M1);
}

/* Exact PQ OETF: linear [0..1] (1.0 == 10000 nits) -> PQ [0..1] */
static inline float pq_oetf_10k(float x)
{
    x = fmaxf(x, 0.0f);
    float xp = powf(x, PQ_M1);
    float v = (PQ_C1 + PQ_C2 * xp) / (1.0f + PQ_C3 * xp);
    return powf(fmaxf(v, 0.0f), PQ_M2);
}

static inline float nits_to_pq(float nits)
{
    return pq_oetf_10k(fmaxf(nits, 0.0f) / 10000.0f);
}

static inline float pq_to_nits(float pq)
{
    return pq_eotf_10k(pq) * 10000.0f;
}

/* 3x3 matrix helpers */
static void mat3_mul(float out[3][3], const float a[3][3], const float b[3][3])
{
    float tmp[3][3];
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            tmp[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    memcpy(out, tmp, sizeof(tmp));
}

static void mat3_invert(float out[3][3], const float m[3][3])
{
    double a00 = m[0][0], a01 = m[0][1], a02 = m[0][2];
    double a10 = m[1][0], a11 = m[1][1], a12 = m[1][2];
    double a20 = m[2][0], a21 = m[2][1], a22 = m[2][2];

    double c00 =  (a11 * a22 - a12 * a21);
    double c01 = -(a10 * a22 - a12 * a20);
    double c02 =  (a10 * a21 - a11 * a20);
    double c10 = -(a01 * a22 - a02 * a21);
    double c11 =  (a00 * a22 - a02 * a20);
    double c12 = -(a00 * a21 - a01 * a20);
    double c20 =  (a01 * a12 - a02 * a11);
    double c21 = -(a00 * a12 - a02 * a10);
    double c22 =  (a00 * a11 - a01 * a10);

    double det = a00 * c00 + a01 * c01 + a02 * c02;
    double inv = (fabs(det) > 1e-18) ? (1.0 / det) : 0.0;

    out[0][0] = (float)(c00 * inv); out[0][1] = (float)(c10 * inv); out[0][2] = (float)(c20 * inv);
    out[1][0] = (float)(c01 * inv); out[1][1] = (float)(c11 * inv); out[1][2] = (float)(c21 * inv);
    out[2][0] = (float)(c02 * inv); out[2][1] = (float)(c12 * inv); out[2][2] = (float)(c22 * inv);
}

static inline void mat3_apply(const float m[3][3], const float in[3], float out[3])
{
    float x = m[0][0] * in[0] + m[0][1] * in[1] + m[0][2] * in[2];
    float y = m[1][0] * in[0] + m[1][1] * in[1] + m[1][2] * in[2];
    float z = m[2][0] * in[0] + m[2][1] * in[1] + m[2][2] * in[2];
    out[0] = x;
    out[1] = y;
    out[2] = z;
}

static SiloPrimariesXY get_primaries_xy(SiloPrimaries p)
{
    switch (p) {
    case SILO_PRIM_BT2020:
        return (SiloPrimariesXY){0.708f, 0.292f, 0.170f, 0.797f, 0.131f, 0.046f, 0.3127f, 0.3290f};
    case SILO_PRIM_P3D65:
        return (SiloPrimariesXY){0.680f, 0.320f, 0.265f, 0.690f, 0.150f, 0.060f, 0.3127f, 0.3290f};
    case SILO_PRIM_BT709:
    default:
        return (SiloPrimariesXY){0.640f, 0.330f, 0.300f, 0.600f, 0.150f, 0.060f, 0.3127f, 0.3290f};
    }
}

static inline float xy_edge_sign(float px, float py, float ax, float ay, float bx, float by)
{
    return (px - bx) * (ay - by) - (ax - bx) * (py - by);
}

static bool primaries_xy_valid(SiloPrimariesXY p)
{
    if (p.ry <= 1e-4f || p.gy <= 1e-4f || p.by <= 1e-4f || p.wy <= 1e-4f)
        return false;
    float area = (p.bx - p.gx) * (p.ry - p.gy) - (p.rx - p.gx) * (p.by - p.gy);
    if (fabsf(area) <= 1e-6f)
        return false;
    float d1 = xy_edge_sign(p.wx, p.wy, p.rx, p.ry, p.gx, p.gy);
    float d2 = xy_edge_sign(p.wx, p.wy, p.gx, p.gy, p.bx, p.by);
    float d3 = xy_edge_sign(p.wx, p.wy, p.bx, p.by, p.rx, p.ry);
    bool has_neg = d1 < -1e-6f || d2 < -1e-6f || d3 < -1e-6f;
    bool has_pos = d1 >  1e-6f || d2 >  1e-6f || d3 >  1e-6f;
    return !(has_neg && has_pos);
}

static bool primaries_xy_equal(SiloPrimariesXY a, SiloPrimariesXY b)
{
    return fabsf(a.rx - b.rx) < 1e-6f && fabsf(a.ry - b.ry) < 1e-6f &&
           fabsf(a.gx - b.gx) < 1e-6f && fabsf(a.gy - b.gy) < 1e-6f &&
           fabsf(a.bx - b.bx) < 1e-6f && fabsf(a.by - b.by) < 1e-6f &&
           fabsf(a.wx - b.wx) < 1e-6f && fabsf(a.wy - b.wy) < 1e-6f;
}

static void compute_rgb2xyz_xy(SiloPrimariesXY p, float out[3][3])
{
    double Xr = (double)p.rx / (double)p.ry, Yr = 1.0, Zr = (1.0 - (double)p.rx - (double)p.ry) / (double)p.ry;
    double Xg = (double)p.gx / (double)p.gy, Yg = 1.0, Zg = (1.0 - (double)p.gx - (double)p.gy) / (double)p.gy;
    double Xb = (double)p.bx / (double)p.by, Yb = 1.0, Zb = (1.0 - (double)p.bx - (double)p.by) / (double)p.by;

    float M[3][3] = {
        {(float)Xr, (float)Xg, (float)Xb},
        {(float)Yr, (float)Yg, (float)Yb},
        {(float)Zr, (float)Zg, (float)Zb},
    };
    float Minv[3][3];
    mat3_invert(Minv, M);

    float W[3] = {(float)((double)p.wx / (double)p.wy), 1.0f, (float)((1.0 - (double)p.wx - (double)p.wy) / (double)p.wy)};
    float S[3];
    mat3_apply(Minv, W, S);

    for (int i = 0; i < 3; i++) {
        out[i][0] = M[i][0] * S[0];
        out[i][1] = M[i][1] * S[1];
        out[i][2] = M[i][2] * S[2];
    }
}

/* CAT16 chromatic adaptation from (swx, swy) to D65, matching libplacebo colorspace.c */
static void apply_cat16_to_d65(float swx, float swy, float m[3][3])
{
    const float dwx = 0.3127f, dwy = 0.3290f;
    if (fabsf(swx - dwx) < 1e-6f && fabsf(swy - dwy) < 1e-6f)
        return;

    static const float cat16[3][3] = {
        { 0.401288f,  0.650173f, -0.051461f},
        {-0.250268f,  1.204414f,  0.045854f},
        {-0.002079f,  0.048952f,  0.953127f},
    };
    float cat16_inv[3][3];
    mat3_invert(cat16_inv, cat16);

    float sw[3] = {swx / swy, 1.0f, (1.0f - swx - swy) / swy};
    float dw[3] = {dwx / dwy, 1.0f, (1.0f - dwx - dwy) / dwy};
    float sc[3], dc[3];
    mat3_apply(cat16, sw, sc);
    mat3_apply(cat16, dw, dc);

    float diag[3][3] = {
        {fabsf(sc[0]) > 1e-12f ? dc[0] / sc[0] : 1.0f, 0.0f, 0.0f},
        {0.0f, fabsf(sc[1]) > 1e-12f ? dc[1] / sc[1] : 1.0f, 0.0f},
        {0.0f, 0.0f, fabsf(sc[2]) > 1e-12f ? dc[2] / sc[2] : 1.0f},
    };
    float t0[3][3], adapt[3][3], out[3][3];
    mat3_mul(t0, cat16_inv, diag);
    mat3_mul(adapt, t0, cat16);
    mat3_mul(out, m, adapt);
    memcpy(m, out, sizeof(out));
}

/* Matches libplacebo pl_ipt_rgb2lms (HPE D65 + 4% crosstalk + CAT16 to D65) */
static void compute_ipt_rgb2lms_xy(SiloPrimariesXY p, float out[3][3])
{
    static const float hpe[3][3] = {
        { 0.40024f, 0.70760f, -0.08081f},
        {-0.22630f, 1.16532f,  0.04570f},
        { 0.00000f, 0.00000f,  0.91822f},
    };
    const float c = 0.04f;
    float crosstalk[3][3] = {
        {1.0f - 2.0f * c, c, c},
        {c, 1.0f - 2.0f * c, c},
        {c, c, 1.0f - 2.0f * c},
    };
    float rgb2xyz[3][3];
    compute_rgb2xyz_xy(p, rgb2xyz);
    float tmp[3][3];
    mat3_mul(tmp, crosstalk, hpe);
    apply_cat16_to_d65(p.wx, p.wy, tmp);
    mat3_mul(out, tmp, rgb2xyz);
}

static void compute_ipt_rgb2lms(SiloPrimaries prim, float out[3][3])
{
    compute_ipt_rgb2lms_xy(get_primaries_xy(prim), out);
}

static const float k_lms2ipt[3][3] = {
    {0.4000f,  0.4000f,  0.2000f},
    {4.4550f, -4.8510f,  0.3960f},
    {0.8056f,  0.3572f, -1.1628f},
};

static const float k_ipt2lms[3][3] = {
    {1.0f,  0.0975689f,  0.205226f},
    {1.0f, -0.1138760f,  0.133217f},
    {1.0f,  0.0326151f, -0.676887f},
};

/* Dolby Vision HPE LMS -> BT.2020 linear RGB (exact libplacebo matrix) */
static const float k_dovi_lms2rgb[3][3] = {
    { 3.06441879f, -2.16597676f,  0.10155818f},
    {-0.65612108f,  1.78554118f, -0.12943749f},
    { 0.01736321f, -0.04725154f,  1.03004253f},
};

static inline void rgb10k_to_ipt(const float rgb2lms[3][3], const float rgb[3], float ipt[3])
{
    float lms[3];
    mat3_apply(rgb2lms, rgb, lms);
    float lmspq[3] = {
        pq_oetf_10k(lms[0]),
        pq_oetf_10k(lms[1]),
        pq_oetf_10k(lms[2]),
    };
    mat3_apply(k_lms2ipt, lmspq, ipt);
}

static inline void ipt_to_rgb10k(const float lms2rgb[3][3], const float ipt[3], float rgb[3])
{
    float lmspq[3];
    mat3_apply(k_ipt2lms, ipt, lmspq);
    float lms[3] = {
        pq_eotf_10k(lmspq[0]),
        pq_eotf_10k(lmspq[1]),
        pq_eotf_10k(lmspq[2]),
    };
    mat3_apply(lms2rgb, lms, rgb);
}

static bool ipt_in_gamut(const float ipt[3], const float lms2rgb[3][3],
                         float min_pq, float max_pq, float min_rgb, float max_rgb)
{
    float lmspq[3];
    mat3_apply(k_ipt2lms, ipt, lmspq);
    if (lmspq[0] < min_pq || lmspq[0] > max_pq ||
        lmspq[1] < min_pq || lmspq[1] > max_pq ||
        lmspq[2] < min_pq || lmspq[2] > max_pq)
        return false;
    float lms[3] = {
        pq_eotf_10k(lmspq[0]),
        pq_eotf_10k(lmspq[1]),
        pq_eotf_10k(lmspq[2]),
    };
    float rgb[3];
    mat3_apply(lms2rgb, lms, rgb);
    return rgb[0] >= min_rgb && rgb[0] <= max_rgb &&
           rgb[1] >= min_rgb && rgb[1] <= max_rgb &&
           rgb[2] >= min_rgb && rgb[2] <= max_rgb;
}

static float desat_bounded_c(float I, float cosh, float sinh, float cmin, float cmax,
                             const float lms2rgb[3][3],
                             float min_pq, float max_pq, float min_rgb, float max_rgb)
{
    if (I <= min_pq || I >= max_pq)
        return 0.0f;
    const float tol = fmaxf(I * 5e-5f, 1e-6f);
    float c = 0.5f * (cmin + cmax);
    for (int it = 0; it < 24 && (cmax - cmin) > tol; it++) {
        float ipt[3] = {I, c * cosh, c * sinh};
        if (ipt_in_gamut(ipt, lms2rgb, min_pq, max_pq, min_rgb, max_rgb))
            cmin = c;
        else
            cmax = c;
        c = 0.5f * (cmin + cmax);
    }
    return c;
}

/* Golden-section search for maximally saturated chroma C at hue h (exact libplacebo saturate()) */
static float compute_hue_peak_c(float hue, const float lms2rgb[3][3],
                                float min_pq, float max_pq, float min_rgb, float max_rgb)
{
    const float invphi = 0.6180339887498948f;
    const float invphi2 = 0.38196601125010515f;
    const float cosh = cosf(hue), sinh = sinf(hue);

    float lo_I = min_pq, hi_I = max_pq;
    float lo_C = 0.0f, hi_C = 0.0f;
    float de = hi_I - lo_I;
    float a_I = lo_I + invphi2 * de;
    float b_I = lo_I + invphi * de;
    float a_C = desat_bounded_c(a_I, cosh, sinh, 0.0f, 0.5f, lms2rgb, min_pq, max_pq, min_rgb, max_rgb);
    float b_C = desat_bounded_c(b_I, cosh, sinh, 0.0f, 0.5f, lms2rgb, min_pq, max_pq, min_rgb, max_rgb);

    for (int it = 0; it < 32 && de > 5e-5f; it++) {
        de *= invphi;
        if (a_C > b_C) {
            hi_I = b_I; hi_C = b_C;
            b_I = a_I;  b_C = a_C;
            a_I = lo_I + invphi2 * de;
            a_C = desat_bounded_c(a_I, cosh, sinh, fmaxf(lo_C - 5e-5f, 0.0f), 0.5f,
                                  lms2rgb, min_pq, max_pq, min_rgb, max_rgb);
        } else {
            lo_I = a_I; lo_C = a_C;
            a_I = b_I;  a_C = b_C;
            b_I = lo_I + invphi * de;
            b_C = desat_bounded_c(b_I, cosh, sinh, fmaxf(hi_C - 5e-5f, 0.0f), 0.5f,
                                  lms2rgb, min_pq, max_pq, min_rgb, max_rgb);
        }
    }
    return fmaxf(a_C, b_C);
}

static void build_perceptual_hue_table(SiloColorState *st,
                                       SiloPrimariesXY src_prim_xy,
                                       SiloPrimaries dst_prim,
                                       float dst_min_pq,
                                       float dst_max_pq)
{
    if (st->initialized &&
        primaries_xy_equal(st->cached_src_prim_xy, src_prim_xy) &&
        st->cached_dst_prim == dst_prim &&
        fabsf(st->cached_dst_min_pq - dst_min_pq) < 1e-6f &&
        fabsf(st->cached_dst_max_pq - dst_max_pq) < 1e-6f)
        return;

    float src_r2l[3][3], src_l2r[3][3];
    float dst_r2l[3][3], dst_l2r[3][3];
    compute_ipt_rgb2lms_xy(src_prim_xy, src_r2l);
    mat3_invert(src_l2r, src_r2l);
    compute_ipt_rgb2lms(dst_prim, dst_r2l);
    mat3_invert(dst_l2r, dst_r2l);

    const float eps = 1e-6f;
    const float min_rgb = pq_eotf_10k(dst_min_pq) - eps;
    const float max_rgb = pq_eotf_10k(dst_max_pq) + eps;

    for (int i = 0; i < SILO_HUE_LUT_SIZE; i++) {
        float hue = -((float)M_PI) + 2.0f * (float)M_PI * ((float)i / (float)(SILO_HUE_LUT_SIZE - 1));
        float sc = compute_hue_peak_c(hue, src_l2r, dst_min_pq, dst_max_pq, min_rgb, max_rgb);
        float dc = compute_hue_peak_c(hue, dst_l2r, dst_min_pq, dst_max_pq, min_rgb, max_rgb);
        st->hue_max_c[i] = fmaxf(fmaxf(sc, dc), 1e-4f);
    }

    st->initialized = 1;
    st->cached_src_prim_xy = src_prim_xy;
    st->cached_dst_prim = dst_prim;
    st->cached_dst_min_pq = dst_min_pq;
    st->cached_dst_max_pq = dst_max_pq;
}

void silo_color_state_init(SiloColorState *st)
{
    memset(st, 0, sizeof(*st));
}

/* ---- Tone-mapping curve LUT generation (matches libplacebo v7.351) ---- */

static inline float bt1886_eotf_mm(float x, float minv, float maxv)
{
    float lb = powf(fmaxf(minv, 0.0f), 1.0f / 2.4f);
    float lw = powf(fmaxf(maxv, 0.0f), 1.0f / 2.4f);
    return powf((lw - lb) * x + lb, 2.4f);
}

static inline float bt1886_oetf_mm(float x, float minv, float maxv)
{
    float lb = powf(fmaxf(minv, 0.0f), 1.0f / 2.4f);
    float lw = powf(fmaxf(maxv, 0.0f), 1.0f / 2.4f);
    if (lw <= lb)
        return 0.0f;
    return (powf(fmaxf(x, 0.0f), 1.0f / 2.4f) - lb) / (lw - lb);
}

static void pick_st2094_knee_pq(float src_min, float src_max, float src_avg,
                                float dst_min, float dst_max,
                                float knee_adapt,
                                float *out_src_knee_pq, float *out_dst_knee_pq)
{
    const float min_knee = 0.1f, max_knee = 0.8f, def_knee = 0.4f;
    float src_knee_min = mixf(src_min, src_max, min_knee);
    float src_knee_max = mixf(src_min, src_max, max_knee);
    float dst_knee_min = mixf(dst_min, dst_max, min_knee);
    float dst_knee_max = mixf(dst_min, dst_max, max_knee);

    float src_knee = (src_avg > 0.0f) ? src_avg : mixf(src_min, src_max, def_knee);
    src_knee = clampf(src_knee, src_knee_min, src_knee_max);

    float target = (src_max > src_min) ? (src_knee - src_min) / (src_max - src_min) : 0.5f;
    float adapted = mixf(dst_min, dst_max, target);

    float tuning = 1.0f - smoothstepf(max_knee, def_knee, target) *
                          smoothstepf(min_knee, def_knee, target);
    float adaptation = mixf(knee_adapt, 1.0f, tuning);
    float dst_knee = mixf(src_knee, adapted, adaptation);
    dst_knee = clampf(dst_knee, dst_knee_min, dst_knee_max);

    *out_src_knee_pq = src_knee;
    *out_dst_knee_pq = dst_knee;
}

static const uint16_t k_binom[17][17] = {
    {1},
    {1,1},
    {1,2,1},
    {1,3,3,1},
    {1,4,6,4,1},
    {1,5,10,10,5,1},
    {1,6,15,20,15,6,1},
    {1,7,21,35,35,21,7,1},
    {1,8,28,56,70,56,28,8,1},
    {1,9,36,84,126,126,84,36,9,1},
    {1,10,45,120,210,252,210,120,45,10,1},
    {1,11,55,165,330,462,462,330,165,55,11,1},
    {1,12,66,220,495,792,924,792,495,220,66,12,1},
    {1,13,78,286,715,1287,1716,1716,1287,715,286,78,13,1},
    {1,14,91,364,1001,2002,3003,3432,3003,2002,1001,364,91,14,1},
    {1,15,105,455,1365,3003,5005,6435,6435,5005,3003,1365,455,105,15,1},
    {1,16,120,560,1820,4368,8008,11440,12870,11440,8008,4368,1820,560,120,16,1},
};

static inline float st2094_intercept(int N, float Kx, float Ky)
{
    if (Kx <= 0.0f || Ky >= 1.0f)
        return 1.0f / (float)N;
    float slope = (Ky / Kx) * (1.0f - Kx) / (1.0f - Ky);
    return fminf(slope / (float)N, 1.0f);
}

static inline float hable_eval(float x)
{
    const float A = 0.15f, B = 0.50f, C = 0.10f, D = 0.20f, E = 0.02f, F = 0.30f;
    return ((x * (A * x + C * B) + D * E) / (x * (A * x + B) + D * F)) - E / F;
}

static void generate_eetf_lut(float lut[SILO_EETF_LUT_SIZE],
                              SiloTonemapCurve curve, float param,
                              float in_min_pq, float in_max_pq, float in_avg_pq,
                              float out_min_pq, float out_max_pq,
                              const SiloHDR10PlusParams *hdr10p)
{
    const float in_min_nits = pq_to_nits(in_min_pq);
    const float in_max_nits = pq_to_nits(in_max_pq);
    const float out_min_nits = pq_to_nits(out_min_pq);
    const float out_max_nits = pq_to_nits(out_max_pq);
    const float in_min_norm = in_min_nits / SILO_SDR_WHITE_NITS;
    const float in_max_norm = in_max_nits / SILO_SDR_WHITE_NITS;
    const float out_min_norm = out_min_nits / SILO_SDR_WHITE_NITS;
    const float out_max_norm = out_max_nits / SILO_SDR_WHITE_NITS;

    const bool has_param = !isnan(param) && param != 0.0f;

    /* Precompute curve-specific constants */
    float bt2390_offset = has_param ? clampf(param, 0.5f, 2.0f) : 1.0f;
    float knee_adapt = has_param ? clampf(param, 0.0f, 1.0f) : 0.4f;
    float spline_contrast = has_param ? clampf(param, 0.0f, 1.5f) : 0.5f;
    float reinhard_contrast = has_param ? clampf(param, 1e-4f, 0.9999f) : 0.5f;
    float linear_knee = has_param ? clampf(param, 1e-4f, 0.9999f) : 0.3f;
    float exposure = has_param ? clampf(param, 1e-4f, 10.0f) : 1.0f;

    /* Precompute ST 2094-40 Bezier controls */
    float st40_P[17] = {0}, st40_Kx = 0.0f, st40_Ky = 0.0f;
    int st40_N = 2;
    if (curve == SILO_TM_ST2094_40) {
        float D = out_max_nits;
        float T;
        if (hdr10p && hdr10p->active && hdr10p->ootf_num_anchors > 0) {
            st40_Kx = clampf(hdr10p->ootf_knee_x, 0.0f, 1.0f);
            st40_Ky = clampf(hdr10p->ootf_knee_y, 0.0f, 1.0f);
            T = clampf(hdr10p->ootf_target_luma, in_min_nits, in_max_nits);
            st40_N = hdr10p->ootf_num_anchors + 1;
            if (st40_N > 16) st40_N = 16;
            st40_P[0] = 0.0f;
            for (int k = 1; k < st40_N; k++)
                st40_P[k] = clampf(hdr10p->ootf_anchors[k - 1], 0.0f, 1.0f);
            st40_P[st40_N] = 1.0f;
        } else {
            float sk_pq, dk_pq;
            pick_st2094_knee_pq(in_min_pq, in_max_pq, in_avg_pq, out_min_pq, out_max_pq,
                                knee_adapt, &sk_pq, &dk_pq);
            st40_Kx = clampf(pq_to_nits(sk_pq) / fmaxf(in_max_nits, 1e-6f), 1e-5f, 0.9999f);
            st40_Ky = clampf(pq_to_nits(dk_pq) / fmaxf(out_max_nits, 1e-6f), 1e-5f, 0.9999f);
            float slope = (st40_Ky / st40_Kx) * (1.0f - st40_Kx) / (1.0f - st40_Ky);
            st40_N = (int)ceilf(slope);
            if (st40_N < 2) st40_N = 2;
            if (st40_N > 16) st40_N = 16;
            st40_P[0] = 0.0f;
            st40_P[1] = st2094_intercept(st40_N, st40_Kx, st40_Ky);
            for (int k = 2; k <= st40_N; k++) st40_P[k] = 1.0f;
            T = D;
        }

        if (D < T && T > 1e-6f) {
            float u = fmaxf(0.0f, D / T);
            st40_Kx *= u;
            st40_Ky *= u;
            float beta = (float)st40_N * st40_Kx / fmaxf(1.0f - st40_Kx, 1e-6f);
            float Kxy = fminf(st40_Kx * in_max_nits / fmaxf(D, 1e-6f), beta / (beta + 1.0f));
            st40_Ky = mixf(Kxy, st40_Ky, u);
            for (int p = 2; p <= st40_N; p++)
                st40_P[p] = mixf(1.0f, st40_P[p], u);
            st40_P[1] = mixf(st2094_intercept(st40_N, st40_Kx, st40_Ky), st40_P[1], u);
        } else if (D > T && in_max_nits > T + 1e-6f) {
            float w = powf(fmaxf(1.0f - (D - T) / (in_max_nits - T), 0.0f), 1.4f);
            st40_Ky *= T / fmaxf(D, 1e-6f);
            float Kxy = st40_Kx * D / fmaxf(in_max_nits, 1e-6f);
            st40_Ky = mixf(Kxy, st40_Ky, w);
            for (int p = 2; p < st40_N; p++)
                st40_P[p] = mixf((float)p / (float)st40_N, st40_P[p], w);
            st40_P[1] = mixf(st2094_intercept(st40_N, st40_Kx, st40_Ky), st40_P[1], w);
        }
    }

    /* Precompute ST 2094-10 rational coefficients */
    float st10_c1 = 0.0f, st10_c2 = 1.0f, st10_c3 = 0.0f;
    if (curve == SILO_TM_ST2094_10) {
        float sk_pq, dk_pq;
        pick_st2094_knee_pq(in_min_pq, in_max_pq, in_avg_pq, out_min_pq, out_max_pq,
                            knee_adapt, &sk_pq, &dk_pq);
        float x1 = in_min_nits, x2 = pq_to_nits(sk_pq), x3 = in_max_nits;
        float y1 = out_min_nits, y2 = pq_to_nits(dk_pq), y3 = out_max_nits;
        float cmat[3][3] = {
            {x2 * x3 * (y2 - y3), x1 * x3 * (y3 - y1), x1 * x2 * (y1 - y2)},
            {x3 * y3 - x2 * y2,   x1 * y1 - x3 * y3,   x2 * y2 - x1 * y1},
            {x3 - x2,             x1 - x3,             x2 - x1},
        };
        float yv[3] = {y1, y2, y3}, coeffs[3];
        mat3_apply(cmat, yv, coeffs);
        float denom = x3 * y3 * (x1 - x2) + x2 * y2 * (x3 - x1) + x1 * y1 * (x2 - x3);
        if (fabsf(denom) > 1e-12f) {
            st10_c1 = coeffs[0] / denom;
            st10_c2 = coeffs[1] / denom;
            st10_c3 = coeffs[2] / denom;
        }
    }

    /* Precompute Spline coefficients (in PQ space) */
    float sp_src_piv = 0.0f, sp_dst_piv = 0.0f;
    float sp_Pa = 0.0f, sp_Pb = 1.0f, sp_Qa = 0.0f, sp_Qb = 0.0f, sp_Qc = 1.0f;
    if (curve == SILO_TM_SPLINE) {
        pick_st2094_knee_pq(in_min_pq, in_max_pq, in_avg_pq, out_min_pq, out_max_pq,
                            0.4f, &sp_src_piv, &sp_dst_piv);
        float slope = (sp_dst_piv - out_min_pq) / fmaxf(sp_src_piv - in_min_pq, 1e-6f);
        float ratio = in_max_pq / fmaxf(out_max_pq, 1e-6f) - 1.0f;
        ratio = clampf(1.5f * ratio, 0.2f, 1.2f);
        slope = powf(fmaxf(slope, 1e-6f), (1.0f - spline_contrast) * ratio);
        float imin = in_min_pq - sp_src_piv;
        float imax = in_max_pq - sp_src_piv;
        float omin = out_min_pq - sp_dst_piv;
        float omax = out_max_pq - sp_dst_piv;
        sp_Pa = (omin - slope * imin) / fmaxf(imin * imin, 1e-12f);
        sp_Pb = slope;
        float t = 2.0f * imax * imax;
        sp_Qa = (slope * imax - omax) / fmaxf(imax * t, 1e-12f);
        sp_Qb = -3.0f * (slope * imax - omax) / fmaxf(t, 1e-12f);
        sp_Qc = slope;
    }

    for (int i = 0; i < SILO_EETF_LUT_SIZE; i++) {
        float u = (float)i / (float)(SILO_EETF_LUT_SIZE - 1);
        float x_pq = mixf(in_min_pq, in_max_pq, u);
        float y_pq = x_pq;

        switch (curve) {
        case SILO_TM_NONE:
        case SILO_TM_CLIP:
            y_pq = clampf(x_pq, out_min_pq, out_max_pq);
            break;

        case SILO_TM_LINEAR: {
            float xr = (x_pq - in_min_pq) / fmaxf(in_max_pq - in_min_pq, 1e-6f);
            y_pq = mixf(out_min_pq, out_max_pq, clampf(xr * exposure, 0.0f, 1.0f));
            break;
        }

        case SILO_TM_BT2390: {
            float rng = fmaxf(in_max_pq - in_min_pq, 1e-6f);
            float minLum = (out_min_pq - in_min_pq) / rng;
            float maxLum = (out_max_pq - in_min_pq) / rng;
            float ks = (1.0f + bt2390_offset) * maxLum - bt2390_offset;
            float bp = minLum > 0.0f ? fminf(1.0f / minLum, 4.0f) : 4.0f;
            float gain_inv = 1.0f + (maxLum > 1e-6f ? (minLum / maxLum) * powf(fmaxf(1.0f - maxLum, 0.0f), bp) : 0.0f);
            float gain = maxLum < 1.0f ? 1.0f / gain_inv : 1.0f;
            float x = (x_pq - in_min_pq) / rng;
            if (ks < 1.0f && x >= ks) {
                float tb = (x - ks) / fmaxf(1.0f - ks, 1e-6f);
                float tb2 = tb * tb;
                float tb3 = tb2 * tb;
                x = (2.0f * tb3 - 3.0f * tb2 + 1.0f) * ks +
                    (tb3 - 2.0f * tb2 + tb) * (1.0f - ks) +
                    (-2.0f * tb3 + 3.0f * tb2) * maxLum;
            }
            if (x < 1.0f) {
                x += minLum * powf(fmaxf(1.0f - x, 0.0f), bp);
                x = gain * (x - minLum) + minLum;
            }
            y_pq = x * rng + in_min_pq;
            break;
        }

        case SILO_TM_SPLINE: {
            float dx = x_pq - sp_src_piv;
            float dy = dx > 0.0f ? ((sp_Qa * dx + sp_Qb) * dx + sp_Qc) * dx
                                 : (sp_Pa * dx + sp_Pb) * dx;
            y_pq = dy + sp_dst_piv;
            break;
        }

        case SILO_TM_ST2094_40: {
            float xn = pq_to_nits(x_pq);
            float x = bt1886_oetf_mm(xn, in_min_nits, in_max_nits);
            x = bt1886_eotf_mm(x, 0.0f, 1.0f);
            if (x <= st40_Kx && st40_Kx > 0.0f) {
                x *= st40_Ky / st40_Kx;
            } else {
                float t = clampf((x - st40_Kx) / fmaxf(1.0f - st40_Kx, 1e-6f), 0.0f, 1.0f);
                float bx = 0.0f;
                for (int p = 0; p <= st40_N; p++)
                    bx += (float)k_binom[st40_N][p] * powf(t, (float)p) * powf(1.0f - t, (float)(st40_N - p)) * st40_P[p];
                x = st40_Ky + (1.0f - st40_Ky) * bx;
            }
            x = bt1886_oetf_mm(x, 0.0f, 1.0f);
            float yn = bt1886_eotf_mm(x, out_min_nits, out_max_nits);
            y_pq = nits_to_pq(yn);
            break;
        }

        case SILO_TM_ST2094_10: {
            float xn = pq_to_nits(x_pq);
            float yn = (st10_c1 + st10_c2 * xn) / fmaxf(1.0f + st10_c3 * xn, 1e-6f);
            y_pq = nits_to_pq(yn);
            break;
        }

        case SILO_TM_BT2446A: {
            float phdr = 1.0f + 32.0f * powf(in_max_nits / 10000.0f, 1.0f / 2.4f);
            float psdr = 1.0f + 32.0f * powf(out_max_nits / 10000.0f, 1.0f / 2.4f);
            float xn = pq_to_nits(x_pq);
            float xr = clampf((xn - in_min_nits) / fmaxf(in_max_nits - in_min_nits, 1e-6f), 0.0f, 1.0f);
            float x = powf(xr, 1.0f / 2.4f);
            x = logf(1.0f + (phdr - 1.0f) * x) / logf(phdr);
            if (x <= 0.7399f)
                x = 1.0770f * x;
            else if (x < 0.9909f)
                x = (-1.1510f * x + 2.7811f) * x - 0.6302f;
            else
                x = 0.5f * x + 0.5f;
            x = (powf(psdr, x) - 1.0f) / (psdr - 1.0f);
            float yn = bt1886_eotf_mm(x, out_min_nits, out_max_nits);
            y_pq = nits_to_pq(yn);
            break;
        }

        case SILO_TM_HABLE: {
            float peak = in_max_norm / fmaxf(out_max_norm, 1e-6f);
            float sc = 1.0f / fmaxf(hable_eval(peak), 1e-6f);
            float xn = pq_to_nits(x_pq) / SILO_SDR_WHITE_NITS;
            float x = bt1886_oetf_mm(xn, in_min_norm, in_max_norm);
            x = bt1886_eotf_mm(x, 0.0f, peak);
            x = sc * hable_eval(x);
            x = bt1886_oetf_mm(x, 0.0f, 1.0f);
            float yn = bt1886_eotf_mm(x, out_min_norm, out_max_norm);
            y_pq = nits_to_pq(yn * SILO_SDR_WHITE_NITS);
            break;
        }

        case SILO_TM_MOBIUS: {
            float drng = fmaxf(out_max_norm - out_min_norm, 1e-6f);
            float peak = (in_max_norm - in_min_norm) / drng;
            float j = linear_knee;
            float a = -j * j * (peak - 1.0f) / fmaxf(j * j - 2.0f * j + peak, 1e-6f);
            float b = (j * j - 2.0f * j * peak + peak) / fmaxf(peak - 1.0f, 1e-6f);
            float sc = (b * b + 2.0f * b * j + j * j) / fmaxf(b - a, 1e-6f);
            float xn = pq_to_nits(x_pq) / SILO_SDR_WHITE_NITS;
            float x = (xn - in_min_norm) / drng;
            x = x <= j ? x : sc * (x + a) / fmaxf(x + b, 1e-6f);
            float yn = x * drng + out_min_norm;
            y_pq = nits_to_pq(yn * SILO_SDR_WHITE_NITS);
            break;
        }

        case SILO_TM_REINHARD: {
            float drng = fmaxf(out_max_norm - out_min_norm, 1e-6f);
            float peak = (in_max_norm - in_min_norm) / drng;
            float offset = (1.0f - reinhard_contrast) / reinhard_contrast;
            float sc = (peak + offset) / fmaxf(peak, 1e-6f);
            float xn = pq_to_nits(x_pq) / SILO_SDR_WHITE_NITS;
            float x = (xn - in_min_norm) / drng;
            x = (x / (x + offset)) * sc;
            float yn = x * drng + out_min_norm;
            y_pq = nits_to_pq(yn * SILO_SDR_WHITE_NITS);
            break;
        }

        case SILO_TM_GAMMA: {
            float drng = fmaxf(out_max_norm - out_min_norm, 1e-6f);
            float peak = (in_max_norm - in_min_norm) / drng;
            float cutoff = linear_knee;
            float gamma = logf(cutoff) / fminf(logf(cutoff / fmaxf(peak, cutoff + 1e-5f)), -1e-5f);
            float xn = pq_to_nits(x_pq) / SILO_SDR_WHITE_NITS;
            float x = (xn - in_min_norm) / drng;
            x = x > cutoff ? powf(x / fmaxf(peak, 1e-6f), gamma) : x;
            float yn = x * drng + out_min_norm;
            y_pq = nits_to_pq(yn * SILO_SDR_WHITE_NITS);
            break;
        }

        default:
            y_pq = clampf(x_pq, out_min_pq, out_max_pq);
            break;
        }

        lut[i] = clampf(y_pq, out_min_pq, out_max_pq);
    }
}

static uint64_t fnv1a_hash(const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static void build_ycbcr_to_rgb(SiloMatrix mat, SiloRange range, int bit_depth,
                               float out_m[3][3], float out_c[3])
{
    float kr = 0.2126f, kb = 0.0722f;
    if (mat == SILO_MAT_BT2020NC) {
        kr = 0.2627f;
        kb = 0.0593f;
    }
    float kg = 1.0f - kr - kb;

    /* Standard full-swing YCbCr -> RGB matrix (Y in [0,1], Cb/Cr in [-0.5, 0.5]) */
    float m[3][3] = {
        {1.0f,  0.0f,                                2.0f * (1.0f - kr)},
        {1.0f, -2.0f * (1.0f - kb) * kb / kg,       -2.0f * (1.0f - kr) * kr / kg},
        {1.0f,  2.0f * (1.0f - kb),                  0.0f},
    };

    double scale = (double)(1LL << bit_depth) / (double)((1LL << bit_depth) - 1);
    double ymin, ymax, cmid, cmax;
    if (range == SILO_RANGE_LIMITED) {
        ymin = (16.0 / 256.0) * scale;
        ymax = (235.0 / 256.0) * scale;
        cmid = (128.0 / 256.0) * scale;
        cmax = (240.0 / 256.0) * scale;
    } else {
        ymin = 0.0;
        ymax = 1.0;
        cmid = (128.0 / 256.0) * scale;
        cmax = 1.0;
    }

    double ymul = 1.0 / (ymax - ymin);
    double cmul = 0.5 / (cmax - cmid);
    double mul[3] = {ymul, cmul, cmul};
    double blk[3] = {ymin, cmid, cmid};

    for (int i = 0; i < 3; i++) {
        out_c[i] = 0.0f;
        for (int j = 0; j < 3; j++) {
            out_m[i][j] = (float)(m[i][j] * mul[j]);
            out_c[i] -= (float)(out_m[i][j] * blk[j]);
        }
    }
}

static void build_rgb_to_ycbcr(SiloMatrix mat, SiloRange range, int bit_depth,
                               float out_m[3][3], float out_c[3])
{
    float kr = 0.2126f, kb = 0.0722f;
    if (mat == SILO_MAT_BT2020NC) {
        kr = 0.2627f;
        kb = 0.0593f;
    }
    float kg = 1.0f - kr - kb;

    /* RGB [0,1] -> Y [0,1], Cb/Cr [-0.5, 0.5] */
    float m[3][3] = {
        { kr,                          kg,                          kb},
        {-0.5f * kr / (1.0f - kb),    -0.5f * kg / (1.0f - kb),     0.5f},
        { 0.5f,                       -0.5f * kg / (1.0f - kr),    -0.5f * kb / (1.0f - kr)},
    };

    double maxv = (double)((1LL << bit_depth) - 1);
    double yscale, yoff, cscale, coff;
    if (range == SILO_RANGE_LIMITED) {
        double shift = (double)(1LL << (bit_depth - 8));
        yscale = (219.0 * shift) / maxv;
        yoff   = (16.0 * shift) / maxv;
        cscale = (224.0 * shift) / maxv;
        coff   = (128.0 * shift) / maxv;
    } else {
        double shift = (double)(1LL << (bit_depth - 8));
        yscale = 1.0;
        yoff   = 0.0;
        cscale = 1.0;
        coff   = (128.0 * shift) / maxv;
    }

    double sc[3] = {yscale, cscale, cscale};
    double of[3] = {yoff, coff, coff};
    for (int i = 0; i < 3; i++) {
        out_c[i] = (float)of[i];
        for (int j = 0; j < 3; j++) {
            out_m[i][j] = (float)(m[i][j] * sc[i]);
        }
    }
}

/* An RPU whose curves pass every code value through and whose matrices are plain
 * BT.2020 PQ decodes to the base layer itself. Profile 8.1 files are usually
 * this: only the per-scene brightness (L1) differs from HDR10. The RPU stores
 * these values as binary fractions that floats hold exactly, so any difference
 * is a real colour change and has to be applied. */
bool silo_dovi_is_bt2020_pq(const SiloFrameColorDesc *desc)
{
    static const float ycc[3][3] = {
        { 9574.0f / 8192.0f,      0.0f,            13802.0f / 8192.0f },
        { 9574.0f / 8192.0f, -1540.0f / 8192.0f,  -5348.0f / 8192.0f },
        { 9574.0f / 8192.0f, 17610.0f / 8192.0f,       0.0f          },
    };
    static const float lms[3][3] = {
        { 7222.0f / 16384.0f,  8771.0f / 16384.0f,   390.0f / 16384.0f },
        { 2654.0f / 16384.0f, 12430.0f / 16384.0f,  1300.0f / 16384.0f },
        {    0.0f,              422.0f / 16384.0f, 15962.0f / 16384.0f },
    };
    static const float offset[3] = { 0.0625f, 0.5f, 0.5f };
    const SiloDoviParams *dv = &desc->dovi;

    if (desc->src_trc != SILO_TRC_PQ || desc->src_prim != SILO_PRIM_BT2020 ||
        desc->src_matrix != SILO_MAT_BT2020NC || desc->src_range != SILO_RANGE_LIMITED ||
        dv->bl_full_range)
        return false;
    for (int i = 0; i < 3; i++) {
        if (dv->ycc_to_rgb_offset[i] != offset[i])
            return false;
        for (int j = 0; j < 3; j++) {
            if (dv->ycc_to_rgb[i][j] != ycc[i][j] || dv->rgb_to_lms[i][j] != lms[i][j])
                return false;
        }
        const SiloDoviComp *comp = &dv->comp[i];
        if (comp->num_pivots < 2 || comp->pivots[0] > 0.0f ||
            comp->pivots[comp->num_pivots - 1] < 1.0f - 1e-6f)
            return false;
        for (int s = 0; s < comp->num_pivots - 1; s++) {
            const float *k = comp->poly_coeffs[s];
            if (comp->method[s] != 0 || k[0] != 0.0f || k[1] != 1.0f || k[2] != 0.0f)
                return false;
        }
    }
    return true;
}

void silo_color_resolve(SiloColorState *st,
                        const SiloFrameColorDesc *desc,
                        SiloColorResolved *r)
{
    memset(r, 0, sizeof(*r));

    const int bit_depth = desc->src_bit_depth > 0 ? desc->src_bit_depth : 10;
    const bool dovi_active = desc->apply_dovi && desc->dovi.active;
    /* All single-layer Dolby Vision RPUs (Profile 5 & Profile 8 with disable_residual_flag)
     * decode via RPU reshaping + ycc_to_rgb + PQ EOTF + dovi_lms2rgb * rgb_to_lms -> BT.2020. */
    const bool dovi_ipt = dovi_active && !silo_dovi_is_bt2020_pq(desc);

    r->src_trc = dovi_ipt ? SILO_TRC_DOVI_IPT : desc->src_trc;
    r->src_is_dovi_ipt = dovi_ipt ? 1 : 0;
    r->dovi_active = dovi_active ? 1 : 0;
    r->gamut_mode = desc->gamut_mode;
    r->dst_trc = desc->dst_trc;

    /* Source container primaries (Dolby Vision always decodes to BT.2020) */
    SiloPrimaries src_prim = dovi_ipt ? SILO_PRIM_BT2020 : desc->src_prim;
    SiloPrimaries dst_prim = desc->dst_prim;
    SiloPrimariesXY src_prim_xy = get_primaries_xy(src_prim);
    SiloPrimariesXY dst_prim_xy = get_primaries_xy(dst_prim);
    /* Mastering display primaries (e.g. P3-D65 inside BT.2020) drive perceptual gamut
     * mapping and HDR10+ maxRGB luminance estimation, matching libplacebo src.hdr.prim. */
    SiloPrimariesXY gamut_src_xy = (!dovi_active && desc->has_mdcv_primaries && primaries_xy_valid(desc->mdcv_prim))
                                 ? desc->mdcv_prim : src_prim_xy;

    /* LMS / IPT matrices: src_rgb_to_lms uses container primaries; src_lms_to_rgb uses gamut_src_xy */
    compute_ipt_rgb2lms_xy(src_prim_xy, r->src_rgb_to_lms);
    float gamut_src_r2l[3][3];
    compute_ipt_rgb2lms_xy(gamut_src_xy, gamut_src_r2l);
    mat3_invert(r->src_lms_to_rgb, gamut_src_r2l);
    compute_ipt_rgb2lms_xy(dst_prim_xy, r->dst_rgb_to_lms);
    mat3_invert(r->dst_lms_to_rgb, r->dst_rgb_to_lms);

    float src_rgb2xyz[3][3];
    compute_rgb2xyz_xy(src_prim_xy, src_rgb2xyz);
    r->src_luma_coeffs[0] = src_rgb2xyz[1][0];
    r->src_luma_coeffs[1] = src_rgb2xyz[1][1];
    r->src_luma_coeffs[2] = src_rgb2xyz[1][2];

    float gamut_rgb2xyz[3][3];
    compute_rgb2xyz_xy(gamut_src_xy, gamut_rgb2xyz);
    float gamut_luma_coeffs[3] = {gamut_rgb2xyz[1][0], gamut_rgb2xyz[1][1], gamut_rgb2xyz[1][2]};

    /* Input decode matrix */
    if (dovi_ipt) {
        double scale = (double)(1LL << bit_depth) / (double)((1LL << bit_depth) - 1);
        r->dovi = desc->dovi;
        /* Detect whether any component uses MMR (for fast shader specialization) */
        r->dovi.has_mmr = 0;
        for (int c = 0; c < 3; c++) {
            for (int s = 0; s < r->dovi.comp[c].num_pivots - 1; s++) {
                if (r->dovi.comp[c].method[s] != 0)
                    r->dovi.has_mmr = 1;
            }
        }
        /* DV RPU matrix already includes levels normalization; respect bit-scaled offset (libplacebo colorspace.c:1785) */
        for (int i = 0; i < 3; i++) {
            r->yuv_to_rgb_offset[i] = 0.0f;
            for (int j = 0; j < 3; j++) {
                r->yuv_to_rgb[i][j] = desc->dovi.ycc_to_rgb[i][j];
                r->yuv_to_rgb_offset[i] -= (float)((double)desc->dovi.ycc_to_rgb[i][j] *
                                                   (double)desc->dovi.ycc_to_rgb_offset[j] * scale);
            }
        }
        /* DV linear LMS -> BT.2020 linear RGB (clamped >= 0 before src_rgb_to_lms, matching libplacebo) */
        mat3_mul(r->dovi_lms_to_bt2020, k_dovi_lms2rgb, desc->dovi.rgb_to_lms);
    } else {
        build_ycbcr_to_rgb(desc->src_matrix, desc->src_range, bit_depth,
                           r->yuv_to_rgb, r->yuv_to_rgb_offset);
    }

    /* Tight LUT domain: pack limited-range YCbCr tightly into [0.05..0.95] (+11%/axis density),
     * while keeping full-range & Dolby Vision on [0.0..1.0]. */
    if (!dovi_ipt && desc->src_range == SILO_RANGE_LIMITED) {
        r->lut_min[0] = 0.05f; r->lut_max[0] = 0.95f;
        r->lut_min[1] = 0.05f; r->lut_max[1] = 0.95f;
        r->lut_min[2] = 0.05f; r->lut_max[2] = 0.95f;
    } else {
        r->lut_min[0] = 0.0f; r->lut_max[0] = 1.0f;
        r->lut_min[1] = 0.0f; r->lut_max[1] = 1.0f;
        r->lut_min[2] = 0.0f; r->lut_max[2] = 1.0f;
    }
    for (int i = 0; i < 3; i++) {
        r->lut_scale[i] = 1.0f / (r->lut_max[i] - r->lut_min[i]);
        r->lut_offset[i] = -r->lut_min[i] * r->lut_scale[i];
    }

    /* Output encode matrix (8-bit SDR target) */
    build_rgb_to_ycbcr(desc->dst_matrix, desc->dst_range, 8,
                       r->rgb_to_yuv, r->rgb_to_yuv_offset);

    /* Destination display range (203 nits, 1000:1 contrast -> 0.203 nits black) */
    float dst_max_nits = SILO_SDR_WHITE_NITS;
    float dst_min_nits = SILO_SDR_WHITE_NITS / SILO_SDR_CONTRAST;
    r->dst_max_norm = 1.0f;
    r->dst_min_norm = 1.0f / SILO_SDR_CONTRAST;

    float lb = powf(r->dst_min_norm, 1.0f / 2.4f);
    float lw = powf(r->dst_max_norm, 1.0f / 2.4f);
    r->bt1886_inv_a = 1.0f / powf(lw - lb, 2.4f);
    r->bt1886_b = lb / (lw - lb);

    /* Resolve nominal source min / max / avg luminance (matches pl_color_space_nominal_luma_ex
     * and pl_color_space_infer_map).
     *
     * Critically: HLG is scene-referred and black-scaled in ITU-R BT.2100 / libplacebo, so
     * when no explicit MDCV min_luma is tagged, HLG inherits dst_min_nits (203/1000 = 0.203 nits),
     * giving black-lift beta = sqrt(3 * (0.203 / peak)^(1/gamma)) ~= 0.050121 at 1000 nits.
     * PQ / Dolby Vision are display-referred and always scale down to absolute black (1e-6 nits). */
    float dst_min_pq = nits_to_pq(dst_min_nits);
    float dst_max_pq = nits_to_pq(dst_max_nits);

    const float hdr_min_pq = nits_to_pq(SILO_HDR_BLACK_NITS);
    float src_min_pq = (r->src_trc == SILO_TRC_HLG) ? dst_min_pq : hdr_min_pq;
    float src_max_pq = 0.0f;
    float src_avg_pq = 0.0f;

    if (desc->peak_override_nits > 0.0f) {
        src_max_pq = nits_to_pq(desc->peak_override_nits);
    } else {
        /* 1. Static HDR10 metadata (prefer MDCV max_luminance, fallback to MaxCLL, matching libplacebo) */
        float static_max_nits = desc->mdcv_max_nits > 0.0f ? desc->mdcv_max_nits : desc->max_cll_nits;
        if (static_max_nits > 0.0f)
            src_max_pq = nits_to_pq(static_max_nits);
        if (desc->mdcv_min_nits > 0.0f && r->src_trc != SILO_TRC_PQ && !dovi_ipt)
            src_min_pq = nits_to_pq(desc->mdcv_min_nits);

        /* 2. HDR10+ dynamic metadata */
        if (desc->apply_hdr10p && desc->hdr10p.active) {
            float maxscl = fmaxf(desc->hdr10p.scene_max[0],
                                 fmaxf(desc->hdr10p.scene_max[1], desc->hdr10p.scene_max[2]));
            if (maxscl > 0.0f) {
                float max_luma = gamut_luma_coeffs[0] * desc->hdr10p.scene_max[0] +
                                 gamut_luma_coeffs[1] * desc->hdr10p.scene_max[1] +
                                 gamut_luma_coeffs[2] * desc->hdr10p.scene_max[2];
                float coef = max_luma / maxscl;
                src_max_pq = nits_to_pq(max_luma);
                if (desc->hdr10p.scene_avg > 0.0f)
                    src_avg_pq = nits_to_pq(coef * desc->hdr10p.scene_avg);
            }
        }

        /* 3. Dolby Vision static source_max_pq and dynamic L1 CIE Y metadata */
        if (dovi_active) {
            if (desc->dovi.source_max_pq > 0.0f)
                src_max_pq = desc->dovi.source_max_pq;
            if (desc->dovi.l1_max_pq > 0.0f) {
                src_max_pq = desc->dovi.l1_max_pq;
                if (desc->dovi.l1_avg_pq > 0.0f)
                    src_avg_pq = desc->dovi.l1_avg_pq;
            }
        }
    }

    if (src_max_pq <= hdr_min_pq || src_max_pq > 1.0f)
        src_max_pq = 0.0f;
    if (src_max_pq <= 0.0f) {
        if (r->src_trc == SILO_TRC_HLG)
            src_max_pq = nits_to_pq(SILO_HLG_PEAK_NITS);
        else if (r->src_trc == SILO_TRC_PQ || dovi_ipt)
            src_max_pq = nits_to_pq(10000.0f);
        else
            src_max_pq = nits_to_pq(SILO_SDR_WHITE_NITS);
    }

    /* PQ & DV always scale down to absolute black */
    if (r->src_trc == SILO_TRC_PQ || dovi_ipt)
        src_min_pq = hdr_min_pq;

    /* Constrain input peak >= SDR white */
    src_max_pq = fmaxf(src_max_pq, dst_max_pq);
    if (src_avg_pq > 0.0f)
        src_avg_pq = clampf(src_avg_pq, src_min_pq, src_max_pq);

    /* HLG system gamma & black lift (exact BT.2100 / libplacebo) */
    float hlg_peak_nits = (r->src_trc == SILO_TRC_HLG) ? pq_to_nits(src_max_pq) : SILO_HLG_PEAK_NITS;
    r->hlg_peak_norm = hlg_peak_nits / SILO_SDR_WHITE_NITS;
    r->hlg_gamma = fmaxf(1.2f + 0.42f * log10f(fmaxf(hlg_peak_nits / SILO_HLG_PEAK_NITS, 1e-4f)), 1.0f);
    float hlg_min_norm = pq_to_nits(src_min_pq) / SILO_SDR_WHITE_NITS;
    r->hlg_black_lift = sqrtf(3.0f * powf(fmaxf(hlg_min_norm / fmaxf(r->hlg_peak_norm, 1e-6f), 0.0f),
                                          1.0f / r->hlg_gamma));

    r->tm_input_min_pq = src_min_pq;
    r->tm_input_max_pq = src_max_pq;
    r->tm_output_min_pq = dst_min_pq;
    r->tm_output_max_pq = dst_max_pq;
    float lut_range = fmaxf(src_max_pq - src_min_pq, 1e-6f);
    r->tm_lut_scale = 1.0f / lut_range;
    r->tm_lut_offset = -src_min_pq / lut_range;

    r->need_tone_map = (desc->curve != SILO_TM_NONE) && (src_max_pq > dst_max_pq + 1e-4f || fabsf(src_min_pq - dst_min_pq) > 1e-4f);
    r->need_gamut_map = (desc->gamut_mode != SILO_GAMUT_CLIP) && !primaries_xy_equal(gamut_src_xy, dst_prim_xy);

    if (r->need_tone_map) {
        generate_eetf_lut(r->eetf_lut, desc->curve, desc->curve_param,
                          src_min_pq, src_max_pq, src_avg_pq,
                          dst_min_pq, dst_max_pq,
                          desc->apply_hdr10p ? &desc->hdr10p : NULL);
    } else {
        for (int i = 0; i < SILO_EETF_LUT_SIZE; i++) {
            float u = (float)i / (float)(SILO_EETF_LUT_SIZE - 1);
            r->eetf_lut[i] = mixf(src_min_pq, src_max_pq, u);
        }
    }

    r->gamut_min_pq = dst_min_pq;
    r->gamut_max_pq = dst_max_pq;
    r->gamut_min_rgb = pq_eotf_10k(dst_min_pq) - 1e-6f;
    r->gamut_max_rgb = pq_eotf_10k(dst_max_pq) + 1e-6f;
    r->perceptual_deadzone = 0.30f;
    r->perceptual_strength = 0.80f;
    r->softclip_knee = 0.70f;

    if (r->need_gamut_map) {
        build_perceptual_hue_table(st, gamut_src_xy, dst_prim, dst_min_pq, dst_max_pq);
        memcpy(r->hue_max_c, st->hue_max_c, sizeof(r->hue_max_c));
    }

    /* Deterministic hash over everything after `hash` field */
    r->_pad = 0;
    r->hash = fnv1a_hash((const uint8_t *)r + sizeof(r->hash), sizeof(*r) - sizeof(r->hash));
}

uint64_t silo_color_rehash(SiloColorResolved *r)
{
    r->_pad = 0;
    r->hash = fnv1a_hash((const uint8_t *)r + sizeof(r->hash), sizeof(*r) - sizeof(r->hash));
    return r->hash;
}

static inline float eval_eetf_lut(const SiloColorResolved *r, float x_pq)
{
    float u = clampf(x_pq * r->tm_lut_scale + r->tm_lut_offset, 0.0f, 1.0f);
    float f = u * (float)(SILO_EETF_LUT_SIZE - 1);
    int idx = (int)f;
    if (idx >= SILO_EETF_LUT_SIZE - 1)
        return r->eetf_lut[SILO_EETF_LUT_SIZE - 1];
    float frac = f - (float)idx;
    return mixf(r->eetf_lut[idx], r->eetf_lut[idx + 1], frac);
}

static inline float eval_hue_max_c(const SiloColorResolved *r, float hue)
{
    /* hue in [-pi, pi] */
    float u = hue * (0.5f / (float)M_PI) + 0.5f;
    u = u - floorf(u);
    float f = u * (float)(SILO_HUE_LUT_SIZE - 1);
    int idx = (int)f;
    if (idx >= SILO_HUE_LUT_SIZE - 1)
        return r->hue_max_c[SILO_HUE_LUT_SIZE - 1];
    float frac = f - (float)idx;
    return mixf(r->hue_max_c[idx], r->hue_max_c[idx + 1], frac);
}

static inline float softclip_val(float value, float source, float target, float knee)
{
    if (target <= 0.0f)
        return 0.0f;
    float peak = source / target;
    float x = fminf(value / target, peak);
    if (x <= knee || peak <= 1.0f)
        return value;
    float a = -knee * knee * (peak - 1.0f) / fmaxf(knee * knee - 2.0f * knee + peak, 1e-6f);
    float b = (knee * knee - 2.0f * knee * peak + peak) / fmaxf(peak - 1.0f, 1e-6f);
    float sc = (b * b + 2.0f * b * knee + knee * knee) / fmaxf(b - a, 1e-6f);
    return sc * (x + a) / fmaxf(x + b, 1e-6f) * target;
}

static void eval_dovi_reshape(const SiloDoviParams *dv, float sig[3])
{
    float in[3] = {
        clampf(sig[0], 0.0f, 1.0f),
        clampf(sig[1], 0.0f, 1.0f),
        clampf(sig[2], 0.0f, 1.0f),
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
            /* Polynomial: c0 + s * (c1 + s * c2) */
            out = (comp->poly_coeffs[seg][2] * s + comp->poly_coeffs[seg][1]) * s +
                  comp->poly_coeffs[seg][0];
        } else {
            /* MMR up to order 3 */
            int order = comp->mmr_order[seg];
            float r0 = in[0], r1 = in[1], r2 = in[2];
            float rr[4] = {r0 * r1, r0 * r2, r1 * r2, r0 * r1 * r2};
            float v0 = r0, v1 = r1, v2 = r2;
            float w0 = rr[0], w1 = rr[1], w2 = rr[2], w3 = rr[3];
            out = comp->mmr_constant[seg];
            for (int j = 0; j < order && j < 3; j++) {
                const float *mc = comp->mmr_coeffs[seg][j];
                out += mc[0] * v0 + mc[1] * v1 + mc[2] * v2 +
                       mc[3] * w0 + mc[4] * w1 + mc[5] * w2 + mc[6] * w3;
                v0 *= r0; v1 *= r1; v2 *= r2;
                w0 *= rr[0]; w1 *= rr[1]; w2 *= rr[2]; w3 *= rr[3];
            }
        }
        sig[c] = clampf(out, comp->pivots[0], comp->pivots[comp->num_pivots - 1]);
    }
}

void silo_color_eval_ycbcr(const SiloColorResolved *r,
                           float y_in, float cb_in, float cr_in,
                           float *y_out, float *cb_out, float *cr_out)
{
    float sig[3] = {y_in, cb_in, cr_in};
    float lms10k[3];

    if (r->src_is_dovi_ipt) {
        /* Dolby Vision Profile 5: reshape -> ycc_to_rgb (gives LMS_PQ) -> PQ EOTF -> fused LMS matrix */
        eval_dovi_reshape(&r->dovi, sig);
        float lmspq_dv[3];
        mat3_apply(r->yuv_to_rgb, sig, lmspq_dv);
        lmspq_dv[0] += r->yuv_to_rgb_offset[0];
        lmspq_dv[1] += r->yuv_to_rgb_offset[1];
        lmspq_dv[2] += r->yuv_to_rgb_offset[2];

        float lms_dv[3] = {
            pq_eotf_10k(lmspq_dv[0]),
            pq_eotf_10k(lmspq_dv[1]),
            pq_eotf_10k(lmspq_dv[2]),
        };
        /* Convert DV LMS -> BT.2020 linear RGB, clamp >= 0 (matching libplacebo), then -> IPT LMS */
        float rgb_bt2020[3];
        mat3_apply(r->dovi_lms_to_bt2020, lms_dv, rgb_bt2020);
        rgb_bt2020[0] = fmaxf(rgb_bt2020[0], 0.0f);
        rgb_bt2020[1] = fmaxf(rgb_bt2020[1], 0.0f);
        rgb_bt2020[2] = fmaxf(rgb_bt2020[2], 0.0f);
        mat3_apply(r->src_rgb_to_lms, rgb_bt2020, lms10k);
    } else {
        /* Standard YCbCr -> non-linear R'G'B' */
        float rgb_nl[3];
        mat3_apply(r->yuv_to_rgb, sig, rgb_nl);
        rgb_nl[0] += r->yuv_to_rgb_offset[0];
        rgb_nl[1] += r->yuv_to_rgb_offset[1];
        rgb_nl[2] += r->yuv_to_rgb_offset[2];

        float rgb10k[3];
        if (r->src_trc == SILO_TRC_PQ) {
            rgb10k[0] = pq_eotf_10k(rgb_nl[0]);
            rgb10k[1] = pq_eotf_10k(rgb_nl[1]);
            rgb10k[2] = pq_eotf_10k(rgb_nl[2]);
        } else if (r->src_trc == SILO_TRC_HLG) {
            /* ITU-R BT.2100 HLG OETF^-1 + scene-referred OOTF */
            const float b = r->hlg_black_lift;
            const float scale_b = 1.0f - b;
            float e[3];
            for (int c = 0; c < 3; c++) {
                float v = scale_b * fmaxf(rgb_nl[c], 0.0f) + b;
                if (v <= 0.5f)
                    e[c] = 4.0f * v * v;
                else
                    e[c] = expf((v - HLG_C) / HLG_A) + HLG_B;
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
            /* BT.709 / SDR input -> 10k-normalized */
            const float sdr_to_10k = SILO_SDR_WHITE_NITS / 10000.0f;
            for (int c = 0; c < 3; c++) {
                float v = clampf(rgb_nl[c], 0.0f, 1.0f);
                rgb10k[c] = powf(v, 2.4f) * sdr_to_10k;
            }
        }
        mat3_apply(r->src_rgb_to_lms, rgb10k, lms10k);
    }

    /* Convert LMS (10k-normalized) -> IPT */
    float lmspq[3] = {
        pq_oetf_10k(lms10k[0]),
        pq_oetf_10k(lms10k[1]),
        pq_oetf_10k(lms10k[2]),
    };
    float ipt[3];
    mat3_apply(k_lms2ipt, lmspq, ipt);

    /* Tone mapping in IPT intensity + exact libplacebo gamut-volume desaturation */
    if (r->need_tone_map) {
        float i_orig = ipt[0];
        float i_new = eval_eetf_lut(r, i_orig);
        ipt[0] = i_new;

        float h_orig = ((i_orig - 6.0f) * i_orig + 9.0f) * i_orig;
        float h_new = ((i_new - 6.0f) * i_new + 9.0f) * i_new;
        float sat = 1.0f;
        if (i_new > 1e-6f && h_orig > 1e-6f)
            sat = fminf(i_orig / i_new, h_new / h_orig);
        else if (i_new <= 1e-6f)
            sat = 0.0f;
        ipt[1] *= sat;
        ipt[2] *= sat;
    }

    /* Perceptual gamut mapping (matches libplacebo pl_gamut_map_perceptual) */
    float dst_rgb10k[3];
    if (r->need_gamut_map && r->gamut_mode == SILO_GAMUT_PERCEPTUAL) {
        float C = sqrtf(ipt[1] * ipt[1] + ipt[2] * ipt[2]);
        float h = atan2f(ipt[2], ipt[1]);
        float maxC = eval_hue_max_c(r, h);

        /* Saturation-mapped target IPT: interpret src-gamut RGB coordinates as dst-gamut RGB */
        float src_rgb[3], mapped[3];
        ipt_to_rgb10k(r->src_lms_to_rgb, ipt, src_rgb);
        rgb10k_to_ipt(r->dst_rgb_to_lms, src_rgb, mapped);

        float k = smoothstepf(r->perceptual_deadzone, 1.0f, C / maxC) * r->perceptual_strength;
        ipt[0] = mixf(ipt[0], mapped[0], k);
        ipt[1] = mixf(ipt[1], mapped[1], k);
        ipt[2] = mixf(ipt[2], mapped[2], k);

        ipt_to_rgb10k(r->dst_lms_to_rgb, ipt, dst_rgb10k);
        float maxRGB = fmaxf(dst_rgb10k[0], fmaxf(dst_rgb10k[1], dst_rgb10k[2]));
        for (int c = 0; c < 3; c++) {
            dst_rgb10k[c] = fmaxf(softclip_val(dst_rgb10k[c], maxRGB, r->gamut_max_rgb, r->softclip_knee),
                                  r->gamut_min_rgb);
        }
    } else {
        ipt_to_rgb10k(r->dst_lms_to_rgb, ipt, dst_rgb10k);
    }

    /* Rescale from 10k-normalized -> SDR-white-normalized [0..1] */
    const float k10k_to_sdr = 10000.0f / SILO_SDR_WHITE_NITS;
    float rgb_out[3];
    for (int c = 0; c < 3; c++) {
        float lin = dst_rgb10k[c] * k10k_to_sdr;
        if (r->dst_trc == SILO_OUT_TRC_BT1886) {
            /* Matches libplacebo PL_COLOR_TRC_BT_1886 (black-scaled) */
            float v = clampf(lin, 0.0f, 1.0f);
            rgb_out[c] = clampf(powf(v * r->bt1886_inv_a, 1.0f / 2.4f) - r->bt1886_b, 0.0f, 1.0f);
        } else if (r->dst_trc == SILO_OUT_TRC_BT709) {
            float v = clampf((lin - r->dst_min_norm) / (r->dst_max_norm - r->dst_min_norm), 0.0f, 1.0f);
            rgb_out[c] = (v < 0.018f) ? (4.5f * v) : (1.099f * powf(v, 0.45f) - 0.099f);
        } else if (r->dst_trc == SILO_OUT_TRC_SRGB) {
            float v = clampf((lin - r->dst_min_norm) / (r->dst_max_norm - r->dst_min_norm), 0.0f, 1.0f);
            rgb_out[c] = (v < 0.0031308f) ? (12.92f * v) : (1.055f * powf(v, 1.0f / 2.4f) - 0.055f);
        } else {
            float v = clampf((lin - r->dst_min_norm) / (r->dst_max_norm - r->dst_min_norm), 0.0f, 1.0f);
            rgb_out[c] = powf(v, 1.0f / 2.2f);
        }
    }

    /* Encode output RGB -> output YCbCr [0..1] */
    float yuv[3];
    mat3_apply(r->rgb_to_yuv, rgb_out, yuv);
    *y_out  = clampf(yuv[0] + r->rgb_to_yuv_offset[0], 0.0f, 1.0f);
    *cb_out = clampf(yuv[1] + r->rgb_to_yuv_offset[1], 0.0f, 1.0f);
    *cr_out = clampf(yuv[2] + r->rgb_to_yuv_offset[2], 0.0f, 1.0f);
}

uint16_t silo_float_to_f16(float f)
{
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = (int)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;

    if (exp <= 0) {
        if (exp < -10)
            return (uint16_t)sign;
        mant = (mant | 0x800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x1000u) >> 13));
    } else if (exp >= 31) {
        return (uint16_t)(sign | 0x7BFFu);
    }
    /* Round to nearest even */
    uint32_t round_bit = 0x1000u;
    uint32_t rounded = mant + round_bit + ((mant >> 13) & 1u) - 1u;
    if (rounded >= 0x800000u) {
        rounded = 0;
        exp++;
        if (exp >= 31)
            return (uint16_t)(sign | 0x7BFFu);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (rounded >> 13));
}

void silo_color_build_lut3d_f32_slice(const SiloColorResolved *r,
                                      int ny, int nc, int y_start, int y_end,
                                      float *out_rgba)
{
    const float inv_y = 1.0f / (float)(ny - 1);
    const float inv_c = 1.0f / (float)(nc - 1);
    const float y0 = r->lut_min[0], y_span = r->lut_max[0] - r->lut_min[0];
    const float cb0 = r->lut_min[1], cb_span = r->lut_max[1] - r->lut_min[1];
    const float cr0 = r->lut_min[2], cr_span = r->lut_max[2] - r->lut_min[2];
    for (int iy = y_start; iy < y_end; iy++) {
        float y = y0 + ((float)iy * inv_y) * y_span;
        for (int icr = 0; icr < nc; icr++) {
            float cr = cr0 + ((float)icr * inv_c) * cr_span;
            for (int icb = 0; icb < nc; icb++) {
                float cb = cb0 + ((float)icb * inv_c) * cb_span;
                float oy, ocb, ocr;
                silo_color_eval_ycbcr(r, y, cb, cr, &oy, &ocb, &ocr);
                size_t idx = ((size_t)(iy * nc + icr) * (size_t)nc + (size_t)icb) * 4;
                out_rgba[idx + 0] = oy;
                out_rgba[idx + 1] = ocb;
                out_rgba[idx + 2] = ocr;
                out_rgba[idx + 3] = 0.0f;
            }
        }
    }
}

void silo_color_build_lut3d_f32(const SiloColorResolved *r,
                                int ny, int nc, float *out_rgba)
{
    silo_color_build_lut3d_f32_slice(r, ny, nc, 0, ny, out_rgba);
}

void silo_color_build_lut3d_f16(const SiloColorResolved *r,
                                int ny, int nc, uint16_t *out_rgba16f)
{
    const float inv_y = 1.0f / (float)(ny - 1);
    const float inv_c = 1.0f / (float)(nc - 1);
    const float y0 = r->lut_min[0], y_span = r->lut_max[0] - r->lut_min[0];
    const float cb0 = r->lut_min[1], cb_span = r->lut_max[1] - r->lut_min[1];
    const float cr0 = r->lut_min[2], cr_span = r->lut_max[2] - r->lut_min[2];
    for (int iy = 0; iy < ny; iy++) {
        float y = y0 + ((float)iy * inv_y) * y_span;
        for (int icr = 0; icr < nc; icr++) {
            float cr = cr0 + ((float)icr * inv_c) * cr_span;
            for (int icb = 0; icb < nc; icb++) {
                float cb = cb0 + ((float)icb * inv_c) * cb_span;
                float oy, ocb, ocr;
                silo_color_eval_ycbcr(r, y, cb, cr, &oy, &ocb, &ocr);
                size_t idx = ((size_t)(iy * nc + icr) * (size_t)nc + (size_t)icb) * 4;
                out_rgba16f[idx + 0] = silo_float_to_f16(oy);
                out_rgba16f[idx + 1] = silo_float_to_f16(ocb);
                out_rgba16f[idx + 2] = silo_float_to_f16(ocr);
                out_rgba16f[idx + 3] = 0;
            }
        }
    }
}

void silo_color_build_lut3d_u16_slice(const SiloColorResolved *r,
                                      int ny, int nc, int y_start, int y_end,
                                      uint16_t *out_rgba16)
{
    const float inv_y = 1.0f / (float)(ny - 1);
    const float inv_c = 1.0f / (float)(nc - 1);
    const float y0 = r->lut_min[0], y_span = r->lut_max[0] - r->lut_min[0];
    const float cb0 = r->lut_min[1], cb_span = r->lut_max[1] - r->lut_min[1];
    const float cr0 = r->lut_min[2], cr_span = r->lut_max[2] - r->lut_min[2];
    for (int iy = y_start; iy < y_end; iy++) {
        float y = y0 + ((float)iy * inv_y) * y_span;
        for (int icr = 0; icr < nc; icr++) {
            float cr = cr0 + ((float)icr * inv_c) * cr_span;
            for (int icb = 0; icb < nc; icb++) {
                float cb = cb0 + ((float)icb * inv_c) * cb_span;
                float oy, ocb, ocr;
                silo_color_eval_ycbcr(r, y, cb, cr, &oy, &ocb, &ocr);
                size_t idx = ((size_t)(iy * nc + icr) * (size_t)nc + (size_t)icb) * 4;
                out_rgba16[idx + 0] = (uint16_t)(clampf(oy, 0.0f, 1.0f) * 32767.0f + 0.5f);
                out_rgba16[idx + 1] = (uint16_t)(clampf(ocb, 0.0f, 1.0f) * 32767.0f + 0.5f);
                out_rgba16[idx + 2] = (uint16_t)(clampf(ocr, 0.0f, 1.0f) * 32767.0f + 0.5f);
                out_rgba16[idx + 3] = 0;
            }
        }
    }
}

void silo_color_build_lut3d_u16(const SiloColorResolved *r,
                                int ny, int nc, uint16_t *out_rgba16)
{
    silo_color_build_lut3d_u16_slice(r, ny, nc, 0, ny, out_rgba16);
}
