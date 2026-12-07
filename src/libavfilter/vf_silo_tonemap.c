/*
 * Silo CPU SIMD HDR-to-SDR tone-mapping filter (AVX-512 / AVX2 / ARM64 NEON / scalar).
 *
 * Uses the shared Silo perceptual IPT + BT.2408 color science core to build
 * cached Q15 3D YCbCr LUTs in parallel across slice threads, and evaluates
 * branchless tetrahedral interpolation with fused 4:2:0 chroma handling and
 * optional fused area/bilinear downscaling.
 *
 * Copyright (c) 2026 Silo Contributors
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

#define SILO_LUT_CACHE_SLOTS 16
#define SILO_AXIS_SHIFT      8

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

    /* Scratch per-thread line buffers for fused downscale/upscale */
    int max_threads;
    uint16_t *scale_buf;
    size_t scale_buf_stride;
} SiloTonemapContext;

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

/* ---- Parallel 3D LUT builder ---- */

typedef struct LutBuildTask {
    const SiloColorResolved *resolved;
    uint16_t *lut64;
    int ny;
    int nc;
} LutBuildTask;

static int build_lut_slice(AVFilterContext *ctx, void *arg, int jobnr, int nb_jobs)
{
    const LutBuildTask *t = (const LutBuildTask *)arg;
    const int y_start = (t->ny * jobnr) / nb_jobs;
    const int y_end   = (t->ny * (jobnr + 1)) / nb_jobs;
    if (y_start >= y_end)
        return 0;

    silo_color_build_lut3d_u16_slice(t->resolved, t->ny, t->nc, y_start, y_end, t->lut64);

    /*
     * Rescale Q15 [0..32767] -> exact 8.7 fixed-point [0..32640] (255 * 128)
     * in place while this slice is hot in L1/L2 cache.
     */
    const size_t plane_elems = (size_t)t->nc * (size_t)t->nc * 4;
    uint16_t *p = t->lut64 + (size_t)y_start * plane_elems;
    const size_t count = (size_t)(y_end - y_start) * plane_elems;
    for (size_t i = 0; i < count; i += 4) {
        p[i + 0] = (uint16_t)(((uint32_t)p[i + 0] * 32640u + 16383u) / 32767u);
        p[i + 1] = (uint16_t)(((uint32_t)p[i + 1] * 32640u + 16383u) / 32767u);
        p[i + 2] = (uint16_t)(((uint32_t)p[i + 2] * 32640u + 16383u) / 32767u);
        p[i + 3] = 0;
    }
    return 0;
}

static void resolve_lut_dims(const SiloTonemapOptions *opt, int *out_ny, int *out_nc)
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
        *out_ny = 65;
        *out_nc = 65;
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
    resolve_lut_dims(&s->opt, &ny, &nc);

    for (int i = 0; i < SILO_LUT_CACHE_SLOTS; i++) {
        SiloLutCacheEntry *e = &s->cache[i];
        if (e->valid && e->ny == ny && e->nc == nc && desc_matches(&e->desc, desc)) {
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

    for (int i = 0; i < SILO_LUT_CACHE_SLOTS; i++) {
        SiloLutCacheEntry *e = &s->cache[i];
        if (e->valid && e->ny == ny && e->nc == nc && e->hash == resolved.hash) {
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
        .resolved = &resolved,
        .lut64    = slot->lut64,
        .ny       = ny,
        .nc       = nc,
    };
    int nb_jobs = FFMIN(ny, ff_filter_get_nb_threads(ctx));
    if (nb_jobs < 1)
        nb_jobs = 1;
    ff_filter_execute(ctx, build_lut_slice, &task, NULL, nb_jobs);

    slot->valid     = 1;
    slot->hash      = resolved.hash;
    slot->last_used = ++s->lru_counter;
    slot->ny        = ny;
    slot->nc        = nc;
    slot->desc      = *desc;
    slot->resolved  = resolved;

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
    resolve_lut_dims(&s->opt, &ny, &nc);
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

    outlink->w = s->out_w;
    outlink->h = s->out_h;

    if (s->scaled && inlink->sample_aspect_ratio.num) {
        outlink->sample_aspect_ratio = av_mul_q(
            inlink->sample_aspect_ratio,
            (AVRational){ (int)((int64_t)s->in_w * s->out_h), (int)((int64_t)s->out_w * s->in_h) });
    } else {
        outlink->sample_aspect_ratio = inlink->sample_aspect_ratio;
    }

    av_freep(&s->scale_buf);
    if (s->scaled) {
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

    TonemapSliceTask task;
    task.s              = s;
    task.in             = in;
    task.out            = out;
    task.lut            = lut;
    task.in_fmt         = (enum AVPixelFormat)in->format;
    task.out_fmt        = (enum AVPixelFormat)out->format;
    task.topleft_chroma = (in->chroma_location == AVCHROMA_LOC_TOPLEFT) ? 1 : 0;
    compute_axis_map(&lut->resolved, lut->ny, lut->nc, desc.src_bit_depth, task.map);

    int nb_threads = ff_filter_get_nb_threads(ctx);
    if (nb_threads < 1)
        nb_threads = 1;
    int nb_jobs = s->scaled
        ? FFMIN(s->out_h >> 1, FFMIN(nb_threads, s->max_threads))
        : FFMIN(s->out_h >> 1, nb_threads * 4);
    if (nb_jobs < 1)
        nb_jobs = 1;

    ff_filter_execute(ctx, tonemap_slice, &task, NULL, nb_jobs);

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
