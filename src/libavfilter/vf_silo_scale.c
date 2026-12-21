/*
 * Silo high-speed CPU SIMD SDR scaling & 10-bit->8-bit dither filter
 * (AVX-512 / AVX2 / ARM64 NEON / scalar).
 *
 * Architecture:
 *   - Per-thread L1/L2-resident sliding horizontal ring buffer inside
 *     ff_filter_execute() slice workers (zero full-frame intermediate DRAM
 *     round-trip, zero H->V barrier synchronization).
 *   - Precomputed 1D Q14 weight tables with proper anti-aliased downscale
 *     support widening (rad = kernel_radius * max(scale, 1.0)) and exact
 *     4:2:0 chroma siting preservation (LEFT / CENTER / TOPLEFT).
 *   - AVX-512 (_mm512_madd_epi16 paired-tap vertical + horizontal), AVX2
 *     (_mm256_madd_epi16), ARM64 NEON (vmlal_s16), and bit-exact scalar fallback.
 *   - Native planar (yuv420p, yuv420p10le) and semi-planar (nv12, p010le)
 *     support with zero alignment-copy overhead and optional 4x4 Bayer dither.
 *   - Zero-copy passthrough when dimensions and pixel format already match.
 *
 * Copyright (c) 2026 Silo Contributors
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#include "config.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "libavutil/attributes.h"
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

#include "silo_scale_common.h"

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define SILO_SCALE_HAVE_X86 1
#define SILO_SCALE_AVX512 __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl")))
#define SILO_SCALE_AVX2   __attribute__((target("avx2")))
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define SILO_SCALE_HAVE_NEON 1
#endif

enum SiloScaleSimd {
    SILO_SCALE_SIMD_SCALAR = 0,
    SILO_SCALE_SIMD_AVX2,
    SILO_SCALE_SIMD_AVX512,
    SILO_SCALE_SIMD_NEON,
};

#if defined(SILO_SCALE_HAVE_X86)
typedef struct SiloScalePair {
    int16_t index[32];
    int16_t weight[32];
} SiloScalePair;
#endif

typedef struct SiloScalePlan1D {
#if defined(SILO_SCALE_HAVE_X86)
    SiloScalePair *packed;
    int pairs, pair_stride, span;
#endif
    int in_len;
    int out_len;
    int max_taps;   /* padded multiple of 8 (>= 8) */
    int safe_start; /* first o where start[o] >= 0 && start[o] + max_taps <= in_len */
    int safe_end;   /* one past last safe o */
    int *start;     /* [out_len] */
    int *count;     /* [out_len] */
    int16_t *w_q14; /* [out_len * max_taps], exact sum == 16384 per output pixel */
    int *indices;   /* [out_len * max_taps] clamped to [0..in_len-1] */
} SiloScalePlan1D;

typedef struct SiloScaleContext {
    const AVClass *class;

    int opt_w;
    int opt_h;
    int algo;
    char *format_str;
    int dither;        /* -1=auto (1 for 10->8, 0 for 8->8), 0=off, 1=on */
    int passthrough;   /* 1=zero-copy pass when 1:1 same format */
    int simd_override; /* -1=auto, 0=scalar, 1=avx2, 2=avx512, 3=neon */

    enum SiloScaleSimd simd;
    enum AVPixelFormat in_fmt;
    enum AVPixelFormat out_fmt;
    enum AVPixelFormat req_out_fmt;

    int in_w, in_h;
    int out_w, out_h;
    int in_cw, in_ch;
    int out_cw, out_ch;
    int is_scaled;
    int in_10bit;
    int in_p010;
    int in_semi;
    int out_semi;
    int effective_dither;

    SiloScalePlan1D *plan_hy;
    SiloScalePlan1D *plan_vy;
    SiloScalePlan1D *plan_hc;
    SiloScalePlan1D *plan_vc;
    int cur_src_w, cur_src_h;
    int cur_src_cw, cur_src_ch;
    int cur_crop_x_odd, cur_crop_y_odd;
    enum AVChromaLocation chroma_loc;

    /* Per-thread sliding ring buffer & scratch storage (pre-allocated before workers run) */
    int max_threads;
    int y_ring_h;
    int c_ring_h;
    size_t y_row_stride; /* padded int16_t elements per horizontal Y row */
    size_t c_row_stride; /* padded int16_t elements per horizontal U/V row */
    size_t tmp_src_stride; /* padded int16_t elements per unpacked source row */
    size_t thread_buf_elems;
    int16_t *thread_buf;
    size_t row_ptrs_per_thread;
    const int16_t **row_ptrs_buf;
    int *job_rets;
} SiloScaleContext;

/*
 * 4x4 ordered Bayer threshold table scaled to Q18 [8192 .. 253952], mean = 131072 (0.5 LSB).
 * Adding bayer[y&3][x&3] then arithmetic-shifting >> 18 implements exact ordered dithering.
 */
static const int32_t k_bayer4x4_q18[4][4] = {
    {   8192, 139264,  40960, 172032 },
    { 204800,  73728, 237568, 106496 },
    {  57344, 188416,  24576, 155648 },
    { 253952, 122880, 221184,  90112 },
};

/* 4x4 ordered Bayer table for 1:1 10-bit -> 8-bit conversion (Q2: shift >> 2).
 * Scale input by 16 first ((s10 * 16 + bayer_q6) >> 6): mean = 32 (0.5 LSB). */
static const uint16_t k_bayer4x4_q6[4][4] = {
    {  2, 34, 10, 42 },
    { 50, 18, 58, 26 },
    { 14, 46,  6, 38 },
    { 62, 30, 54, 22 },
};

static int next_pow2(int v)
{
    int p = 1;
    while (p < v)
        p <<= 1;
    return p;
}

static void plan1d_free(SiloScalePlan1D **pp)
{
    if (!pp || !*pp)
        return;
    SiloScalePlan1D *p = *pp;
    av_freep(&p->start);
    av_freep(&p->count);
    av_freep(&p->w_q14);
    av_freep(&p->indices);
#if defined(SILO_SCALE_HAVE_X86)
    av_freep(&p->packed);
#endif
    av_freep(pp);
}

#if defined(SILO_SCALE_HAVE_X86)
/* Each vpmaddwd lane computes two taps of one output. Permute the
 * samples into those pairs instead of horizontally reducing each pixel.
 * A 16-pixel block spans at most two registers for scales up to 3:1.
 * If the block advances a whole number of source pixels, every block
 * uses the same coefficients and relative indices. */
static void prepare_paired_taps(SiloScalePlan1D *p, double scale)
{
    int blocks = (p->safe_end - p->safe_start) / 16;
    int max_taps = 0, span = 0;

    if (!blocks || scale < 1.5 || scale > 3.0)
        return;
    if (scale * 16 == (int)(scale * 16))
        blocks = 1;
    for (int i = p->safe_start; i < p->safe_end; i++)
        max_taps = FFMAX(max_taps, p->count[i]);
    p->pairs = (max_taps + 1) / 2;
    p->pair_stride = blocks == 1 ? 0 : p->pairs;
    p->packed = av_calloc((size_t)blocks * p->pairs, sizeof(*p->packed));
    if (!p->packed)
        return; /* The original row kernel needs no extra storage. */

    for (int b = 0; b < blocks; b++) {
        int first = p->safe_start + b * 16;
        SiloScalePair *packed = p->packed + b * p->pairs;
        for (int i = 0; i < 16; i++) {
            int o = first + i;
            int offset = p->start[o] - p->start[first];
            span = FFMAX(span, offset + p->count[o]);
            for (int k = 0; k < p->count[o]; k++) {
                int lane = 2 * i + (k & 1);
                packed[k / 2].index[lane] = offset + k;
                packed[k / 2].weight[lane] = p->w_q14[(size_t)o * p->max_taps + k];
            }
        }
    }
    if (span > 64)
        av_freep(&p->packed);
    p->span = span <= 32 ? 32 : 64;
}
#endif

static SiloScalePlan1D *plan1d_create(int in_len, int out_len, double scale,
                                      enum SiloScaleAlgo algo, double shift)
{
    SiloScalePlan1D *p = av_mallocz(sizeof(*p));
    if (!p)
        return NULL;

    p->in_len  = in_len;
    p->out_len = out_len;

    const double fs     = fmax(scale, 1.0);
    const double inv_fs = 1.0 / fs;
    const double rad    = (double)silo_scale_kernel_radius(algo) * fs;

    int raw_max = 1;
    for (int o = 0; o < out_len; o++) {
        double c = ((double)o + 0.5) * scale - 0.5 + shift;
        int x0 = (int)ceil(c - rad);
        int x1 = (int)floor(c + rad);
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
    p->indices = av_calloc((size_t)out_len * (size_t)max_taps, sizeof(int));
    if (!p->start || !p->count || !p->w_q14 || !p->indices) {
        plan1d_free(&p);
        return NULL;
    }

    double *wtmp = av_malloc((size_t)max_taps * sizeof(double));
    if (!wtmp) {
        plan1d_free(&p);
        return NULL;
    }

    p->safe_start = out_len;
    p->safe_end   = 0;

    for (int o = 0; o < out_len; o++) {
        double c = ((double)o + 0.5) * scale - 0.5 + shift;
        int x0 = (int)ceil(c - rad);
        int x1 = (int)floor(c + rad);
        int cnt = x1 - x0 + 1;
        if (cnt < 1) {
            x0 = x1 = av_clip((int)llround(c), 0, in_len - 1);
            cnt = 1;
        }
        p->start[o] = x0;
        p->count[o] = cnt;

        int16_t *wq = p->w_q14 + (size_t)o * (size_t)max_taps;
        int *idx    = p->indices + (size_t)o * (size_t)max_taps;

        double wsum = 0.0;
        for (int k = 0; k < cnt; k++) {
            double w = silo_scale_kernel_weight(algo, (c - (double)(x0 + k)) * inv_fs);
            wtmp[k] = w;
            wsum += w;
            idx[k] = av_clip(x0 + k, 0, in_len - 1);
        }

        double inv_w = (fabs(wsum) > 1e-12) ? (1.0 / wsum) : 0.0;
        int sum_q = 0;
        int max_k = 0;
        double max_w = -1e18;
        for (int k = 0; k < cnt; k++) {
            double wn = wtmp[k] * inv_w;
            int q = (int)llround(wn * 16384.0);
            wq[k] = (int16_t)av_clip(q, -32768, 32767);
            sum_q += wq[k];
            if (wn > max_w) {
                max_w = wn;
                max_k = k;
            }
        }
        wq[max_k] = (int16_t)(wq[max_k] + (16384 - sum_q));
        for (int k = cnt; k < max_taps; k++) {
            wq[k]  = 0;
            idx[k] = av_clip(x1, 0, in_len - 1);
        }

        if (x0 >= 0 && x0 + max_taps <= in_len) {
            if (p->safe_start == out_len)
                p->safe_start = o;
            p->safe_end = o + 1;
        }
    }

    av_free(wtmp);
    if (p->safe_start > p->safe_end) {
        p->safe_start = out_len;
        p->safe_end   = out_len;
    }
    return p;
}

/* ==========================================================================
 * Source row unpacking to int16_t (handles u8, u10, P010>>6, NV12/P010 UV)
 * ========================================================================== */

static inline void unpack_u8_to_s16_scalar(const uint8_t *restrict src,
                                           int16_t *restrict dst, int len)
{
    for (int x = 0; x < len; x++)
        dst[x] = (int16_t)src[x];
}

static inline void unpack_p010_to_s16_scalar(const uint16_t *restrict src,
                                             int16_t *restrict dst, int len)
{
    for (int x = 0; x < len; x++)
        dst[x] = (int16_t)(src[x] >> 6);
}

static inline void deinterleave_nv12_to_s16_scalar(const uint8_t *restrict src_uv,
                                                   int16_t *restrict dst_u,
                                                   int16_t *restrict dst_v, int cw)
{
    for (int x = 0; x < cw; x++) {
        dst_u[x] = (int16_t)src_uv[x * 2 + 0];
        dst_v[x] = (int16_t)src_uv[x * 2 + 1];
    }
}

static inline void deinterleave_p010_uv_to_s16_scalar(const uint16_t *restrict src_uv,
                                                      int16_t *restrict dst_u,
                                                      int16_t *restrict dst_v, int cw)
{
    for (int x = 0; x < cw; x++) {
        dst_u[x] = (int16_t)(src_uv[x * 2 + 0] >> 6);
        dst_v[x] = (int16_t)(src_uv[x * 2 + 1] >> 6);
    }
}

#if defined(SILO_SCALE_HAVE_X86)
static SILO_SCALE_AVX512 void unpack_u8_to_s16_avx512(const uint8_t *restrict src,
                                                      int16_t *restrict dst, int len)
{
    int x = 0;
    for (; x + 32 <= len; x += 32) {
        __m256i v8 = _mm256_loadu_si256((const __m256i *)(src + x));
        _mm512_storeu_si512((__m512i *)(dst + x), _mm512_cvtepu8_epi16(v8));
    }
    for (; x < len; x++)
        dst[x] = (int16_t)src[x];
}

static SILO_SCALE_AVX512 void unpack_p010_to_s16_avx512(const uint16_t *restrict src,
                                                        int16_t *restrict dst, int len)
{
    int x = 0;
    for (; x + 32 <= len; x += 32) {
        __m512i v = _mm512_loadu_si512((const __m512i *)(src + x));
        _mm512_storeu_si512((__m512i *)(dst + x), _mm512_srli_epi16(v, 6));
    }
    for (; x < len; x++)
        dst[x] = (int16_t)(src[x] >> 6);
}

static SILO_SCALE_AVX512 void deinterleave_nv12_to_s16_avx512(const uint8_t *restrict src_uv,
                                                              int16_t *restrict dst_u,
                                                              int16_t *restrict dst_v, int cw)
{
    const __m512i mask_lo = _mm512_set1_epi16(0x00FF);
    int x = 0;
    for (; x + 32 <= cw; x += 32) {
        __m512i uv = _mm512_loadu_si512((const __m512i *)(src_uv + x * 2));
        _mm512_storeu_si512((__m512i *)(dst_u + x), _mm512_and_si512(uv, mask_lo));
        _mm512_storeu_si512((__m512i *)(dst_v + x), _mm512_srli_epi16(uv, 8));
    }
    for (; x < cw; x++) {
        dst_u[x] = (int16_t)src_uv[x * 2 + 0];
        dst_v[x] = (int16_t)src_uv[x * 2 + 1];
    }
}

static SILO_SCALE_AVX2 void unpack_u8_to_s16_avx2(const uint8_t *restrict src,
                                                  int16_t *restrict dst, int len)
{
    int x = 0;
    for (; x + 16 <= len; x += 16) {
        __m128i v8 = _mm_loadu_si128((const __m128i *)(src + x));
        _mm256_storeu_si256((__m256i *)(dst + x), _mm256_cvtepu8_epi16(v8));
    }
    for (; x < len; x++)
        dst[x] = (int16_t)src[x];
}

static SILO_SCALE_AVX2 void deinterleave_nv12_to_s16_avx2(const uint8_t *restrict src_uv,
                                                          int16_t *restrict dst_u,
                                                          int16_t *restrict dst_v, int cw)
{
    const __m256i mask_lo = _mm256_set1_epi16(0x00FF);
    int x = 0;
    for (; x + 16 <= cw; x += 16) {
        __m256i uv = _mm256_loadu_si256((const __m256i *)(src_uv + x * 2));
        _mm256_storeu_si256((__m256i *)(dst_u + x), _mm256_and_si256(uv, mask_lo));
        _mm256_storeu_si256((__m256i *)(dst_v + x), _mm256_srli_epi16(uv, 8));
    }
    for (; x < cw; x++) {
        dst_u[x] = (int16_t)src_uv[x * 2 + 0];
        dst_v[x] = (int16_t)src_uv[x * 2 + 1];
    }
}
#endif

/* ==========================================================================
 * Horizontal Pass: int16_t source -> Q4-of-8-bit signed int16_t
 *   8-bit input:  h_shift = 10, h_round = 512   (output = sample8 * 16)
 *   10-bit input: h_shift = 12, h_round = 2048  (output = sample10 * 4 = (sample10/4) * 16)
 * ========================================================================== */

static inline void scale_h_edge_scalar(const SiloScalePlan1D *restrict p,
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
        dst[o] = (int16_t)(acc >> h_shift);
    }
}

#if defined(SILO_SCALE_HAVE_X86)
/* Accumulate each group of four adjacent outputs before reducing the
 * lanes. The same layout covers wide filters on AVX2 and AVX-512. */
static SILO_SCALE_AVX2 inline __m256i scale_h_dot(const int16_t *src,
                                                 const int16_t *w, int mt)
{
    __m256i sum = _mm256_madd_epi16(_mm256_loadu_si256((const __m256i *)src),
                                    _mm256_loadu_si256((const __m256i *)w));
    int k = 16;
    for (; k + 16 <= mt; k += 16)
        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(
            _mm256_loadu_si256((const __m256i *)(src + k)),
            _mm256_loadu_si256((const __m256i *)(w + k))));
    if (k < mt) {
        __m128i tail = _mm_madd_epi16(_mm_loadu_si128((const __m128i *)(src + k)),
                                     _mm_loadu_si128((const __m128i *)(w + k)));
        sum = _mm256_add_epi32(sum, _mm256_zextsi128_si256(tail));
    }
    return sum;
}

static SILO_SCALE_AVX2 inline int scale_h_wide(const SiloScalePlan1D *p, const int16_t *src,
                                              int16_t *dst, int o, int mt, __m128i rnd, __m128i sh)
{
    for (; o + 4 <= p->safe_end; o += 4) {
        const int16_t *w = p->w_q14 + (size_t)o * mt;
        __m256i p0 = scale_h_dot(src + p->start[o],     w,          mt);
        __m256i p1 = scale_h_dot(src + p->start[o + 1], w + mt,     mt);
        __m256i p2 = scale_h_dot(src + p->start[o + 2], w + 2 * mt, mt);
        __m256i p3 = scale_h_dot(src + p->start[o + 3], w + 3 * mt, mt);
        __m256i s01 = _mm256_hadd_epi32(p0, p1);
        __m256i s23 = _mm256_hadd_epi32(p2, p3);
        __m256i s4 = _mm256_hadd_epi32(s01, s23);
        __m128i sum = _mm_add_epi32(_mm256_castsi256_si128(s4), _mm256_extracti128_si256(s4, 1));
        sum = _mm_sra_epi32(_mm_add_epi32(sum, rnd), sh);
        _mm_storel_epi64((__m128i *)(dst + o), _mm_packs_epi32(sum, sum));
    }
    return o;
}

static SILO_SCALE_AVX2 int scale_h_wide_rows(const SiloScalePlan1D *p, const int16_t *src,
                                            int16_t *dst, int o, __m128i rnd, __m128i sh)
{
    switch (p->max_taps) {
    case 24: return scale_h_wide(p, src, dst, o, 24, rnd, sh);
    case 32: return scale_h_wide(p, src, dst, o, 32, rnd, sh);
    case 40: return scale_h_wide(p, src, dst, o, 40, rnd, sh);
    default: return scale_h_wide(p, src, dst, o, p->max_taps, rnd, sh);
    }
}

static SILO_SCALE_AVX512 void scale_h_row_avx512(const SiloScalePlan1D *restrict p,
                                                 const int16_t *restrict src,
                                                 int16_t *restrict dst,
                                                 int h_shift, int h_round)
{
    const int mt = p->max_taps;
    const __m128i v_rnd = _mm_set1_epi32(h_round);
    const __m128i v_sh  = _mm_cvtsi32_si128(h_shift);

    scale_h_edge_scalar(p, src, dst, 0, p->safe_start, h_shift, h_round);

    int o = p->safe_start;
    if (p->packed) {
        const SiloScalePair *packed = p->packed;
        const __m512i round = _mm512_set1_epi32(h_round);
        for (; o + 16 <= p->safe_end && p->start[o] + p->span <= p->in_len; o += 16, packed += p->pair_stride) {
            const int16_t *block = src + p->start[o];
            __m512i lo = _mm512_loadu_si512(block);
            __m512i sum = round;
            if (p->span == 32) {
                for (int k = 0; k < p->pairs; k++) {
                    __m512i idx = _mm512_loadu_si512(packed[k].index);
                    __m512i wt = _mm512_loadu_si512(packed[k].weight);
                    __m512i pair = _mm512_permutexvar_epi16(idx, lo);
                    sum = _mm512_add_epi32(sum, _mm512_madd_epi16(pair, wt));
                }
            } else {
                __m512i hi = _mm512_loadu_si512(block + 32);
                for (int k = 0; k < p->pairs; k++) {
                    __m512i idx = _mm512_loadu_si512(packed[k].index);
                    __m512i wt = _mm512_loadu_si512(packed[k].weight);
                    __m512i pair = _mm512_permutex2var_epi16(lo, idx, hi);
                    sum = _mm512_add_epi32(sum, _mm512_madd_epi16(pair, wt));
                }
            }
            sum = _mm512_sra_epi32(sum, v_sh);
            _mm256_storeu_si256((__m256i *)(dst + o), _mm512_cvtsepi32_epi16(sum));
        }
    }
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
            sum = _mm_sra_epi32(_mm_add_epi32(sum, v_rnd), v_sh);
            _mm_storel_epi64((__m128i *)(dst + o), _mm_packs_epi32(sum, sum));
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
            sum = _mm_sra_epi32(_mm_add_epi32(sum, v_rnd), v_sh);
            _mm_storel_epi64((__m128i *)(dst + o), _mm_packs_epi32(sum, sum));
        }
    } else {
        o = scale_h_wide_rows(p, src, dst, o, v_rnd, v_sh);
    }

    if (o < p->safe_end)
        scale_h_edge_scalar(p, src, dst, o, p->safe_end, h_shift, h_round);
    scale_h_edge_scalar(p, src, dst, p->safe_end, p->out_len, h_shift, h_round);
}

static SILO_SCALE_AVX2 void scale_h_row_avx2(const SiloScalePlan1D *restrict p,
                                             const int16_t *restrict src,
                                             int16_t *restrict dst,
                                             int h_shift, int h_round)
{
    const int mt = p->max_taps;
    const __m128i v_rnd = _mm_set1_epi32(h_round);
    const __m128i v_sh  = _mm_cvtsi32_si128(h_shift);

    scale_h_edge_scalar(p, src, dst, 0, p->safe_start, h_shift, h_round);

    int o = p->safe_start;
    /* For a 3:2 reduction each group of four outputs advances six
     * samples. The second pair starts one or two samples after the
     * first. At 2:1 all eight pairs are already contiguous. */
    if (p->packed) {
        const int stride = p->start[o + 4] - p->start[o];
        /* The last pair starts two samples before the end of the taps.
         * Two overlapping 8-sample loads span 14 samples at 3:2. */
        const int span = (p->pairs - 1) * 2 + (stride == 6 ? 14 : 16);
        const int delta = p->start[o + 1] - p->start[o];
        const __m256i permute = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            0, 1, 2, 3, 2 * delta, 2 * delta + 1, 2 * delta + 2, 2 * delta + 3,
            6, 7, 8, 9, 2 * delta + 6, 2 * delta + 7, 2 * delta + 8, 2 * delta + 9));
        const __m256i round = _mm256_set1_epi32(h_round);
        for (; o + 8 <= p->safe_end && p->start[o] <= p->in_len - span; o += 8) {
            const int16_t *s = src + p->start[o];
            __m256i sum = round;
            if (stride == 6) {
                for (int k = 0; k < p->pairs; k++) {
                    const int16_t *sp = s + k * 2;
                    __m256i line = _mm256_set_m128i(_mm_loadu_si128((const __m128i *)(sp + 6)),
                                                    _mm_loadu_si128((const __m128i *)sp));
                    __m256i pairs = _mm256_shuffle_epi8(line, permute);
                    __m256i w = _mm256_loadu_si256((const __m256i *)p->packed[k].weight);
                    sum = _mm256_add_epi32(sum, _mm256_madd_epi16(pairs, w));
                }
            } else {
                for (int k = 0; k < p->pairs; k++) {
                    __m256i pairs = _mm256_loadu_si256((const __m256i *)(s + k * 2));
                    __m256i w = _mm256_loadu_si256((const __m256i *)p->packed[k].weight);
                    sum = _mm256_add_epi32(sum, _mm256_madd_epi16(pairs, w));
                }
            }
            sum = _mm256_sra_epi32(sum, v_sh);
            __m128i out = _mm_packs_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
            _mm_storeu_si128((__m128i *)(dst + o), out);
        }
    }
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
            sum = _mm_sra_epi32(_mm_add_epi32(sum, v_rnd), v_sh);
            _mm_storel_epi64((__m128i *)(dst + o), _mm_packs_epi32(sum, sum));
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
            sum = _mm_sra_epi32(_mm_add_epi32(sum, v_rnd), v_sh);
            _mm_storel_epi64((__m128i *)(dst + o), _mm_packs_epi32(sum, sum));
        }
    } else {
        o = scale_h_wide_rows(p, src, dst, o, v_rnd, v_sh);
    }

    if (o < p->safe_end)
        scale_h_edge_scalar(p, src, dst, o, p->safe_end, h_shift, h_round);
    scale_h_edge_scalar(p, src, dst, p->safe_end, p->out_len, h_shift, h_round);
}
#endif

#if defined(SILO_SCALE_HAVE_NEON)
static void scale_h_row_neon(const SiloScalePlan1D *restrict p,
                             const int16_t *restrict src,
                             int16_t *restrict dst,
                             int h_shift, int h_round)
{
    const int mt = p->max_taps;
    const int32x4_t v_rnd    = vdupq_n_s32(h_round);
    const int32x4_t v_neg_sh = vdupq_n_s32(-h_shift);

    scale_h_edge_scalar(p, src, dst, 0, p->safe_start, h_shift, h_round);

    int o = p->safe_start;
    for (; o + 4 <= p->safe_end; o += 4) {
        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
        int32x4_t a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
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
    if (o < p->safe_end)
        scale_h_edge_scalar(p, src, dst, o, p->safe_end, h_shift, h_round);
    scale_h_edge_scalar(p, src, dst, p->safe_end, p->out_len, h_shift, h_round);
}
#endif

static inline void scale_h_dispatch(enum SiloScaleSimd simd,
                                    const SiloScalePlan1D *restrict p,
                                    const int16_t *restrict src,
                                    int16_t *restrict dst,
                                    int h_shift, int h_round)
{
#if defined(SILO_SCALE_HAVE_X86)
    if (simd == SILO_SCALE_SIMD_AVX512) {
        scale_h_row_avx512(p, src, dst, h_shift, h_round);
        return;
    }
    if (simd == SILO_SCALE_SIMD_AVX2) {
        scale_h_row_avx2(p, src, dst, h_shift, h_round);
        return;
    }
#elif defined(SILO_SCALE_HAVE_NEON)
    if (simd == SILO_SCALE_SIMD_NEON) {
        scale_h_row_neon(p, src, dst, h_shift, h_round);
        return;
    }
#endif
    scale_h_edge_scalar(p, src, dst, 0, p->out_len, h_shift, h_round);
}

/* ==========================================================================
 * Vertical Pass: ring-buffered Q4 int16_t rows -> u8 output row (with optional
 * 4x4 Bayer dither), using 2-tap paired _mm512_madd_epi16 (32 MACs/cycle!)
 * ========================================================================== */

static inline void scale_v_row_scalar(const int16_t *const *restrict rows,
                                      const int16_t *restrict w, int cnt,
                                      int width, int oy, int do_dither,
                                      uint8_t *restrict dst, int ox_start)
{
    const int32_t *brow = k_bayer4x4_q18[oy & 3];
    for (int ox = ox_start; ox < width; ox++) {
        int32_t acc = do_dither ? brow[ox & 3] : 131072;
        for (int k = 0; k < cnt; k++)
            acc += (int32_t)rows[k][ox] * (int32_t)w[k];
        dst[ox] = av_clip_uint8(acc >> 18);
    }
}

#if defined(SILO_SCALE_HAVE_X86)
static SILO_SCALE_AVX512 void scale_v_row_avx512(const int16_t *const *restrict rows,
                                                 const int16_t *restrict w, int cnt,
                                                 int width, int oy, int do_dither,
                                                 uint8_t *restrict dst)
{
    __m512i v_rnd = _mm512_set1_epi32(131072);
    if (do_dither) {
        const int32_t *b = k_bayer4x4_q18[oy & 3];
        v_rnd = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)b));
    }
    const __m512i v_zero = _mm512_setzero_si512();
    const __m512i v_255  = _mm512_set1_epi32(255);

    /*
     * Paired-tap vertical accumulation via _mm512_madd_epi16 (32 pixels / iter):
     *   unpacklo_epi16(r0, r1) pairs pixels {0..3, 8..11, 16..19, 24..27}
     *   unpackhi_epi16(r0, r1) pairs pixels {4..7, 12..15, 20..23, 28..31}
     * Both halves preserve (x & 3) == {0,1,2,3} in every 128-bit lane, so v_rnd
     * (4x4 Bayer threshold) applies identically to acc_lo and acc_hi, and
     * _mm512_packus_epi32(acc_lo, acc_hi) restores linear 0..31 pixel order
     * without any cross-lane permute.
     */
    int ox = 0;
    for (; ox + 32 <= width; ox += 32) {
        __m512i acc_lo = v_rnd;
        __m512i acc_hi = v_rnd;
        int k = 0;
        for (; k + 1 < cnt; k += 2) {
            __m512i r0 = _mm512_loadu_si512((const __m512i *)(rows[k + 0] + ox));
            __m512i r1 = _mm512_loadu_si512((const __m512i *)(rows[k + 1] + ox));
            uint32_t wp = (uint32_t)(uint16_t)w[k + 0] | ((uint32_t)(uint16_t)w[k + 1] << 16);
            __m512i vw = _mm512_set1_epi32((int32_t)wp);
            __m512i p_lo = _mm512_unpacklo_epi16(r0, r1);
            __m512i p_hi = _mm512_unpackhi_epi16(r0, r1);
            acc_lo = _mm512_add_epi32(acc_lo, _mm512_madd_epi16(p_lo, vw));
            acc_hi = _mm512_add_epi32(acc_hi, _mm512_madd_epi16(p_hi, vw));
        }
        if (k < cnt) {
            __m512i r0 = _mm512_loadu_si512((const __m512i *)(rows[k] + ox));
            __m512i z  = _mm512_setzero_si512();
            __m512i vw = _mm512_set1_epi32((int32_t)(uint16_t)w[k]);
            __m512i p_lo = _mm512_unpacklo_epi16(r0, z);
            __m512i p_hi = _mm512_unpackhi_epi16(r0, z);
            acc_lo = _mm512_add_epi32(acc_lo, _mm512_madd_epi16(p_lo, vw));
            acc_hi = _mm512_add_epi32(acc_hi, _mm512_madd_epi16(p_hi, vw));
        }
        acc_lo = _mm512_min_epi32(_mm512_max_epi32(_mm512_srai_epi32(acc_lo, 18), v_zero), v_255);
        acc_hi = _mm512_min_epi32(_mm512_max_epi32(_mm512_srai_epi32(acc_hi, 18), v_zero), v_255);
        /* packus_epi32 restores linear 0..31 order across every 128-bit lane! */
        __m512i u16 = _mm512_packus_epi32(acc_lo, acc_hi);
        _mm256_storeu_si256((__m256i *)(dst + ox), _mm512_cvtepi16_epi8(u16));
    }
    if (ox < width)
        scale_v_row_scalar(rows, w, cnt, width, oy, do_dither, dst, ox);
}

static SILO_SCALE_AVX2 void scale_v_row_avx2(const int16_t *const *restrict rows,
                                             const int16_t *restrict w, int cnt,
                                             int width, int oy, int do_dither,
                                             uint8_t *restrict dst)
{
    __m256i v_rnd = _mm256_set1_epi32(131072);
    if (do_dither) {
        const int32_t *b = k_bayer4x4_q18[oy & 3];
        v_rnd = _mm256_setr_epi32(b[0], b[1], b[2], b[3], b[0], b[1], b[2], b[3]);
    }
    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_255  = _mm256_set1_epi32(255);

    int ox = 0;
    for (; ox + 16 <= width; ox += 16) {
        __m256i acc_lo = v_rnd;
        __m256i acc_hi = v_rnd;
        int k = 0;
        for (; k + 1 < cnt; k += 2) {
            __m256i r0 = _mm256_loadu_si256((const __m256i *)(rows[k + 0] + ox));
            __m256i r1 = _mm256_loadu_si256((const __m256i *)(rows[k + 1] + ox));
            uint32_t wp = (uint32_t)(uint16_t)w[k + 0] | ((uint32_t)(uint16_t)w[k + 1] << 16);
            __m256i vw = _mm256_set1_epi32((int32_t)wp);
            __m256i p_lo = _mm256_unpacklo_epi16(r0, r1);
            __m256i p_hi = _mm256_unpackhi_epi16(r0, r1);
            acc_lo = _mm256_add_epi32(acc_lo, _mm256_madd_epi16(p_lo, vw));
            acc_hi = _mm256_add_epi32(acc_hi, _mm256_madd_epi16(p_hi, vw));
        }
        if (k < cnt) {
            __m256i r0 = _mm256_loadu_si256((const __m256i *)(rows[k] + ox));
            __m256i z  = _mm256_setzero_si256();
            __m256i vw = _mm256_set1_epi32((int32_t)(uint16_t)w[k]);
            __m256i p_lo = _mm256_unpacklo_epi16(r0, z);
            __m256i p_hi = _mm256_unpackhi_epi16(r0, z);
            acc_lo = _mm256_add_epi32(acc_lo, _mm256_madd_epi16(p_lo, vw));
            acc_hi = _mm256_add_epi32(acc_hi, _mm256_madd_epi16(p_hi, vw));
        }
        acc_lo = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(acc_lo, 18), v_zero), v_255);
        acc_hi = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(acc_hi, 18), v_zero), v_255);
        __m256i u16 = _mm256_packus_epi32(acc_lo, acc_hi);
        __m128i lo8 = _mm256_castsi256_si128(u16);
        __m128i hi8 = _mm256_extracti128_si256(u16, 1);
        _mm_storeu_si128((__m128i *)(dst + ox), _mm_packus_epi16(lo8, hi8));
    }
    if (ox < width)
        scale_v_row_scalar(rows, w, cnt, width, oy, do_dither, dst, ox);
}
#endif

#if defined(SILO_SCALE_HAVE_NEON)
static void scale_v_row_neon(const int16_t *const *restrict rows,
                             const int16_t *restrict w, int cnt,
                             int width, int oy, int do_dither,
                             uint8_t *restrict dst)
{
    int32x4_t v_rnd = vdupq_n_s32(131072);
    if (do_dither)
        v_rnd = vld1q_s32(k_bayer4x4_q18[oy & 3]);

    int ox = 0;
    for (; ox + 8 <= width; ox += 8) {
        int32x4_t lo = v_rnd;
        int32x4_t hi = v_rnd;
        for (int k = 0; k < cnt; k++) {
            int16x8_t sv = vld1q_s16(rows[k] + ox);
            int16x4_t wk = vdup_n_s16(w[k]);
            lo = vmlal_s16(lo, vget_low_s16(sv), wk);
            hi = vmlal_s16(hi, vget_high_s16(sv), wk);
        }
        uint16x4_t u_lo = vqmovun_s32(vshrq_n_s32(lo, 18));
        uint16x4_t u_hi = vqmovun_s32(vshrq_n_s32(hi, 18));
        vst1_u8(dst + ox, vqmovn_u16(vcombine_u16(u_lo, u_hi)));
    }
    if (ox < width)
        scale_v_row_scalar(rows, w, cnt, width, oy, do_dither, dst, ox);
}
#endif

static inline void scale_v_dispatch(enum SiloScaleSimd simd,
                                    const int16_t *const *restrict rows,
                                    const int16_t *restrict w, int cnt,
                                    int width, int oy, int do_dither,
                                    uint8_t *restrict dst)
{
#if defined(SILO_SCALE_HAVE_X86)
    if (simd == SILO_SCALE_SIMD_AVX512) {
        scale_v_row_avx512(rows, w, cnt, width, oy, do_dither, dst);
        return;
    }
    if (simd == SILO_SCALE_SIMD_AVX2) {
        scale_v_row_avx2(rows, w, cnt, width, oy, do_dither, dst);
        return;
    }
#elif defined(SILO_SCALE_HAVE_NEON)
    if (simd == SILO_SCALE_SIMD_NEON) {
        scale_v_row_neon(rows, w, cnt, width, oy, do_dither, dst);
        return;
    }
#endif
    scale_v_row_scalar(rows, w, cnt, width, oy, do_dither, dst, 0);
}

/* Pack two planar u8 rows (U, V) into NV12 interleaved UV row */
static inline void interleave_uv_row(const uint8_t *restrict u,
                                     const uint8_t *restrict v,
                                     uint8_t *restrict dst_uv, int cw)
{
    for (int x = 0; x < cw; x++) {
        dst_uv[x * 2 + 0] = u[x];
        dst_uv[x * 2 + 1] = v[x];
    }
}

/* ==========================================================================
 * 1:1 Format Conversion / 10-bit -> 8-bit Dithered Fast Path (no scaling)
 * ========================================================================== */

static inline void conv_row_10_to_8_scalar(const uint16_t *restrict src,
                                           uint8_t *restrict dst,
                                           int len, int is_p010,
                                           int oy, int do_dither)
{
    const uint16_t *brow = k_bayer4x4_q6[oy & 3];
    if (is_p010) {
        for (int x = 0; x < len; x++) {
            int v10 = (int)(src[x] >> 6);
            int d   = do_dither ? (int)brow[x & 3] : 32;
            dst[x] = av_clip_uint8(((v10 << 4) + d) >> 6);
        }
    } else {
        for (int x = 0; x < len; x++) {
            int v10 = (int)src[x];
            int d   = do_dither ? (int)brow[x & 3] : 32;
            dst[x] = av_clip_uint8(((v10 << 4) + d) >> 6);
        }
    }
}

#if defined(SILO_SCALE_HAVE_X86)
static SILO_SCALE_AVX512 void conv_row_10_to_8_avx512(const uint16_t *restrict src,
                                                      uint8_t *restrict dst,
                                                      int len, int is_p010,
                                                      int oy, int do_dither)
{
    __m512i v_d = _mm512_set1_epi16(32);
    if (do_dither) {
        const uint16_t *b = k_bayer4x4_q6[oy & 3];
        int64_t b4 = (int64_t)b[0] | ((int64_t)b[1] << 16) |
                     ((int64_t)b[2] << 32) | ((int64_t)b[3] << 48);
        v_d = _mm512_set1_epi64(b4);
    }
    const __m512i v_max = _mm512_set1_epi16(255);
    int x = 0;
    for (; x + 32 <= len; x += 32) {
        __m512i v = _mm512_loadu_si512((const __m512i *)(src + x));
        if (is_p010)
            v = _mm512_srli_epi16(v, 6);
        v = _mm512_srli_epi16(_mm512_add_epi16(_mm512_slli_epi16(v, 4), v_d), 6);
        v = _mm512_min_epu16(v, v_max);
        _mm256_storeu_si256((__m256i *)(dst + x), _mm512_cvtepi16_epi8(v));
    }
    for (; x < len; x++) {
        int v10 = is_p010 ? (int)(src[x] >> 6) : (int)src[x];
        int d   = do_dither ? (int)k_bayer4x4_q6[oy & 3][x & 3] : 32;
        dst[x]  = av_clip_uint8(((v10 << 4) + d) >> 6);
    }
}
#endif

typedef struct SiloScaleTask {
    SiloScaleContext *s;
    const AVFrame *in;
    AVFrame *out;
    int crop_x, crop_y;
    int src_w, src_h;
    int crop_cx, crop_cy;
    int src_cw, src_ch;
} SiloScaleTask;

static int scale_1to1_slice(AVFilterContext *ctx, void *arg, int jobnr, int nb_jobs)
{
    const SiloScaleTask *t = (const SiloScaleTask *)arg;
    SiloScaleContext *s    = t->s;
    const AVFrame *in      = t->in;
    AVFrame *out           = t->out;

    const int cy0 = (s->out_ch * jobnr) / nb_jobs;
    const int cy1 = (s->out_ch * (jobnr + 1)) / nb_jobs;
    if (cy0 >= cy1)
        return 0;

    for (int cy = cy0; cy < cy1; cy++) {
        for (int dy = 0; dy < 2; dy++) {
            int y = cy * 2 + dy;
            if (y >= s->out_h)
                continue;
            uint8_t *dst_y = out->data[0] + (ptrdiff_t)y * (ptrdiff_t)out->linesize[0];
            if (s->in_10bit) {
                const uint16_t *src_y = (const uint16_t *)(in->data[0] + (ptrdiff_t)y * (ptrdiff_t)in->linesize[0]);
#if defined(SILO_SCALE_HAVE_X86)
                if (s->simd == SILO_SCALE_SIMD_AVX512)
                    conv_row_10_to_8_avx512(src_y, dst_y, s->out_w, s->in_p010, y, s->effective_dither);
                else
#endif
                    conv_row_10_to_8_scalar(src_y, dst_y, s->out_w, s->in_p010, y, s->effective_dither);
            } else {
                memcpy(dst_y, in->data[0] + (ptrdiff_t)y * (ptrdiff_t)in->linesize[0], (size_t)s->out_w);
            }
        }

        /* Chroma row */
        const uint16_t *brow = k_bayer4x4_q6[cy & 3];
        if (!s->in_10bit) {
            if (!s->in_semi && !s->out_semi) {
                memcpy(out->data[1] + (ptrdiff_t)cy * (ptrdiff_t)out->linesize[1],
                       in->data[1]  + (ptrdiff_t)cy * (ptrdiff_t)in->linesize[1], (size_t)s->out_cw);
                memcpy(out->data[2] + (ptrdiff_t)cy * (ptrdiff_t)out->linesize[2],
                       in->data[2]  + (ptrdiff_t)cy * (ptrdiff_t)in->linesize[2], (size_t)s->out_cw);
            } else if (s->in_semi && s->out_semi) {
                memcpy(out->data[1] + (ptrdiff_t)cy * (ptrdiff_t)out->linesize[1],
                       in->data[1]  + (ptrdiff_t)cy * (ptrdiff_t)in->linesize[1], (size_t)s->out_cw * 2);
            } else if (s->in_semi && !s->out_semi) {
                const uint8_t *suv = in->data[1] + (ptrdiff_t)cy * (ptrdiff_t)in->linesize[1];
                uint8_t *du = out->data[1] + (ptrdiff_t)cy * (ptrdiff_t)out->linesize[1];
                uint8_t *dv = out->data[2] + (ptrdiff_t)cy * (ptrdiff_t)out->linesize[2];
                for (int cx = 0; cx < s->out_cw; cx++) {
                    du[cx] = suv[cx * 2 + 0];
                    dv[cx] = suv[cx * 2 + 1];
                }
            } else {
                interleave_uv_row(in->data[1] + (ptrdiff_t)cy * (ptrdiff_t)in->linesize[1],
                                  in->data[2] + (ptrdiff_t)cy * (ptrdiff_t)in->linesize[2],
                                  out->data[1] + (ptrdiff_t)cy * (ptrdiff_t)out->linesize[1],
                                  s->out_cw);
            }
        } else {
            if (s->in_p010) {
                const uint16_t *suv = (const uint16_t *)(in->data[1] + (ptrdiff_t)cy * (ptrdiff_t)in->linesize[1]);
                if (s->out_semi) {
                    uint8_t *duv = out->data[1] + (ptrdiff_t)cy * (ptrdiff_t)out->linesize[1];
                    for (int cx = 0; cx < s->out_cw; cx++) {
                        int d = s->effective_dither ? (int)brow[cx & 3] : 32;
                        int u10 = (int)(suv[cx * 2 + 0] >> 6);
                        int v10 = (int)(suv[cx * 2 + 1] >> 6);
                        duv[cx * 2 + 0] = av_clip_uint8(((u10 << 4) + d) >> 6);
                        duv[cx * 2 + 1] = av_clip_uint8(((v10 << 4) + d) >> 6);
                    }
                } else {
                    uint8_t *du = out->data[1] + (ptrdiff_t)cy * (ptrdiff_t)out->linesize[1];
                    uint8_t *dv = out->data[2] + (ptrdiff_t)cy * (ptrdiff_t)out->linesize[2];
                    for (int cx = 0; cx < s->out_cw; cx++) {
                        int d = s->effective_dither ? (int)brow[cx & 3] : 32;
                        int u10 = (int)(suv[cx * 2 + 0] >> 6);
                        int v10 = (int)(suv[cx * 2 + 1] >> 6);
                        du[cx] = av_clip_uint8(((u10 << 4) + d) >> 6);
                        dv[cx] = av_clip_uint8(((v10 << 4) + d) >> 6);
                    }
                }
            } else {
                const uint16_t *su = (const uint16_t *)(in->data[1] + (ptrdiff_t)cy * (ptrdiff_t)in->linesize[1]);
                const uint16_t *sv = (const uint16_t *)(in->data[2] + (ptrdiff_t)cy * (ptrdiff_t)in->linesize[2]);
                if (!s->out_semi) {
                    uint8_t *du = out->data[1] + (ptrdiff_t)cy * (ptrdiff_t)out->linesize[1];
                    uint8_t *dv = out->data[2] + (ptrdiff_t)cy * (ptrdiff_t)out->linesize[2];
#if defined(SILO_SCALE_HAVE_X86)
                    if (s->simd == SILO_SCALE_SIMD_AVX512) {
                        conv_row_10_to_8_avx512(su, du, s->out_cw, 0, cy, s->effective_dither);
                        conv_row_10_to_8_avx512(sv, dv, s->out_cw, 0, cy, s->effective_dither);
                    } else
#endif
                    {
                        conv_row_10_to_8_scalar(su, du, s->out_cw, 0, cy, s->effective_dither);
                        conv_row_10_to_8_scalar(sv, dv, s->out_cw, 0, cy, s->effective_dither);
                    }
                } else {
                    uint8_t *duv = out->data[1] + (ptrdiff_t)cy * (ptrdiff_t)out->linesize[1];
                    for (int cx = 0; cx < s->out_cw; cx++) {
                        int d = s->effective_dither ? (int)brow[cx & 3] : 32;
                        duv[cx * 2 + 0] = av_clip_uint8((((int)su[cx] << 4) + d) >> 6);
                        duv[cx * 2 + 1] = av_clip_uint8((((int)sv[cx] << 4) + d) >> 6);
                    }
                }
            }
        }
    }
    return 0;
}

/* ==========================================================================
 * L1-Resident Sliding-Ring Separable Scaled Worker (Luma + Chroma in 1 pass!)
 * ========================================================================== */

static inline void unpack_luma_row(const SiloScaleContext *s, const AVFrame *in,
                                   int src_y, int crop_x, int src_w, int16_t *restrict dst_s16)
{
    if (!s->in_10bit) {
        const uint8_t *src = in->data[0] + (ptrdiff_t)src_y * (ptrdiff_t)in->linesize[0] + crop_x;
#if defined(SILO_SCALE_HAVE_X86)
        if (s->simd == SILO_SCALE_SIMD_AVX512) {
            unpack_u8_to_s16_avx512(src, dst_s16, src_w);
            return;
        }
        if (s->simd == SILO_SCALE_SIMD_AVX2) {
            unpack_u8_to_s16_avx2(src, dst_s16, src_w);
            return;
        }
#endif
        unpack_u8_to_s16_scalar(src, dst_s16, src_w);
    } else if (s->in_p010) {
        const uint16_t *src = (const uint16_t *)(in->data[0] + (ptrdiff_t)src_y * (ptrdiff_t)in->linesize[0]) + crop_x;
#if defined(SILO_SCALE_HAVE_X86)
        if (s->simd == SILO_SCALE_SIMD_AVX512) {
            unpack_p010_to_s16_avx512(src, dst_s16, src_w);
            return;
        }
#endif
        unpack_p010_to_s16_scalar(src, dst_s16, src_w);
    }
}

static inline void unpack_chroma_row(const SiloScaleContext *s, const AVFrame *in,
                                     int src_cy, int crop_cx, int src_cw,
                                     int16_t *restrict dst_u, int16_t *restrict dst_v)
{
    if (!s->in_10bit) {
        if (s->in_semi) {
            const uint8_t *suv = in->data[1] + (ptrdiff_t)src_cy * (ptrdiff_t)in->linesize[1] + (ptrdiff_t)crop_cx * 2;
#if defined(SILO_SCALE_HAVE_X86)
            if (s->simd == SILO_SCALE_SIMD_AVX512) {
                deinterleave_nv12_to_s16_avx512(suv, dst_u, dst_v, src_cw);
                return;
            }
            if (s->simd == SILO_SCALE_SIMD_AVX2) {
                deinterleave_nv12_to_s16_avx2(suv, dst_u, dst_v, src_cw);
                return;
            }
#endif
            deinterleave_nv12_to_s16_scalar(suv, dst_u, dst_v, src_cw);
        } else {
            const uint8_t *su = in->data[1] + (ptrdiff_t)src_cy * (ptrdiff_t)in->linesize[1] + crop_cx;
            const uint8_t *sv = in->data[2] + (ptrdiff_t)src_cy * (ptrdiff_t)in->linesize[2] + crop_cx;
#if defined(SILO_SCALE_HAVE_X86)
            if (s->simd == SILO_SCALE_SIMD_AVX512) {
                unpack_u8_to_s16_avx512(su, dst_u, src_cw);
                unpack_u8_to_s16_avx512(sv, dst_v, src_cw);
                return;
            }
            if (s->simd == SILO_SCALE_SIMD_AVX2) {
                unpack_u8_to_s16_avx2(su, dst_u, src_cw);
                unpack_u8_to_s16_avx2(sv, dst_v, src_cw);
                return;
            }
#endif
            unpack_u8_to_s16_scalar(su, dst_u, src_cw);
            unpack_u8_to_s16_scalar(sv, dst_v, src_cw);
        }
    } else if (s->in_p010) {
        const uint16_t *suv = (const uint16_t *)(in->data[1] + (ptrdiff_t)src_cy * (ptrdiff_t)in->linesize[1]) + (ptrdiff_t)crop_cx * 2;
        deinterleave_p010_uv_to_s16_scalar(suv, dst_u, dst_v, src_cw);
    }
}

static int scale_ring_slice(AVFilterContext *ctx, void *arg, int jobnr, int nb_jobs)
{
    const SiloScaleTask *t = (const SiloScaleTask *)arg;
    SiloScaleContext *s    = t->s;
    const AVFrame *in      = t->in;
    AVFrame *out           = t->out;

    const int oy_start = (s->out_h * jobnr) / nb_jobs;
    const int oy_end   = (s->out_h * (jobnr + 1)) / nb_jobs;
    const int cy_start = (s->out_ch * jobnr) / nb_jobs;
    const int cy_end   = (s->out_ch * (jobnr + 1)) / nb_jobs;

    const int h_shift = s->in_10bit ? 12 : 10;
    const int h_round = s->in_10bit ? 2048 : 512;

    int16_t *tbuf     = s->thread_buf + (size_t)jobnr * s->thread_buf_elems;
    int16_t *tmp_src0 = tbuf;
    int16_t *tmp_src1 = tmp_src0 + s->tmp_src_stride;
    int16_t *y_ring   = tmp_src1 + s->tmp_src_stride;
    int16_t *u_ring   = y_ring   + (size_t)s->y_ring_h * s->y_row_stride;
    int16_t *v_ring   = u_ring   + (size_t)s->c_ring_h * s->c_row_stride;
    uint8_t *nv12_tmp_u = (uint8_t *)(v_ring + (size_t)s->c_ring_h * s->c_row_stride);
    uint8_t *nv12_tmp_v = nv12_tmp_u + ((size_t)(s->out_cw + 63) & ~(size_t)63);
    const int16_t **rptr_base = s->row_ptrs_buf + (size_t)jobnr * s->row_ptrs_per_thread;

    const int y_mask = s->y_ring_h - 1;
    const int c_mask = s->c_ring_h - 1;

    /* ---- 1. Luma plane (sliding ring buffer) ---- */
    if (oy_start < oy_end) {
        const SiloScalePlan1D *hy = s->plan_hy;
        const SiloScalePlan1D *vy = s->plan_vy;
        const int16_t **rptr = rptr_base;

        int cached_max = -1;
        for (int oy = oy_start; oy < oy_end; oy++) {
            const int cnt    = vy->count[oy];
            const int *idx   = vy->indices + (size_t)oy * (size_t)vy->max_taps;
            const int16_t *w = vy->w_q14   + (size_t)oy * (size_t)vy->max_taps;
            int need_min = idx[0];
            int need_max = idx[cnt - 1];

            int fill_from = (cached_max < need_min) ? need_min : (cached_max + 1);
            for (int iy = fill_from; iy <= need_max; iy++) {
                int16_t *dst_h = y_ring + (size_t)(iy & y_mask) * s->y_row_stride;
                const int16_t *src_row;
                if (s->in_10bit && !s->in_p010) {
                    src_row = (const int16_t *)(in->data[0] + (ptrdiff_t)(t->crop_y + iy) * (ptrdiff_t)in->linesize[0]) + t->crop_x;
                } else {
                    unpack_luma_row(s, in, t->crop_y + iy, t->crop_x, t->src_w, tmp_src0);
                    src_row = tmp_src0;
                }
                scale_h_dispatch(s->simd, hy, src_row, dst_h, h_shift, h_round);
            }
            if (need_max > cached_max)
                cached_max = need_max;

            for (int k = 0; k < cnt; k++)
                rptr[k] = y_ring + (size_t)(idx[k] & y_mask) * s->y_row_stride;

            uint8_t *dst_y = out->data[0] + (ptrdiff_t)oy * (ptrdiff_t)out->linesize[0];
            scale_v_dispatch(s->simd, rptr, w, cnt, s->out_w, oy, s->effective_dither, dst_y);
        }
    }

    /* ---- 2. Chroma planes (sliding ring buffer) ---- */
    if (cy_start < cy_end) {
        const SiloScalePlan1D *hc = s->plan_hc;
        const SiloScalePlan1D *vc = s->plan_vc;
        const int16_t **up = rptr_base;
        const int16_t **vp = up + vc->max_taps;

        int cached_max = -1;
        for (int cy = cy_start; cy < cy_end; cy++) {
            const int cnt    = vc->count[cy];
            const int *idx   = vc->indices + (size_t)cy * (size_t)vc->max_taps;
            const int16_t *w = vc->w_q14   + (size_t)cy * (size_t)vc->max_taps;
            int need_min = idx[0];
            int need_max = idx[cnt - 1];

            int fill_from = (cached_max < need_min) ? need_min : (cached_max + 1);
            for (int icy = fill_from; icy <= need_max; icy++) {
                int16_t *dst_hu = u_ring + (size_t)(icy & c_mask) * s->c_row_stride;
                int16_t *dst_hv = v_ring + (size_t)(icy & c_mask) * s->c_row_stride;
                const int16_t *src_u, *src_v;
                if (s->in_10bit && !s->in_p010) {
                    src_u = (const int16_t *)(in->data[1] + (ptrdiff_t)(t->crop_cy + icy) * (ptrdiff_t)in->linesize[1]) + t->crop_cx;
                    src_v = (const int16_t *)(in->data[2] + (ptrdiff_t)(t->crop_cy + icy) * (ptrdiff_t)in->linesize[2]) + t->crop_cx;
                } else {
                    unpack_chroma_row(s, in, t->crop_cy + icy, t->crop_cx, t->src_cw, tmp_src0, tmp_src1);
                    src_u = tmp_src0;
                    src_v = tmp_src1;
                }
                scale_h_dispatch(s->simd, hc, src_u, dst_hu, h_shift, h_round);
                scale_h_dispatch(s->simd, hc, src_v, dst_hv, h_shift, h_round);
            }
            if (need_max > cached_max)
                cached_max = need_max;

            for (int k = 0; k < cnt; k++) {
                size_t off = (size_t)(idx[k] & c_mask) * s->c_row_stride;
                up[k] = u_ring + off;
                vp[k] = v_ring + off;
            }

            if (s->out_semi) {
                scale_v_dispatch(s->simd, up, w, cnt, s->out_cw, cy, s->effective_dither, nv12_tmp_u);
                scale_v_dispatch(s->simd, vp, w, cnt, s->out_cw, cy, s->effective_dither, nv12_tmp_v);
                interleave_uv_row(nv12_tmp_u, nv12_tmp_v,
                                  out->data[1] + (ptrdiff_t)cy * (ptrdiff_t)out->linesize[1], s->out_cw);
            } else {
                scale_v_dispatch(s->simd, up, w, cnt, s->out_cw, cy, s->effective_dither,
                                 out->data[1] + (ptrdiff_t)cy * (ptrdiff_t)out->linesize[1]);
                scale_v_dispatch(s->simd, vp, w, cnt, s->out_cw, cy, s->effective_dither,
                                 out->data[2] + (ptrdiff_t)cy * (ptrdiff_t)out->linesize[2]);
            }
        }
    }

    return 0;
}

/* ==========================================================================
 * FFmpeg Filter Lifecycle
 * ========================================================================== */

static const enum AVPixelFormat k_in_pix_fmts[] = {
    AV_PIX_FMT_YUV420P,
    AV_PIX_FMT_NV12,
    AV_PIX_FMT_YUV420P10LE,
    AV_PIX_FMT_P010LE,
    AV_PIX_FMT_NONE
};

static const enum AVPixelFormat k_out_pix_fmts[] = {
    AV_PIX_FMT_YUV420P,
    AV_PIX_FMT_NV12,
    AV_PIX_FMT_NONE
};

static av_cold int init(AVFilterContext *ctx)
{
    SiloScaleContext *s = ctx->priv;

    if (!s->format_str || !strcmp(s->format_str, "same") || !strcmp(s->format_str, "auto")) {
        s->req_out_fmt = AV_PIX_FMT_NONE;
    } else {
        s->req_out_fmt = av_get_pix_fmt(s->format_str);
        if (s->req_out_fmt != AV_PIX_FMT_YUV420P && s->req_out_fmt != AV_PIX_FMT_NV12) {
            av_log(ctx, AV_LOG_ERROR,
                   "silo_scale: unsupported output format '%s' (supported: same, yuv420p, nv12)\n",
                   s->format_str);
            return AVERROR(EINVAL);
        }
    }

    s->simd = SILO_SCALE_SIMD_SCALAR;
#if defined(SILO_SCALE_HAVE_X86)
    {
        int flags = av_get_cpu_flags();
        if (flags & AV_CPU_FLAG_AVX512)
            s->simd = SILO_SCALE_SIMD_AVX512;
        else if (flags & AV_CPU_FLAG_AVX2)
            s->simd = SILO_SCALE_SIMD_AVX2;
    }
#elif defined(SILO_SCALE_HAVE_NEON)
    s->simd = SILO_SCALE_SIMD_NEON;
#endif

    if (s->simd_override >= 0) {
        if (s->simd_override == SILO_SCALE_SIMD_SCALAR)
            s->simd = SILO_SCALE_SIMD_SCALAR;
#if defined(SILO_SCALE_HAVE_X86)
        else if (s->simd_override == SILO_SCALE_SIMD_AVX2 && (av_get_cpu_flags() & AV_CPU_FLAG_AVX2))
            s->simd = SILO_SCALE_SIMD_AVX2;
        else if (s->simd_override == SILO_SCALE_SIMD_AVX512 && (av_get_cpu_flags() & AV_CPU_FLAG_AVX512))
            s->simd = SILO_SCALE_SIMD_AVX512;
#elif defined(SILO_SCALE_HAVE_NEON)
        else if (s->simd_override == SILO_SCALE_SIMD_NEON)
            s->simd = SILO_SCALE_SIMD_NEON;
#endif
    }

    s->chroma_loc = AVCHROMA_LOC_UNSPECIFIED;
    return 0;
}

static av_cold void uninit(AVFilterContext *ctx)
{
    SiloScaleContext *s = ctx->priv;
    plan1d_free(&s->plan_hy);
    plan1d_free(&s->plan_vy);
    plan1d_free(&s->plan_hc);
    plan1d_free(&s->plan_vc);
    av_freep(&s->thread_buf);
    av_freep(&s->row_ptrs_buf);
    av_freep(&s->job_rets);
}

static int query_formats(AVFilterContext *ctx)
{
    SiloScaleContext *s = ctx->priv;
    AVFilterFormats *formats;
    int ret;

    formats = ff_make_format_list(k_in_pix_fmts);
    if ((ret = ff_formats_ref(formats, &ctx->inputs[0]->outcfg.formats)) < 0)
        return ret;

    if (s->req_out_fmt != AV_PIX_FMT_NONE)
        formats = ff_make_formats_list_singleton(s->req_out_fmt);
    else
        formats = ff_make_format_list(k_out_pix_fmts);
    if ((ret = ff_formats_ref(formats, &ctx->outputs[0]->incfg.formats)) < 0)
        return ret;

    return 0;
}

static int ensure_scale_plans(SiloScaleContext *s, int src_w, int src_h,
                              int src_cw, int src_ch,
                              int crop_x_odd, int crop_y_odd,
                              enum AVChromaLocation loc)
{
    if (loc == AVCHROMA_LOC_UNSPECIFIED)
        loc = AVCHROMA_LOC_LEFT;
    if (s->plan_hy && s->plan_vy && s->plan_hc && s->plan_vc &&
        s->cur_src_w == src_w && s->cur_src_h == src_h &&
        s->cur_src_cw == src_cw && s->cur_src_ch == src_ch &&
        s->cur_crop_x_odd == crop_x_odd && s->cur_crop_y_odd == crop_y_odd &&
        s->chroma_loc == loc)
        return 0;

    double scale_x = (double)src_w / (double)s->out_w;
    double scale_y = (double)src_h / (double)s->out_h;

    SiloScalePlan1D *new_hy = NULL, *new_vy = NULL, *new_hc = NULL, *new_vc = NULL;
    int rebuild_luma = (!s->plan_hy || !s->plan_vy || s->cur_src_w != src_w || s->cur_src_h != src_h);
    if (rebuild_luma) {
        new_hy = plan1d_create(src_w, s->out_w, scale_x, (enum SiloScaleAlgo)s->algo, 0.0);
        new_vy = plan1d_create(src_h, s->out_h, scale_y, (enum SiloScaleAlgo)s->algo, 0.0);
        if (!new_hy || !new_vy) {
            plan1d_free(&new_hy);
            plan1d_free(&new_vy);
            return AVERROR(ENOMEM);
        }
    }

    double sx, sy;
    silo_scale_chroma_shifts_420(loc, scale_x, scale_y, &sx, &sy);
    sx += 0.5 * (double)crop_x_odd;
    sy += 0.5 * (double)crop_y_odd;
    new_hc = plan1d_create(src_cw, s->out_cw, scale_x, (enum SiloScaleAlgo)s->algo, sx);
    new_vc = plan1d_create(src_ch, s->out_ch, scale_y, (enum SiloScaleAlgo)s->algo, sy);
    if (!new_hc || !new_vc) {
        plan1d_free(&new_hy);
        plan1d_free(&new_vy);
        plan1d_free(&new_hc);
        plan1d_free(&new_vc);
        return AVERROR(ENOMEM);
    }

#if defined(SILO_SCALE_HAVE_X86)
    if (s->simd == SILO_SCALE_SIMD_AVX512 ||
        (s->simd == SILO_SCALE_SIMD_AVX2 && (scale_x == 1.5 || scale_x == 2.0) &&
         new_hc->max_taps == 16 && (!new_hy || new_hy->max_taps == 16))) {
        if (new_hy)
            prepare_paired_taps(new_hy, scale_x);
        prepare_paired_taps(new_hc, scale_x);
    }
#endif

    const SiloScalePlan1D *vy_eff = rebuild_luma ? new_vy : s->plan_vy;
    int req_y_ring_h = next_pow2(vy_eff->max_taps);
    int req_c_ring_h = next_pow2(new_vc->max_taps + 8);
    size_t req_row_ptrs = (size_t)FFMAX(vy_eff->max_taps, 2 * new_vc->max_taps);
    size_t nv12_extra_s16 = (size_t)((s->out_cw + 63) & ~63);
    size_t req_thread_elems = 2 * s->tmp_src_stride +
                              (size_t)req_y_ring_h * s->y_row_stride +
                              2 * (size_t)req_c_ring_h * s->c_row_stride +
                              nv12_extra_s16;

    int16_t *new_tbuf = NULL;
    if (!s->thread_buf || req_thread_elems > s->thread_buf_elems) {
        new_tbuf = av_malloc_array((size_t)s->max_threads * req_thread_elems, sizeof(int16_t));
        if (!new_tbuf) {
            plan1d_free(&new_hy);
            plan1d_free(&new_vy);
            plan1d_free(&new_hc);
            plan1d_free(&new_vc);
            return AVERROR(ENOMEM);
        }
    }

    const int16_t **new_rptr = NULL;
    if (!s->row_ptrs_buf || req_row_ptrs > s->row_ptrs_per_thread) {
        new_rptr = av_malloc_array((size_t)s->max_threads * req_row_ptrs, sizeof(const int16_t *));
        if (!new_rptr) {
            av_free(new_tbuf);
            plan1d_free(&new_hy);
            plan1d_free(&new_vy);
            plan1d_free(&new_hc);
            plan1d_free(&new_vc);
            return AVERROR(ENOMEM);
        }
    }

    if (rebuild_luma) {
        plan1d_free(&s->plan_hy);
        plan1d_free(&s->plan_vy);
        s->plan_hy = new_hy;
        s->plan_vy = new_vy;
    }
    plan1d_free(&s->plan_hc);
    plan1d_free(&s->plan_vc);
    s->plan_hc = new_hc;
    s->plan_vc = new_vc;

    if (new_tbuf) {
        av_free(s->thread_buf);
        s->thread_buf = new_tbuf;
        s->thread_buf_elems = req_thread_elems;
    }
    if (new_rptr) {
        av_free(s->row_ptrs_buf);
        s->row_ptrs_buf = new_rptr;
        s->row_ptrs_per_thread = req_row_ptrs;
    }
    s->y_ring_h       = req_y_ring_h;
    s->c_ring_h       = req_c_ring_h;
    s->cur_src_w      = src_w;
    s->cur_src_h      = src_h;
    s->cur_src_cw     = src_cw;
    s->cur_src_ch     = src_ch;
    s->cur_crop_x_odd = crop_x_odd;
    s->cur_crop_y_odd = crop_y_odd;
    s->chroma_loc     = loc;
    return 0;
}

static int config_props(AVFilterLink *outlink)
{
    AVFilterContext *ctx = outlink->src;
    AVFilterLink *inlink = ctx->inputs[0];
    SiloScaleContext *s  = ctx->priv;
    int ret;

    s->in_fmt  = (enum AVPixelFormat)inlink->format;
    s->out_fmt = (enum AVPixelFormat)outlink->format;
    s->in_w    = inlink->w;
    s->in_h    = inlink->h;
    s->in_cw   = (s->in_w + 1) >> 1;
    s->in_ch   = (s->in_h + 1) >> 1;

    ret = silo_ff_resolve_scale_dims(s->in_w, s->in_h, s->opt_w, s->opt_h, &s->out_w, &s->out_h);
    if (ret < 0) {
        av_log(ctx, AV_LOG_ERROR, "silo_scale: invalid target dimensions w=%d h=%d for input %dx%d\n",
               s->opt_w, s->opt_h, s->in_w, s->in_h);
        return ret;
    }

    s->out_cw = s->out_w >> 1;
    s->out_ch = s->out_h >> 1;
    s->is_scaled = (s->out_w != s->in_w || s->out_h != s->in_h);

    s->in_10bit = (s->in_fmt == AV_PIX_FMT_YUV420P10LE || s->in_fmt == AV_PIX_FMT_P010LE);
    s->in_p010  = (s->in_fmt == AV_PIX_FMT_P010LE);
    s->in_semi  = (s->in_fmt == AV_PIX_FMT_NV12 || s->in_fmt == AV_PIX_FMT_P010LE);
    s->out_semi = (s->out_fmt == AV_PIX_FMT_NV12);
    s->effective_dither = (s->dither >= 0) ? s->dither : (s->in_10bit ? 1 : 0);

    outlink->w = s->out_w;
    outlink->h = s->out_h;
    if (s->is_scaled && inlink->sample_aspect_ratio.num) {
        av_reduce(&outlink->sample_aspect_ratio.num,
                  &outlink->sample_aspect_ratio.den,
                  (int64_t)inlink->sample_aspect_ratio.num * s->in_w * s->out_h,
                  (int64_t)inlink->sample_aspect_ratio.den * s->out_w * s->in_h,
                  INT_MAX);
    } else {
        outlink->sample_aspect_ratio = inlink->sample_aspect_ratio;
    }

    plan1d_free(&s->plan_hy);
    plan1d_free(&s->plan_vy);
    plan1d_free(&s->plan_hc);
    plan1d_free(&s->plan_vc);
    av_freep(&s->thread_buf);
    av_freep(&s->row_ptrs_buf);
    av_freep(&s->job_rets);
    s->thread_buf_elems    = 0;
    s->row_ptrs_per_thread = 0;
    s->cur_src_w           = 0;
    s->cur_src_h           = 0;
    s->cur_src_cw          = 0;
    s->cur_src_ch          = 0;
    s->cur_crop_x_odd      = 0;
    s->cur_crop_y_odd      = 0;
    s->chroma_loc          = AVCHROMA_LOC_UNSPECIFIED;

    int nb_threads = ff_filter_get_nb_threads(ctx);
    if (nb_threads < 1)
        nb_threads = 1;
    s->max_threads = nb_threads;
    s->job_rets = av_calloc((size_t)s->max_threads, sizeof(*s->job_rets));
    if (!s->job_rets)
        return AVERROR(ENOMEM);

    s->y_row_stride   = (size_t)((s->out_w + 31) & ~31);
    s->c_row_stride   = (size_t)((s->out_cw + 31) & ~31);
    s->tmp_src_stride = (size_t)((FFMAX(s->in_w, s->in_cw) + 63) & ~63);

    if (s->is_scaled) {
        ret = ensure_scale_plans(s, s->in_w, s->in_h, s->in_cw, s->in_ch, 0, 0, AVCHROMA_LOC_LEFT);
        if (ret < 0)
            return ret;
    }

    static const char *const simd_names[] = { "scalar", "AVX2", "AVX-512", "NEON" };
    av_log(ctx, AV_LOG_VERBOSE,
           "silo_scale: %dx%d (%s) -> %dx%d (%s) algo=%d dither=%d SIMD=%s\n",
           s->in_w, s->in_h, av_get_pix_fmt_name(s->in_fmt),
           s->out_w, s->out_h, av_get_pix_fmt_name(s->out_fmt),
           s->algo, s->effective_dither, simd_names[s->simd]);
    return 0;
}

static int filter_frame(AVFilterLink *inlink, AVFrame *in)
{
    AVFilterContext *ctx = inlink->dst;
    AVFilterLink *outlink = ctx->outputs[0];
    SiloScaleContext *s  = ctx->priv;
    AVFrame *out;
    int ret;

    /* Active source rectangle when input carries AVFrame crop_* metadata.
     * Luma uses the exact (even or odd) crop_left/crop_top origin so excluded
     * border pixels are never read; 4:2:0 chroma spans the enclosing chroma
     * samples with a +0.5 chroma-pixel phase shift for odd crop origins. */
    size_t cl = in->crop_left;
    size_t cr = in->crop_right;
    size_t ct = in->crop_top;
    size_t cb = in->crop_bottom;
    int crop_x = 0, crop_y = 0, src_w = s->in_w, src_h = s->in_h;
    if (cl < (size_t)in->width && cr < (size_t)in->width - cl &&
        ct < (size_t)in->height && cb < (size_t)in->height - ct) {
        int cand_x = (int)cl;
        int cand_y = (int)ct;
        int cand_w = (int)((size_t)in->width  - cl - cr);
        int cand_h = (int)((size_t)in->height - ct - cb);
        if (cand_w > 0 && cand_h > 0 && cand_x + cand_w <= s->in_w && cand_y + cand_h <= s->in_h) {
            crop_x = cand_x;
            crop_y = cand_y;
            src_w  = cand_w;
            src_h  = cand_h;
        }
    }
    int crop_cx = crop_x >> 1;
    int crop_cy = crop_y >> 1;
    int end_cx  = FFMIN(s->in_cw, (crop_x + src_w + 1) >> 1);
    int end_cy  = FFMIN(s->in_ch, (crop_y + src_h + 1) >> 1);
    int src_cw  = FFMAX(1, end_cx - crop_cx);
    int src_ch  = FFMAX(1, end_cy - crop_cy);
    int has_crop = (crop_x != 0 || crop_y != 0 || src_w != s->in_w || src_h != s->in_h);
    int frame_scaled = (s->is_scaled || has_crop);

    /* Zero-copy passthrough when uncropped 1:1 and identical pixel format */
    if (!frame_scaled && s->passthrough && s->in_fmt == s->out_fmt)
        return ff_filter_frame(outlink, in);

    if (frame_scaled) {
        ret = ensure_scale_plans(s, src_w, src_h, src_cw, src_ch,
                                 crop_x & 1, crop_y & 1, in->chroma_location);
        if (ret < 0) {
            av_frame_free(&in);
            return ret;
        }
    }

    out = ff_get_video_buffer(outlink, s->out_w, s->out_h);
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

    out->width  = s->out_w;
    out->height = s->out_h;
    if (frame_scaled) {
        AVRational in_sar = in->sample_aspect_ratio.num ? in->sample_aspect_ratio : inlink->sample_aspect_ratio;
        if (has_crop && in_sar.num > 0 && in_sar.den > 0) {
            av_reduce(&out->sample_aspect_ratio.num,
                      &out->sample_aspect_ratio.den,
                      (int64_t)in_sar.num * src_w * s->out_h,
                      (int64_t)in_sar.den * s->out_w * src_h,
                      INT_MAX);
        } else {
            out->sample_aspect_ratio = outlink->sample_aspect_ratio;
        }
        out->crop_top = out->crop_bottom = out->crop_left = out->crop_right = 0;
        av_frame_side_data_remove_by_props(&out->side_data, &out->nb_side_data,
                                           AV_SIDE_DATA_PROP_SIZE_DEPENDENT);
    }

    SiloScaleTask task = {
        .s       = s,
        .in      = in,
        .out     = out,
        .crop_x  = crop_x,
        .crop_y  = crop_y,
        .src_w   = src_w,
        .src_h   = src_h,
        .crop_cx = crop_cx,
        .crop_cy = crop_cy,
        .src_cw  = src_cw,
        .src_ch  = src_ch,
    };
    int nb_threads = ff_filter_get_nb_threads(ctx);
    if (nb_threads < 1)
        nb_threads = 1;
    int nb_jobs = FFMIN(s->out_ch, FFMIN(nb_threads, s->max_threads));
    if (nb_jobs < 1)
        nb_jobs = 1;

    if (!frame_scaled)
        ff_filter_execute(ctx, scale_1to1_slice, &task, s->job_rets, nb_jobs);
    else
        ff_filter_execute(ctx, scale_ring_slice, &task, s->job_rets, nb_jobs);

    for (int i = 0; i < nb_jobs; i++) {
        if (s->job_rets[i] < 0) {
            ret = s->job_rets[i];
            av_frame_free(&in);
            av_frame_free(&out);
            return ret;
        }
    }

    av_frame_free(&in);
    return ff_filter_frame(outlink, out);
}

#define OFFSET(x) offsetof(SiloScaleContext, x)
static const AVOption silo_scale_options[] = {
    { "w", "Output width (0=same, -2=preserve aspect even)", OFFSET(opt_w), AV_OPT_TYPE_INT, { .i64 = 0 }, -2, 16384, SILO_SCALE_OPT_FLAGS },
    { "h", "Output height (0=same, -2=preserve aspect even)", OFFSET(opt_h), AV_OPT_TYPE_INT, { .i64 = 0 }, -2, 16384, SILO_SCALE_OPT_FLAGS },
    SILO_SCALE_ALGO_OPTIONS(SiloScaleContext, algo),
    { "format", "Output pixel format (same, yuv420p, nv12)", OFFSET(format_str), AV_OPT_TYPE_STRING, { .str = "same" }, 0, 0, SILO_SCALE_OPT_FLAGS },
    { "dither", "Apply 4x4 ordered Bayer dithering (-1=auto, 0=off, 1=on)", OFFSET(dither), AV_OPT_TYPE_INT, { .i64 = -1 }, -1, 1, SILO_SCALE_OPT_FLAGS },
    { "passthrough", "Zero-copy passthrough when 1:1 and format matches", OFFSET(passthrough), AV_OPT_TYPE_BOOL, { .i64 = 1 }, 0, 1, SILO_SCALE_OPT_FLAGS },
    { "simd", "Override SIMD backend (-1=auto, 0=scalar, 1=avx2, 2=avx512, 3=neon)", OFFSET(simd_override), AV_OPT_TYPE_INT, { .i64 = -1 }, -1, 3, SILO_SCALE_OPT_FLAGS },
    { NULL }
};

AVFILTER_DEFINE_CLASS(silo_scale);

static const AVFilterPad silo_scale_inputs[] = {
    {
        .name         = "default",
        .type         = AVMEDIA_TYPE_VIDEO,
        .filter_frame = filter_frame,
    },
};

static const AVFilterPad silo_scale_outputs[] = {
    {
        .name         = "default",
        .type         = AVMEDIA_TYPE_VIDEO,
        .config_props = config_props,
    },
};

const FFFilter ff_vf_silo_scale = {
    .p.name        = "silo_scale",
    .p.description = NULL_IF_CONFIG_SMALL("Silo SIMD SDR scaler and 10-bit->8-bit dither filter"),
    .p.priv_class  = &silo_scale_class,
    .p.flags       = AVFILTER_FLAG_SLICE_THREADS,
    .priv_size     = sizeof(SiloScaleContext),
    .init          = init,
    .uninit        = uninit,
    FILTER_INPUTS(silo_scale_inputs),
    FILTER_OUTPUTS(silo_scale_outputs),
    FILTER_QUERY_FUNC(query_formats),
};
