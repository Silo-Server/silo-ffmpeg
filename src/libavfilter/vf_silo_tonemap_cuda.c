/*
 * Silo high-speed CUDA HDR-to-SDR tone-mapping and fused scaling filter.
 *
 * Uses the shared Silo unified color science core (silo_color.h/.c) with:
 *   - Asynchronous on-GPU 3D LUT generation (zero CPU-GPU stalls)
 *   - 32-bit Linear-Residual RGBA8 3D LUT (17-bit luma via R+A residual +
 *     C-infinity algebraic-companded Cb/Cr) for high/fast presets at full
 *     32-bit TMU throughput, plus full RGBA16F for quality=ultra
 *   - 16-slot GPU 3D texture LRU cache + 32-entry pointer-pinned/content-hashed
 *     metadata fast cache
 *   - Vectorized 4x2 pixel-block P010->NV12 kernels with warp-shuffle neighbor
 *     chroma, zero per-frame cuTexObjectCreate/Destroy, and optional fused scaling
 *
 * Copyright (c) 2026 Silo Contributors
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#define SILO_CUDA_SYM(lib, sym) ((void *)GetProcAddress((HMODULE)(lib), (sym)))
#else
#include <dlfcn.h>
#define SILO_CUDA_SYM(lib, sym) dlsym((lib), (sym))
#endif

#include "libavutil/avassert.h"
#include "libavutil/buffer.h"
#include "libavutil/common.h"
#include "libavutil/cuda_check.h"
#include "libavutil/hwcontext.h"
#include "libavutil/hwcontext_cuda_internal.h"
#include "libavutil/internal.h"
#include "libavutil/mem.h"
#include "libavutil/opt.h"
#include "libavutil/pixdesc.h"

#include "avfilter.h"
#include "cuda/load_helper.h"
#include "filters.h"
#include "formats.h"
#include "silo_color.h"
#include "silo_ff_common.h"
#include "video.h"

#define SILO_LUT_CACHE_SLOTS 16
#define SILO_RAW_CACHE_SLOTS 32

#define SILO_FMT_P010    0
#define SILO_FMT_P016    1
#define SILO_FMT_NV12    2
#define SILO_FMT_YUV420P 3

#define DIV_UP(a, b) (((a) + (b) - 1) / (b))
#define CHECK_CU(x)  FF_CUDA_CHECK_DL(ctx, s->hwctx->internal->cuda_dl, x)

typedef unsigned long long CUsurfObject;
typedef CUresult CUDAAPI tcuSurfObjectCreate(CUsurfObject *pSurfObject, const CUDA_RESOURCE_DESC *pResDesc);
typedef CUresult CUDAAPI tcuSurfObjectDestroy(CUsurfObject surfObject);

static const enum AVPixelFormat supported_in_formats[] = {
    AV_PIX_FMT_P010,
    AV_PIX_FMT_P016,
    AV_PIX_FMT_NV12,
    AV_PIX_FMT_YUV420P,
};

static const enum AVPixelFormat supported_out_formats[] = {
    AV_PIX_FMT_NV12,
    AV_PIX_FMT_YUV420P,
};

typedef struct SiloLutSlot {
    int valid;
    uint64_t hash;
    uint64_t last_used;
    int lut_n;
    int is_u8res;
    int has_3d_lut;
    int is_dovi_ipt;
    int need_gamut_lut;
    uint64_t gamut_hash;
    CUarray array3d;
    CUtexObject tex3d;
    CUsurfObject surf3d;
    CUdeviceptr d_params;
    float tex_scale[3];
    float tex_offset[3];
} SiloLutSlot;

typedef struct SiloRawMetaEntry {
    int valid;
    uint64_t props_key;
    AVBufferRef *pinned_buf[4];   /* mdcv, cll, dhp, dovi */
    const uint8_t *pinned_data[4];
    size_t pinned_size[4];
    uint64_t content_lo;
    uint64_t content_hi;
    uint64_t lut_hash;
    int slot_idx;
} SiloRawMetaEntry;

typedef struct SiloTonemapCUDAContext {
    const AVClass *class;

    SiloTonemapOptions opt;
    char *format_str;

    AVCUDADeviceContext *hwctx;
    AVBufferRef *frames_ctx;

    enum AVPixelFormat in_fmt;
    enum AVPixelFormat out_fmt;
    int in_fmt_id;
    int out_fmt_id;
    float in_inv_max;

    int in_w, in_h;
    int out_w, out_h;
    int is_scaled;
    int use_mitchell_scaled;
    int need_3d_lut;
    int lut_n;
    int use_u8res;

    CUmodule cu_module;
    CUfunction cu_func_gamut_lut_gen;
    CUfunction cu_func_lut_u8res;
    CUfunction cu_func_lut_f16;
    CUfunction cu_func_p010_u8res_bilerp;
    CUfunction cu_func_p010_u8res_fast;
    CUfunction cu_func_p010_f16_ultra;
    CUfunction cu_func_generic_2x2;
    CUfunction cu_func_scale_p010;
    CUfunction cu_func_scale_generic;
    CUfunction cu_func_mitchell_h_y;
    CUfunction cu_func_mitchell_h_uv;
    CUfunction cu_func_mitchell_v_tonemap_444;
    CUfunction cu_func_chroma_h_mitchell_420;
    CUfunction cu_func_chroma_v_mitchell_420;
    CUfunction cu_func_dovi_linearize_4k;
    CUfunction cu_func_mitchell_h_rgb;
    CUfunction cu_func_mitchell_v_tonemap_rgb;

    CUdeviceptr d_horiz_y;
    CUdeviceptr d_horiz_uv;
    CUdeviceptr d_tm_uv;

    /* Table-driven Mitchell kernels: per-output start index + normalised weights, built on the host.
     * Index 0..3 = luma horizontal, luma vertical, chroma horizontal, chroma vertical. */
    int tab_tp;                  /* luma taps per table row (8, 12 or 16); 0 = use the generic kernels */
    int tab_idx;                 /* 0, 1, 2 for tab_tp 8, 12, 16 */
    int tab_chroma_ok;           /* chroma tables match tab_shift_x / tab_shift_y */
    float tab_shift_x, tab_shift_y;
    float *tab_host[4];
    CUdeviceptr d_tab[4];
    CUfunction cu_func_tab_h_y[3];
    CUfunction cu_func_tab_h_uv;
    CUfunction cu_func_tab_v_tm[3];
    CUfunction cu_func_tab_v_tm_lut[3];
    int balanced;                /* quality=balanced: triangle tables + LUT tone map, all source kinds */
    CUdeviceptr d_dovi_rgb;
    CUdeviceptr d_dovi_hrgb;
    size_t dovi_in_plane_bytes;
    size_t dovi_h_plane_bytes;

    CUarray gamut_array;
    CUsurfObject gamut_surf;
    CUtexObject gamut_tex;
    uint64_t gamut_hash;
    int gamut_valid;

    tcuSurfObjectCreate  *cuSurfObjectCreate;
    tcuSurfObjectDestroy *cuSurfObjectDestroy;

    SiloColorState color_state;
    SiloLutSlot lut_cache[SILO_LUT_CACHE_SLOTS];
    uint64_t lru_clock;

    SiloRawMetaEntry raw_cache[SILO_RAW_CACHE_SLOTS];
    int raw_cache_next;
    int last_raw_idx;
} SiloTonemapCUDAContext;

static int format_in_list(enum AVPixelFormat fmt, const enum AVPixelFormat *list, int count)
{
    for (int i = 0; i < count; i++)
        if (list[i] == fmt)
            return 1;
    return 0;
}

static int pixfmt_to_silo_id(enum AVPixelFormat fmt)
{
    switch (fmt) {
    case AV_PIX_FMT_P010:    return SILO_FMT_P010;
    case AV_PIX_FMT_P016:    return SILO_FMT_P016;
    case AV_PIX_FMT_NV12:    return SILO_FMT_NV12;
    case AV_PIX_FMT_YUV420P: return SILO_FMT_YUV420P;
    default:                 return -1;
    }
}

static inline void hash_mix_u64(uint64_t *h0, uint64_t *h1, uint64_t v)
{
    *h0 ^= v;
    *h0 *= 0x9E3779B97F4A7C15ULL;
    *h0 ^= *h0 >> 30;
    *h1 ^= v + 0xBF58476D1CE4E5B9ULL;
    *h1 *= 0x94D049BB133111EBULL;
    *h1 ^= *h1 >> 27;
}

static void hash_bytes_128(uint64_t *h0, uint64_t *h1, const uint8_t *p, size_t len)
{
    size_t i = 0;
    for (; i + 8 <= len; i += 8) {
        uint64_t w;
        memcpy(&w, p + i, sizeof(w));
        hash_mix_u64(h0, h1, w);
    }
    if (i < len) {
        uint64_t tail = 0;
        memcpy(&tail, p + i, len - i);
        hash_mix_u64(h0, h1, tail);
    }
}

static inline void collect_hdr_side_data(const AVFrame *in, const SiloTonemapOptions *opt,
                                         const AVFrameSideData *sds[4])
{
    sds[0] = sds[1] = sds[2] = sds[3] = NULL;
    for (int i = 0; i < in->nb_side_data; i++) {
        const AVFrameSideData *sd = in->side_data[i];
        switch (sd->type) {
        case AV_FRAME_DATA_MASTERING_DISPLAY_METADATA:
            if (!sds[0]) sds[0] = sd;
            break;
        case AV_FRAME_DATA_CONTENT_LIGHT_LEVEL:
            if (!sds[1]) sds[1] = sd;
            break;
        case AV_FRAME_DATA_DYNAMIC_HDR_PLUS:
            if (opt->apply_hdr10p && !sds[2]) sds[2] = sd;
            break;
        case AV_FRAME_DATA_DOVI_METADATA:
            if (opt->apply_dovi && !sds[3]) sds[3] = sd;
            break;
        default:
            break;
        }
    }
}

static inline int raw_entry_ptr_matches(const SiloRawMetaEntry *e, uint64_t props_key,
                                        const AVFrameSideData *sds[4])
{
    if (!e->valid || e->props_key != props_key)
        return 0;
    for (int k = 0; k < 4; k++) {
        const AVFrameSideData *sd = sds[k];
        if (!sd) {
            if (e->pinned_data[k] != NULL)
                return 0;
        } else {
            if (!e->pinned_buf[k] || !sd->buf ||
                e->pinned_buf[k]->buffer != sd->buf->buffer ||
                e->pinned_data[k] != sd->data ||
                e->pinned_size[k] != sd->size)
                return 0;
        }
    }
    return 1;
}

static void compute_content_hash(uint64_t props_key, const AVFrameSideData *sds[4],
                                 uint64_t *out_lo, uint64_t *out_hi)
{
    uint64_t h0 = 0x243F6A8885A308D3ULL;
    uint64_t h1 = 0x13198A2E03707344ULL;
    hash_mix_u64(&h0, &h1, props_key);
    for (int k = 0; k < 4; k++) {
        if (sds[k] && sds[k]->size > 0) {
            hash_mix_u64(&h0, &h1, ((uint64_t)(k + 1) << 56) | sds[k]->size);
            hash_bytes_128(&h0, &h1, sds[k]->data, sds[k]->size);
        }
    }
    *out_lo = h0;
    *out_hi = h1;
}

static void clear_raw_entry(SiloRawMetaEntry *e)
{
    for (int k = 0; k < 4; k++) {
        av_buffer_unref(&e->pinned_buf[k]);
        e->pinned_data[k] = NULL;
        e->pinned_size[k] = 0;
    }
    e->valid = 0;
}

static void free_mitchell_tables(AVFilterContext *ctx);

static void free_scale_buffers(AVFilterContext *ctx)
{
    SiloTonemapCUDAContext *s = ctx->priv;
    CudaFunctions *cu = s->hwctx->internal->cuda_dl;

    free_mitchell_tables(ctx);
    if (s->d_horiz_y) {
        CHECK_CU(cu->cuMemFree(s->d_horiz_y));
        s->d_horiz_y = 0;
    }
    if (s->d_horiz_uv) {
        CHECK_CU(cu->cuMemFree(s->d_horiz_uv));
        s->d_horiz_uv = 0;
    }
    if (s->d_tm_uv) {
        CHECK_CU(cu->cuMemFree(s->d_tm_uv));
        s->d_tm_uv = 0;
    }
    if (s->d_dovi_rgb) {
        CHECK_CU(cu->cuMemFree(s->d_dovi_rgb));
        s->d_dovi_rgb = 0;
    }
    if (s->d_dovi_hrgb) {
        CHECK_CU(cu->cuMemFree(s->d_dovi_hrgb));
        s->d_dovi_hrgb = 0;
    }
    s->dovi_in_plane_bytes = 0;
    s->dovi_h_plane_bytes  = 0;
}

/* ---- Host-built Mitchell weight tables for the table-driven kernels ---- */

#define SILO_TAB_CHROMA_TAPS 8
#define SILO_TAB_ROWS        4   /* must match the kernels */

static float host_triangle_w(float x)
{
    x = fabsf(x);
    return (x < 1.0f) ? (1.0f - x) : 0.0f;
}

static float host_mitchell_w(float x)
{
    x = fabsf(x);
    if (x < 1.0f)
        return ((21.0f * x - 36.0f) * x * x + 16.0f) * (1.0f / 18.0f);
    if (x < 2.0f)
        return (((-7.0f * x + 36.0f) * x - 60.0f) * x + 32.0f) * (1.0f / 18.0f);
    return 0.0f;
}

/* Returns the largest tap count needed. With tab != NULL also fills rows of [start, w0..w(tp-1)]. */
static int build_mitchell_table(int in_len, int out_len, float shift, int tp, float *tab, int triangle)
{
    const float scale  = (float)in_len / (float)out_len;
    const float fs     = FFMAX(scale, 1.0f);
    const float inv_fs = 1.0f / fs;
    const float rad    = (triangle ? 1.0f : 2.0f) * fs;
    int max_cnt = 0;

    for (int o = 0; o < out_len; o++) {
        const float c = ((float)o + 0.5f) * scale - 0.5f + shift;
        const int x0  = (int)ceilf(c - rad);
        const int x1  = (int)floorf(c + rad);
        const int cnt = x1 - x0 + 1;
        max_cnt = FFMAX(max_cnt, cnt);
        if (tab) {
            float *row = tab + (size_t)o * (size_t)(tp + 1);
            double wsum = 0.0;
            row[0] = (float)x0;
            for (int k = 0; k < tp; k++) {
                row[1 + k] = (k >= cnt) ? 0.0f : triangle ? host_triangle_w((c - (float)(x0 + k)) * inv_fs)
                                                           : host_mitchell_w((c - (float)(x0 + k)) * inv_fs);
                wsum += row[1 + k];
            }
            const double inv = (wsum > 1e-6) ? 1.0 / wsum : 0.0;
            for (int k = 0; k < tp; k++)
                row[1 + k] = (float)(row[1 + k] * inv);
        }
    }
    return max_cnt;
}

static void free_mitchell_tables(AVFilterContext *ctx)
{
    SiloTonemapCUDAContext *s = ctx->priv;
    CudaFunctions *cu = s->hwctx->internal->cuda_dl;

    for (int i = 0; i < 4; i++) {
        if (s->d_tab[i]) {
            CHECK_CU(cu->cuMemFree(s->d_tab[i]));
            s->d_tab[i] = 0;
        }
        av_freep(&s->tab_host[i]);
    }
    s->tab_tp = 0;
    s->tab_chroma_ok = 0;
}

/* Luma tables are fixed per configuration. Unsupported ratios leave tab_tp at 0 (generic kernels). */
static int setup_mitchell_tables(AVFilterContext *ctx)
{
    SiloTonemapCUDAContext *s = ctx->priv;
    CudaFunctions *cu = s->hwctx->internal->cuda_dl;
    const int in_len[4]  = { s->in_w, s->in_h, (s->in_w + 1) >> 1, (s->in_h + 1) >> 1 };
    const int out_len[4] = { s->out_w, s->out_h, s->out_w, s->out_h };
    int ret;

    free_mitchell_tables(ctx);

    const int luma_taps = FFMAX(build_mitchell_table(in_len[0], out_len[0], 0.0f, 0, NULL, s->balanced),
                                build_mitchell_table(in_len[1], out_len[1], 0.0f, 0, NULL, s->balanced));
    int tp;
    if (luma_taps <= 8)       { tp = 8;  s->tab_idx = 0; }
    else if (luma_taps <= 12) { tp = 12; s->tab_idx = 1; }
    else if (luma_taps <= 16) { tp = 16; s->tab_idx = 2; }
    else
        return 0;

    for (int i = 0; i < 4; i++) {
        const int row = ((i < 2) ? tp : SILO_TAB_CHROMA_TAPS) + 1;
        const size_t bytes = (size_t)out_len[i] * (size_t)row * sizeof(float);
        s->tab_host[i] = av_malloc(bytes);
        if (!s->tab_host[i]) {
            free_mitchell_tables(ctx);
            return AVERROR(ENOMEM);
        }
        ret = CHECK_CU(cu->cuMemAlloc(&s->d_tab[i], bytes));
        if (ret < 0) {
            free_mitchell_tables(ctx);
            return ret;
        }
    }
    for (int i = 0; i < 2; i++) {
        build_mitchell_table(in_len[i], out_len[i], 0.0f, tp, s->tab_host[i], s->balanced);
        ret = CHECK_CU(cu->cuMemcpyHtoD(s->d_tab[i], s->tab_host[i],
                                        (size_t)out_len[i] * (size_t)(tp + 1) * sizeof(float)));
        if (ret < 0) {
            free_mitchell_tables(ctx);
            return ret;
        }
    }
    s->tab_tp = tp;
    return 0;
}

/* Chroma tables depend on the frame's chroma siting. Returns 1 when usable, 0 to use the generic kernels. */
static int ensure_mitchell_chroma_tables(AVFilterContext *ctx, float shift_x, float shift_y)
{
    SiloTonemapCUDAContext *s = ctx->priv;
    CudaFunctions *cu = s->hwctx->internal->cuda_dl;
    const int in_cw = (s->in_w + 1) >> 1, in_ch = (s->in_h + 1) >> 1;

    if (!s->tab_tp)
        return 0;
    if (s->tab_chroma_ok && s->tab_shift_x == shift_x && s->tab_shift_y == shift_y)
        return 1;
    s->tab_chroma_ok = 0;
    if (build_mitchell_table(in_cw, s->out_w, shift_x, 0, NULL, s->balanced) > SILO_TAB_CHROMA_TAPS ||
        build_mitchell_table(in_ch, s->out_h, shift_y, 0, NULL, s->balanced) > SILO_TAB_CHROMA_TAPS)
        return 0;
    build_mitchell_table(in_cw, s->out_w, shift_x, SILO_TAB_CHROMA_TAPS, s->tab_host[2], s->balanced);
    build_mitchell_table(in_ch, s->out_h, shift_y, SILO_TAB_CHROMA_TAPS, s->tab_host[3], s->balanced);
    if (CHECK_CU(cu->cuMemcpyHtoD(s->d_tab[2], s->tab_host[2],
                                  (size_t)s->out_w * (SILO_TAB_CHROMA_TAPS + 1) * sizeof(float))) < 0 ||
        CHECK_CU(cu->cuMemcpyHtoD(s->d_tab[3], s->tab_host[3],
                                  (size_t)s->out_h * (SILO_TAB_CHROMA_TAPS + 1) * sizeof(float))) < 0)
        return 0;
    s->tab_shift_x = shift_x;
    s->tab_shift_y = shift_y;
    s->tab_chroma_ok = 1;
    return 1;
}

static int alloc_scale_buffers(AVFilterContext *ctx)
{
    SiloTonemapCUDAContext *s = ctx->priv;
    CudaFunctions *cu = s->hwctx->internal->cuda_dl;
    int in_ch  = (s->in_h + 1) >> 1;
    int out_cw = (s->out_w + 1) >> 1;
    size_t hy_bytes  = (size_t)s->out_w * (size_t)s->in_h * sizeof(float);
    size_t huv_elems = FFMAX((size_t)s->out_w * (size_t)in_ch,
                             (size_t)out_cw * (size_t)s->out_h);
    size_t huv_bytes = huv_elems * 2 * sizeof(float);
    size_t tm_bytes  = (size_t)s->out_w * (size_t)s->out_h * 2 * sizeof(float);
    int ret;

    free_scale_buffers(ctx);

    ret = CHECK_CU(cu->cuMemAlloc(&s->d_horiz_y, hy_bytes));
    if (ret < 0)
        goto fail;
    ret = CHECK_CU(cu->cuMemAlloc(&s->d_horiz_uv, huv_bytes));
    if (ret < 0)
        goto fail;
    ret = CHECK_CU(cu->cuMemAlloc(&s->d_tm_uv, tm_bytes));
    if (ret < 0)
        goto fail;
    return 0;

fail:
    free_scale_buffers(ctx);
    return ret;
}

static int ensure_dovi_scale_buffers(AVFilterContext *ctx)
{
    SiloTonemapCUDAContext *s = ctx->priv;
    CudaFunctions *cu = s->hwctx->internal->cuda_dl;
    int ret;

    if (s->d_dovi_rgb && s->d_dovi_hrgb)
        return 0;

    size_t in_plane_floats = FFALIGN((size_t)s->in_w * (size_t)s->in_h, 64);
    size_t h_plane_floats  = FFALIGN((size_t)s->out_w * (size_t)s->in_h, 64);
    size_t in_plane_bytes  = in_plane_floats * sizeof(float);
    size_t h_plane_bytes   = h_plane_floats * sizeof(float);

    ret = CHECK_CU(cu->cuMemAlloc(&s->d_dovi_rgb, in_plane_bytes * 3));
    if (ret < 0)
        return ret;
    ret = CHECK_CU(cu->cuMemAlloc(&s->d_dovi_hrgb, h_plane_bytes * 3));
    if (ret < 0) {
        CHECK_CU(cu->cuMemFree(s->d_dovi_rgb));
        s->d_dovi_rgb = 0;
        return ret;
    }

    s->dovi_in_plane_bytes = in_plane_bytes;
    s->dovi_h_plane_bytes  = h_plane_bytes;
    return 0;
}

static inline void extract_chroma_shifts(enum AVChromaLocation loc,
                                         float *shift_x, float *shift_y)
{
    switch (loc) {
    case AVCHROMA_LOC_TOPLEFT:
        *shift_x = 0.25f;
        *shift_y = 0.25f;
        break;
    case AVCHROMA_LOC_CENTER:
        *shift_x = 0.0f;
        *shift_y = 0.0f;
        break;
    case AVCHROMA_LOC_TOP:
        *shift_x = 0.0f;
        *shift_y = 0.25f;
        break;
    case AVCHROMA_LOC_BOTTOMLEFT:
        *shift_x = 0.25f;
        *shift_y = -0.25f;
        break;
    case AVCHROMA_LOC_BOTTOM:
        *shift_x = 0.0f;
        *shift_y = -0.25f;
        break;
    case AVCHROMA_LOC_LEFT:
    default:
        *shift_x = 0.25f;
        *shift_y = 0.0f;
        break;
    }
}

static uint64_t compute_gamut_lut_hash(const SiloColorResolved *r)
{
    uint64_t h0 = 0x243F6A8885A308D3ULL;
    uint64_t h1 = 0x13198A2E03707344ULL;
    hash_bytes_128(&h0, &h1, (const uint8_t *)r->src_lms_to_rgb, sizeof(r->src_lms_to_rgb));
    hash_bytes_128(&h0, &h1, (const uint8_t *)r->dst_rgb_to_lms, sizeof(r->dst_rgb_to_lms));
    hash_bytes_128(&h0, &h1, (const uint8_t *)r->dst_lms_to_rgb, sizeof(r->dst_lms_to_rgb));
    float fvals[7] = {
        r->gamut_min_pq, r->gamut_max_pq,
        r->gamut_min_rgb, r->gamut_max_rgb,
        r->perceptual_deadzone, r->perceptual_strength, r->softclip_knee
    };
    hash_bytes_128(&h0, &h1, (const uint8_t *)fvals, sizeof(fvals));
    return h0 ^ (h1 * 0x9E3779B97F4A7C15ULL);
}

static void destroy_gamut_lut(AVFilterContext *ctx)
{
    SiloTonemapCUDAContext *s = ctx->priv;
    CudaFunctions *cu = s->hwctx->internal->cuda_dl;

    if (s->gamut_tex) {
        CHECK_CU(cu->cuTexObjectDestroy(s->gamut_tex));
        s->gamut_tex = 0;
    }
    if (s->gamut_surf && s->cuSurfObjectDestroy) {
        CHECK_CU(s->cuSurfObjectDestroy(s->gamut_surf));
        s->gamut_surf = 0;
    }
    if (s->gamut_array) {
        CHECK_CU(cu->cuArrayDestroy(s->gamut_array));
        s->gamut_array = 0;
    }
    s->gamut_valid = 0;
    s->gamut_hash  = 0;
}

static int ensure_gamut_lut(AVFilterContext *ctx, CUdeviceptr d_params, uint64_t ghash)
{
    SiloTonemapCUDAContext *s = ctx->priv;
    CudaFunctions *cu = s->hwctx->internal->cuda_dl;
    int ret;

    if (s->gamut_valid && s->gamut_tex && s->gamut_hash == ghash)
        return 0;

    if (!s->gamut_array) {
        CUDA_ARRAY3D_DESCRIPTOR adesc;
        memset(&adesc, 0, sizeof(adesc));
        adesc.Width       = 48;
        adesc.Height      = 32;
        adesc.Depth       = 256;
        adesc.Format      = CU_AD_FORMAT_UNSIGNED_INT16;
        adesc.NumChannels = 4;
        adesc.Flags       = CUDA_ARRAY3D_SURFACE_LDST;

        ret = CHECK_CU(cu->cuArray3DCreate(&s->gamut_array, &adesc));
        if (ret < 0)
            goto fail;

        CUDA_RESOURCE_DESC rdesc;
        memset(&rdesc, 0, sizeof(rdesc));
        rdesc.resType = CU_RESOURCE_TYPE_ARRAY;
        rdesc.res.array.hArray = s->gamut_array;

        ret = CHECK_CU(s->cuSurfObjectCreate(&s->gamut_surf, &rdesc));
        if (ret < 0)
            goto fail;

        CUDA_TEXTURE_DESC tdesc;
        memset(&tdesc, 0, sizeof(tdesc));
        tdesc.addressMode[0] = CU_TR_ADDRESS_MODE_CLAMP;
        tdesc.addressMode[1] = CU_TR_ADDRESS_MODE_CLAMP;
        tdesc.addressMode[2] = CU_TR_ADDRESS_MODE_CLAMP;
        tdesc.filterMode     = CU_TR_FILTER_MODE_LINEAR;
        tdesc.flags          = 2; /* CU_TRSF_NORMALIZED_COORDINATES */

        ret = CHECK_CU(cu->cuTexObjectCreate(&s->gamut_tex, &rdesc, &tdesc, NULL));
        if (ret < 0)
            goto fail;
    }

    {
        void *args[] = { &s->gamut_surf, &d_params };
        ret = CHECK_CU(cu->cuLaunchKernel(s->cu_func_gamut_lut_gen,
                                          DIV_UP(48, 8), DIV_UP(32, 8), DIV_UP(256, 4),
                                          8, 8, 4,
                                          0, s->hwctx->stream, args, NULL));
        if (ret < 0)
            return ret;
    }

    s->gamut_hash  = ghash;
    s->gamut_valid = 1;
    return 0;

fail:
    destroy_gamut_lut(ctx);
    return ret;
}

static void destroy_lut_slot(AVFilterContext *ctx, SiloLutSlot *slot)
{
    SiloTonemapCUDAContext *s = ctx->priv;
    CudaFunctions *cu = s->hwctx->internal->cuda_dl;

    if (slot->tex3d) {
        CHECK_CU(cu->cuTexObjectDestroy(slot->tex3d));
        slot->tex3d = 0;
    }
    if (slot->surf3d && s->cuSurfObjectDestroy) {
        CHECK_CU(s->cuSurfObjectDestroy(slot->surf3d));
        slot->surf3d = 0;
    }
    if (slot->array3d) {
        CHECK_CU(cu->cuArrayDestroy(slot->array3d));
        slot->array3d = 0;
    }
    if (slot->d_params) {
        CHECK_CU(cu->cuMemFree(slot->d_params));
        slot->d_params = 0;
    }
    slot->valid = 0;
    slot->hash = 0;
    slot->lut_n = 0;
    slot->has_3d_lut = 0;
    slot->is_dovi_ipt = 0;
    slot->need_gamut_lut = 0;
    slot->gamut_hash = 0;
}

static int ensure_lut_slot_storage(AVFilterContext *ctx, SiloLutSlot *slot,
                                   int lut_n, int is_u8res, int need_3d_lut)
{
    SiloTonemapCUDAContext *s = ctx->priv;
    CudaFunctions *cu = s->hwctx->internal->cuda_dl;
    int ret;

    if (!need_3d_lut) {
        if (slot->d_params && !slot->has_3d_lut)
            return 0;
        destroy_lut_slot(ctx, slot);
        ret = CHECK_CU(cu->cuMemAlloc(&slot->d_params, sizeof(SiloColorResolved)));
        if (ret < 0)
            goto fail;
        slot->has_3d_lut = 0;
        return 0;
    }

    if (slot->has_3d_lut && slot->array3d && slot->lut_n == lut_n &&
        slot->is_u8res == is_u8res && slot->tex3d && slot->surf3d && slot->d_params)
        return 0;

    destroy_lut_slot(ctx, slot);

    CUDA_ARRAY3D_DESCRIPTOR adesc;
    memset(&adesc, 0, sizeof(adesc));
    adesc.Width       = lut_n;
    adesc.Height      = lut_n;
    adesc.Depth       = lut_n;
    adesc.Format      = is_u8res ? CU_AD_FORMAT_UNSIGNED_INT8 : CU_AD_FORMAT_HALF;
    adesc.NumChannels = 4;
    adesc.Flags       = CUDA_ARRAY3D_SURFACE_LDST;

    ret = CHECK_CU(cu->cuArray3DCreate(&slot->array3d, &adesc));
    if (ret < 0)
        goto fail;

    CUDA_RESOURCE_DESC rdesc;
    memset(&rdesc, 0, sizeof(rdesc));
    rdesc.resType = CU_RESOURCE_TYPE_ARRAY;
    rdesc.res.array.hArray = slot->array3d;

    ret = CHECK_CU(s->cuSurfObjectCreate(&slot->surf3d, &rdesc));
    if (ret < 0)
        goto fail;

    CUDA_TEXTURE_DESC tdesc;
    memset(&tdesc, 0, sizeof(tdesc));
    tdesc.addressMode[0] = CU_TR_ADDRESS_MODE_CLAMP;
    tdesc.addressMode[1] = CU_TR_ADDRESS_MODE_CLAMP;
    tdesc.addressMode[2] = CU_TR_ADDRESS_MODE_CLAMP;
    tdesc.filterMode     = CU_TR_FILTER_MODE_LINEAR;
    tdesc.flags          = 2; /* CU_TRSF_NORMALIZED_COORDINATES */

    ret = CHECK_CU(cu->cuTexObjectCreate(&slot->tex3d, &rdesc, &tdesc, NULL));
    if (ret < 0)
        goto fail;

    ret = CHECK_CU(cu->cuMemAlloc(&slot->d_params, sizeof(SiloColorResolved)));
    if (ret < 0)
        goto fail;

    slot->lut_n = lut_n;
    slot->is_u8res = is_u8res;
    slot->has_3d_lut = 1;
    return 0;

fail:
    destroy_lut_slot(ctx, slot);
    return ret;
}

static av_cold int init(AVFilterContext *ctx)
{
    SiloTonemapCUDAContext *s = ctx->priv;
    int ret;

    ret = silo_ff_validate_options(ctx, &s->opt);
    if (ret < 0)
        return ret;

    if (!s->format_str || !strcmp(s->format_str, "nv12") || !strcmp(s->format_str, "same")) {
        s->out_fmt = AV_PIX_FMT_NV12;
    } else {
        s->out_fmt = av_get_pix_fmt(s->format_str);
        if (!format_in_list(s->out_fmt, supported_out_formats, FF_ARRAY_ELEMS(supported_out_formats))) {
            av_log(ctx, AV_LOG_ERROR, "Unsupported output pixel format: %s (expected nv12 or yuv420p)\n",
                   s->format_str);
            return AVERROR(EINVAL);
        }
    }

    silo_color_state_init(&s->color_state);
    s->last_raw_idx = -1;
    return 0;
}

static av_cold void uninit(AVFilterContext *ctx)
{
    SiloTonemapCUDAContext *s = ctx->priv;

    for (int i = 0; i < SILO_RAW_CACHE_SLOTS; i++)
        clear_raw_entry(&s->raw_cache[i]);

    if (s->hwctx) {
        CudaFunctions *cu = s->hwctx->internal->cuda_dl;
        CUcontext dummy;
        if (CHECK_CU(cu->cuCtxPushCurrent(s->hwctx->cuda_ctx)) >= 0) {
            free_scale_buffers(ctx);
            destroy_gamut_lut(ctx);
            for (int i = 0; i < SILO_LUT_CACHE_SLOTS; i++)
                destroy_lut_slot(ctx, &s->lut_cache[i]);
            if (s->cu_module) {
                CHECK_CU(cu->cuModuleUnload(s->cu_module));
                s->cu_module = NULL;
            }
            CHECK_CU(cu->cuCtxPopCurrent(&dummy));
        }
    }

    av_buffer_unref(&s->frames_ctx);
}

static av_cold int config_props(AVFilterLink *outlink)
{
    AVFilterContext *ctx = outlink->src;
    AVFilterLink *inlink = ctx->inputs[0];
    FilterLink *inl  = ff_filter_link(inlink);
    FilterLink *outl = ff_filter_link(outlink);
    SiloTonemapCUDAContext *s = ctx->priv;
    AVHWFramesContext *in_frames_ctx;
    AVHWFramesContext *out_frames_ctx;
    CudaFunctions *cu;
    CUcontext dummy;
    int ret;

    extern const unsigned char ff_silo_tonemap_ptx_data[];
    extern const unsigned int  ff_silo_tonemap_ptx_len;

    if (!inl->hw_frames_ctx) {
        av_log(ctx, AV_LOG_ERROR, "No CUDA hardware frames context provided on input\n");
        return AVERROR(EINVAL);
    }

    in_frames_ctx = (AVHWFramesContext *)inl->hw_frames_ctx->data;
    s->in_fmt = in_frames_ctx->sw_format;
    if (!format_in_list(s->in_fmt, supported_in_formats, FF_ARRAY_ELEMS(supported_in_formats))) {
        av_log(ctx, AV_LOG_ERROR, "Unsupported input sw format: %s\n",
               av_get_pix_fmt_name(s->in_fmt));
        return AVERROR(ENOSYS);
    }

    s->in_fmt_id  = pixfmt_to_silo_id(s->in_fmt);
    s->out_fmt_id = pixfmt_to_silo_id(s->out_fmt);
    if (s->in_fmt == AV_PIX_FMT_P010)
        s->in_inv_max = 1.0f / 1023.0f;
    else if (s->in_fmt == AV_PIX_FMT_P016)
        s->in_inv_max = 1.0f / 65535.0f;
    else
        s->in_inv_max = 1.0f / 255.0f;

    s->in_w = inlink->w;
    s->in_h = inlink->h;
    ret = silo_ff_resolve_scale_dims(s->in_w, s->in_h, s->opt.out_w, s->opt.out_h, &s->out_w, &s->out_h);
    if (ret < 0) {
        av_log(ctx, AV_LOG_ERROR, "Invalid scale dimensions w=%d h=%d for input %dx%d\n",
               s->opt.out_w, s->opt.out_h, s->in_w, s->in_h);
        return ret;
    }
    s->is_scaled = (s->out_w != s->in_w || s->out_h != s->in_h);
    s->use_mitchell_scaled = (s->is_scaled && s->opt.quality != SILO_QUALITY_FAST);
    s->need_3d_lut = !s->use_mitchell_scaled;

    outlink->w = s->out_w;
    outlink->h = s->out_h;
    if (s->is_scaled && inlink->sample_aspect_ratio.num) {
        outlink->sample_aspect_ratio = av_mul_q(
            (AVRational){ s->out_h * s->in_w, s->out_w * s->in_h },
            inlink->sample_aspect_ratio);
    } else {
        outlink->sample_aspect_ratio = inlink->sample_aspect_ratio;
    }

    if (s->opt.lut_size > 0) {
        s->lut_n = av_clip(s->opt.lut_size, 17, 65);
    } else {
        s->lut_n = (s->opt.quality == SILO_QUALITY_FAST) ? 49 : 65;
    }
    s->use_u8res = (s->opt.quality != SILO_QUALITY_ULTRA) ? 1 : 0;
    s->balanced  = (s->use_mitchell_scaled && s->opt.quality == SILO_QUALITY_BALANCED);
    if (s->balanced) {
        /* float LUT sampled once per output pixel after the resize */
        s->need_3d_lut = 1;
        s->use_u8res   = 0;
    }

    av_buffer_unref(&s->frames_ctx);
    s->frames_ctx = av_hwframe_ctx_alloc(in_frames_ctx->device_ref);
    if (!s->frames_ctx)
        return AVERROR(ENOMEM);

    out_frames_ctx = (AVHWFramesContext *)s->frames_ctx->data;
    out_frames_ctx->format    = AV_PIX_FMT_CUDA;
    out_frames_ctx->sw_format = s->out_fmt;
    out_frames_ctx->width     = FFALIGN(s->out_w, 32);
    out_frames_ctx->height    = FFALIGN(s->out_h, 32);

    ret = av_hwframe_ctx_init(s->frames_ctx);
    if (ret < 0)
        return ret;

    av_buffer_unref(&outl->hw_frames_ctx);
    outl->hw_frames_ctx = av_buffer_ref(s->frames_ctx);
    if (!outl->hw_frames_ctx)
        return AVERROR(ENOMEM);

    s->hwctx = in_frames_ctx->device_ctx->hwctx;
    cu = s->hwctx->internal->cuda_dl;

    s->cuSurfObjectCreate  = (tcuSurfObjectCreate *)SILO_CUDA_SYM(cu->lib, "cuSurfObjectCreate");
    s->cuSurfObjectDestroy = (tcuSurfObjectDestroy *)SILO_CUDA_SYM(cu->lib, "cuSurfObjectDestroy");
    if (!s->cuSurfObjectCreate || !s->cuSurfObjectDestroy) {
        av_log(ctx, AV_LOG_ERROR, "CUDA driver missing cuSurfObjectCreate/Destroy\n");
        return AVERROR(ENOSYS);
    }

    ret = CHECK_CU(cu->cuCtxPushCurrent(s->hwctx->cuda_ctx));
    if (ret < 0)
        return ret;

    if (!s->cu_module) {
        ret = ff_cuda_load_module(ctx, s->hwctx, &s->cu_module,
                                  ff_silo_tonemap_ptx_data, ff_silo_tonemap_ptx_len);
        if (ret < 0)
            goto fail_pop;
    }

    ret = CHECK_CU(cu->cuModuleGetFunction(&s->cu_func_gamut_lut_gen, s->cu_module, "silo_gamut_lut_gen_u16"));
    if (ret < 0) goto fail_pop;
    ret = CHECK_CU(cu->cuModuleGetFunction(&s->cu_func_lut_u8res, s->cu_module, "silo_lut_gen_u8res"));
    if (ret < 0) goto fail_pop;
    ret = CHECK_CU(cu->cuModuleGetFunction(&s->cu_func_lut_f16, s->cu_module, "silo_lut_gen_f16"));
    if (ret < 0) goto fail_pop;
    ret = CHECK_CU(cu->cuModuleGetFunction(&s->cu_func_p010_u8res_bilerp, s->cu_module, "silo_tonemap_p010_nv12_4x2_u8res_bilerp"));
    if (ret < 0) goto fail_pop;
    ret = CHECK_CU(cu->cuModuleGetFunction(&s->cu_func_p010_u8res_fast, s->cu_module, "silo_tonemap_p010_nv12_4x2_u8res_fast"));
    if (ret < 0) goto fail_pop;
    ret = CHECK_CU(cu->cuModuleGetFunction(&s->cu_func_p010_f16_ultra, s->cu_module, "silo_tonemap_p010_nv12_4x2_f16_ultra"));
    if (ret < 0) goto fail_pop;
    ret = CHECK_CU(cu->cuModuleGetFunction(&s->cu_func_generic_2x2, s->cu_module, "silo_tonemap_generic_2x2"));
    if (ret < 0) goto fail_pop;
    ret = CHECK_CU(cu->cuModuleGetFunction(&s->cu_func_scale_p010, s->cu_module, "silo_tonemap_scale_p010_nv12"));
    if (ret < 0) goto fail_pop;
    ret = CHECK_CU(cu->cuModuleGetFunction(&s->cu_func_scale_generic, s->cu_module, "silo_tonemap_scale_generic"));
    if (ret < 0) goto fail_pop;
    ret = CHECK_CU(cu->cuModuleGetFunction(&s->cu_func_mitchell_h_y, s->cu_module, "silo_mitchell_h_y"));
    if (ret < 0) goto fail_pop;
    ret = CHECK_CU(cu->cuModuleGetFunction(&s->cu_func_mitchell_h_uv, s->cu_module, "silo_mitchell_h_uv"));
    if (ret < 0) goto fail_pop;
    ret = CHECK_CU(cu->cuModuleGetFunction(&s->cu_func_mitchell_v_tonemap_444, s->cu_module, "silo_mitchell_v_tonemap_444"));
    if (ret < 0) goto fail_pop;
    ret = CHECK_CU(cu->cuModuleGetFunction(&s->cu_func_chroma_h_mitchell_420, s->cu_module, "silo_chroma_h_mitchell_420"));
    if (ret < 0) goto fail_pop;
    ret = CHECK_CU(cu->cuModuleGetFunction(&s->cu_func_chroma_v_mitchell_420, s->cu_module, "silo_chroma_v_mitchell_420"));
    if (ret < 0) goto fail_pop;
    ret = CHECK_CU(cu->cuModuleGetFunction(&s->cu_func_dovi_linearize_4k, s->cu_module, "silo_dovi_linearize_4k"));
    if (ret < 0) goto fail_pop;
    ret = CHECK_CU(cu->cuModuleGetFunction(&s->cu_func_mitchell_h_rgb, s->cu_module, "silo_mitchell_h_rgb"));
    if (ret < 0) goto fail_pop;
    ret = CHECK_CU(cu->cuModuleGetFunction(&s->cu_func_mitchell_v_tonemap_rgb, s->cu_module, "silo_mitchell_v_tonemap_rgb"));
    if (ret < 0) goto fail_pop;
    {
        static const char *const tab_tp_names[3] = { "8", "12", "16" };
        char name[64];
        for (int i = 0; i < 3; i++) {
            snprintf(name, sizeof(name), "silo_tab_h_y_%s", tab_tp_names[i]);
            ret = CHECK_CU(cu->cuModuleGetFunction(&s->cu_func_tab_h_y[i], s->cu_module, name));
            if (ret < 0) goto fail_pop;
            snprintf(name, sizeof(name), "silo_tab_v_tonemap_444_%s", tab_tp_names[i]);
            ret = CHECK_CU(cu->cuModuleGetFunction(&s->cu_func_tab_v_tm[i], s->cu_module, name));
            if (ret < 0) goto fail_pop;
            snprintf(name, sizeof(name), "silo_tab_v_tonemap_444_lut_%s", tab_tp_names[i]);
            ret = CHECK_CU(cu->cuModuleGetFunction(&s->cu_func_tab_v_tm_lut[i], s->cu_module, name));
            if (ret < 0) goto fail_pop;
        }
        ret = CHECK_CU(cu->cuModuleGetFunction(&s->cu_func_tab_h_uv, s->cu_module, "silo_tab_h_uv_8"));
        if (ret < 0) goto fail_pop;
    }

    for (int i = 0; i < SILO_RAW_CACHE_SLOTS; i++)
        clear_raw_entry(&s->raw_cache[i]);
    s->last_raw_idx = -1;
    for (int i = 0; i < SILO_LUT_CACHE_SLOTS; i++)
        destroy_lut_slot(ctx, &s->lut_cache[i]);

    if (s->use_mitchell_scaled) {
        ret = alloc_scale_buffers(ctx);
        if (ret < 0)
            goto fail_pop;
        ret = setup_mitchell_tables(ctx);
        if (ret < 0)
            goto fail_pop;
        if (s->balanced && !s->tab_tp)
            av_log(ctx, AV_LOG_WARNING, "quality=balanced supports reductions up to 8:1 here; "
                   "%dx%d -> %dx%d uses the quality=high kernels.\n", s->in_w, s->in_h, s->out_w, s->out_h);
    } else {
        free_scale_buffers(ctx);
        free_mitchell_tables(ctx);
    }

    CHECK_CU(cu->cuCtxPopCurrent(&dummy));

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

fail_pop:
    CHECK_CU(cu->cuCtxPopCurrent(&dummy));
    return ret;
}

static int acquire_lut_slot(AVFilterContext *ctx, const AVFrame *in, int *out_slot_idx)
{
    SiloTonemapCUDAContext *s = ctx->priv;
    CudaFunctions *cu = s->hwctx->internal->cuda_dl;

    uint64_t props_key = ((uint64_t)(uint32_t)in->color_trc)
                       | ((uint64_t)(uint32_t)in->color_primaries << 16)
                       | ((uint64_t)(uint32_t)in->colorspace << 32)
                       | ((uint64_t)(uint32_t)in->color_range << 48);

    const AVFrameSideData *sds[4];
    collect_hdr_side_data(in, &s->opt, sds);

    /* Fast path 1: O(1) pinned AVBuffer pointer identity on last-used entry */
    if (s->last_raw_idx >= 0) {
        const SiloRawMetaEntry *e = &s->raw_cache[s->last_raw_idx];
        if (raw_entry_ptr_matches(e, props_key, sds)) {
            SiloLutSlot *slot = &s->lut_cache[e->slot_idx];
            if (slot->valid && slot->hash == e->lut_hash) {
                slot->last_used = ++s->lru_clock;
                *out_slot_idx = e->slot_idx;
                return 0;
            }
        }
    }

    /* Fast path 2: scan 32-entry pointer-pinned cache */
    for (int i = 0; i < SILO_RAW_CACHE_SLOTS; i++) {
        const SiloRawMetaEntry *e = &s->raw_cache[i];
        if (raw_entry_ptr_matches(e, props_key, sds)) {
            SiloLutSlot *slot = &s->lut_cache[e->slot_idx];
            if (slot->valid && slot->hash == e->lut_hash) {
                slot->last_used = ++s->lru_clock;
                s->last_raw_idx = i;
                *out_slot_idx = e->slot_idx;
                return 0;
            }
        }
    }

    /* Fast path 3: 128-bit content hash for freshly allocated identical metadata */
    uint64_t c_lo, c_hi;
    compute_content_hash(props_key, sds, &c_lo, &c_hi);
    for (int i = 0; i < SILO_RAW_CACHE_SLOTS; i++) {
        const SiloRawMetaEntry *e = &s->raw_cache[i];
        if (e->valid && e->content_lo == c_lo && e->content_hi == c_hi) {
            SiloLutSlot *slot = &s->lut_cache[e->slot_idx];
            if (slot->valid && slot->hash == e->lut_hash) {
                slot->last_used = ++s->lru_clock;
                s->last_raw_idx = i;
                *out_slot_idx = e->slot_idx;
                return 0;
            }
        }
    }

    /* Slow path: resolve color science and lookup / build GPU 3D LUT */
    SiloFrameColorDesc desc;
    SiloColorResolved resolved;
    silo_ff_extract_frame_color_desc(in, s->in_fmt, &s->opt, &desc);
    silo_color_resolve(&s->color_state, &desc, &resolved);

    int slot_idx = -1;
    for (int i = 0; i < SILO_LUT_CACHE_SLOTS; i++) {
        if (s->lut_cache[i].valid && s->lut_cache[i].hash == resolved.hash) {
            slot_idx = i;
            break;
        }
    }

    if (slot_idx < 0) {
        uint64_t oldest = UINT64_MAX;
        slot_idx = 0;
        for (int i = 0; i < SILO_LUT_CACHE_SLOTS; i++) {
            if (!s->lut_cache[i].valid) {
                slot_idx = i;
                break;
            }
            if (s->lut_cache[i].last_used < oldest) {
                oldest = s->lut_cache[i].last_used;
                slot_idx = i;
            }
        }

        SiloLutSlot *slot = &s->lut_cache[slot_idx];
        int ret = ensure_lut_slot_storage(ctx, slot, s->lut_n, s->use_u8res, s->need_3d_lut);
        if (ret < 0)
            return ret;

        ret = CHECK_CU(cu->cuMemcpyHtoDAsync(slot->d_params, &resolved, sizeof(resolved),
                                             s->hwctx->stream));
        if (ret < 0)
            return ret;

        int need_gamut = (resolved.need_gamut_map && resolved.gamut_mode == SILO_GAMUT_PERCEPTUAL);
        uint64_t ghash = need_gamut ? compute_gamut_lut_hash(&resolved) : 0;
        if (need_gamut) {
            ret = ensure_gamut_lut(ctx, slot->d_params, ghash);
            if (ret < 0)
                return ret;
        }
        CUtexObject gtex = need_gamut ? s->gamut_tex : 0;

        if (s->need_3d_lut) {
            int lut_n = s->lut_n;
            void *gen_args[] = { &slot->surf3d, &slot->d_params, &gtex, &lut_n };
            CUfunction gen_fn = s->use_u8res ? s->cu_func_lut_u8res : s->cu_func_lut_f16;
            ret = CHECK_CU(cu->cuLaunchKernel(gen_fn,
                                              DIV_UP(lut_n, 8), DIV_UP(lut_n, 8), DIV_UP(lut_n, 4),
                                              8, 8, 4,
                                              0, s->hwctx->stream, gen_args, NULL));
            if (ret < 0)
                return ret;

            float n_scale  = (float)(lut_n - 1) / (float)lut_n;
            float n_offset = 0.5f / (float)lut_n;
            for (int c = 0; c < 3; c++) {
                slot->tex_scale[c]  = s->in_inv_max * resolved.lut_scale[c] * n_scale;
                slot->tex_offset[c] = resolved.lut_offset[c] * n_scale + n_offset;
            }
        }
        slot->is_dovi_ipt = resolved.src_is_dovi_ipt;
        slot->need_gamut_lut = need_gamut;
        slot->gamut_hash = ghash;
        slot->hash  = resolved.hash;
        slot->valid = 1;
    }

    s->lut_cache[slot_idx].last_used = ++s->lru_clock;

    int raw_idx = s->raw_cache_next;
    s->raw_cache_next = (s->raw_cache_next + 1) % SILO_RAW_CACHE_SLOTS;
    SiloRawMetaEntry *entry = &s->raw_cache[raw_idx];
    clear_raw_entry(entry);
    entry->valid      = 1;
    entry->props_key  = props_key;
    entry->content_lo = c_lo;
    entry->content_hi = c_hi;
    entry->lut_hash   = resolved.hash;
    entry->slot_idx   = slot_idx;
    for (int k = 0; k < 4; k++) {
        if (sds[k] && sds[k]->buf) {
            entry->pinned_buf[k]  = av_buffer_ref(sds[k]->buf);
            entry->pinned_data[k] = sds[k]->data;
            entry->pinned_size[k] = sds[k]->size;
        }
    }
    s->last_raw_idx = raw_idx;

    *out_slot_idx = slot_idx;
    return 0;
}

static inline void strip_hdr_side_data_fast(AVFrame *f)
{
    for (int i = f->nb_side_data - 1; i >= 0; i--) {
        enum AVFrameSideDataType t = f->side_data[i]->type;
        if (t == AV_FRAME_DATA_MASTERING_DISPLAY_METADATA ||
            t == AV_FRAME_DATA_CONTENT_LIGHT_LEVEL ||
            t == AV_FRAME_DATA_DYNAMIC_HDR_PLUS ||
            t == AV_FRAME_DATA_DOVI_METADATA ||
            t == AV_FRAME_DATA_DOVI_RPU_BUFFER) {
            av_buffer_unref(&f->side_data[i]->buf);
            av_dict_free(&f->side_data[i]->metadata);
            av_freep(&f->side_data[i]);
            f->nb_side_data--;
            if (i < f->nb_side_data)
                f->side_data[i] = f->side_data[f->nb_side_data];
        }
    }
}

static int filter_frame(AVFilterLink *inlink, AVFrame *in)
{
    AVFilterContext *ctx     = inlink->dst;
    AVFilterLink    *outlink = ctx->outputs[0];
    SiloTonemapCUDAContext *s = ctx->priv;
    CudaFunctions *cu = s->hwctx->internal->cuda_dl;
    AVFrame *out = NULL;
    CUcontext dummy;
    int pushed = 0;
    int slot_idx = 0;
    int ret;

    out = av_frame_alloc();
    if (!out) {
        ret = AVERROR(ENOMEM);
        goto fail;
    }

    ret = av_hwframe_get_buffer(s->frames_ctx, out, 0);
    if (ret < 0)
        goto fail;

    ret = CHECK_CU(cu->cuCtxPushCurrent(s->hwctx->cuda_ctx));
    if (ret < 0)
        goto fail;
    pushed = 1;

    ret = acquire_lut_slot(ctx, in, &slot_idx);
    if (ret < 0)
        goto fail;

    /* Strip HDR side data on `in` before copy_props to avoid needless alloc/ref/free on `out` */
    if (in->nb_side_data > 0)
        strip_hdr_side_data_fast(in);

    ret = av_frame_copy_props(out, in);
    if (ret < 0)
        goto fail;

    out->width  = s->out_w;
    out->height = s->out_h;
    if (s->is_scaled) {
        out->sample_aspect_ratio = outlink->sample_aspect_ratio;
        out->crop_top = out->crop_bottom = out->crop_left = out->crop_right = 0;
    }
    if (s->use_mitchell_scaled)
        out->chroma_location = AVCHROMA_LOC_LEFT;
    out->color_trc       = (enum AVColorTransferCharacteristic)(s->opt.transfer >= 0 ? s->opt.transfer : AVCOL_TRC_BT709);
    out->colorspace      = (enum AVColorSpace)(s->opt.matrix >= 0 ? s->opt.matrix : AVCOL_SPC_BT709);
    out->color_primaries = (enum AVColorPrimaries)(s->opt.primaries >= 0 ? s->opt.primaries : AVCOL_PRI_BT709);
    out->color_range     = (enum AVColorRange)(s->opt.range >= 0 ? s->opt.range : AVCOL_RANGE_MPEG);

    {
        const SiloLutSlot *slot = &s->lut_cache[slot_idx];
        CUdeviceptr src_y  = (CUdeviceptr)in->data[0];
        CUdeviceptr src_u  = (CUdeviceptr)in->data[1];
        CUdeviceptr src_v  = (CUdeviceptr)in->data[2];
        CUdeviceptr dst_y  = (CUdeviceptr)out->data[0];
        CUdeviceptr dst_u  = (CUdeviceptr)out->data[1];
        CUdeviceptr dst_v  = (CUdeviceptr)out->data[2];
        int src_y_stride   = in->linesize[0];
        int src_u_stride   = in->linesize[1];
        int src_v_stride   = in->linesize[2];
        int dst_y_stride   = out->linesize[0];
        int dst_u_stride   = out->linesize[1];
        int dst_v_stride   = out->linesize[2];
        CUtexObject tex3d  = slot->tex3d;
        float sy = slot->tex_scale[0],  oy = slot->tex_offset[0];
        float su = slot->tex_scale[1],  ou = slot->tex_offset[1];
        float sv = slot->tex_scale[2],  ov = slot->tex_offset[2];
        int is_u8res = slot->is_u8res;

        if (s->use_mitchell_scaled) {
            int iw = s->in_w, ih = s->in_h, ow = s->out_w, oh = s->out_h;
            int in_cw = (iw + 1) >> 1, in_ch = (ih + 1) >> 1;
            int out_cw = (ow + 1) >> 1, out_ch = (oh + 1) >> 1;
            int in_fid = s->in_fmt_id, out_fid = s->out_fmt_id;
            int dither = s->opt.dither;
            float inv_max = s->in_inv_max;
            float chroma_shift_x, chroma_shift_y;
            CUdeviceptr d_params = slot->d_params;
            if (slot->need_gamut_lut) {
                ret = ensure_gamut_lut(ctx, d_params, slot->gamut_hash);
                if (ret < 0)
                    goto fail;
            }
            CUtexObject gamut_tex = slot->need_gamut_lut ? s->gamut_tex : 0;

            extract_chroma_shifts(in->chroma_location, &chroma_shift_x, &chroma_shift_y);
            /* Dolby Vision keeps the generic kernels: its passes are bound by the 4K reshape, not the taps. */
            const int use_tab = (!slot->is_dovi_ipt || s->balanced) &&
                                ensure_mitchell_chroma_tables(ctx, chroma_shift_x, chroma_shift_y);
            const int lut_eval = use_tab && s->balanced;
            const int ti = s->tab_idx;

            if (slot->is_dovi_ipt && !lut_eval) {
                ret = ensure_dovi_scale_buffers(ctx);
                if (ret < 0)
                    goto fail;

                CUdeviceptr d_r  = s->d_dovi_rgb;
                CUdeviceptr d_g  = s->d_dovi_rgb + s->dovi_in_plane_bytes;
                CUdeviceptr d_b  = s->d_dovi_rgb + s->dovi_in_plane_bytes * 2;
                CUdeviceptr d_hr = s->d_dovi_hrgb;
                CUdeviceptr d_hg = s->d_dovi_hrgb + s->dovi_h_plane_bytes;
                CUdeviceptr d_hb = s->d_dovi_hrgb + s->dovi_h_plane_bytes * 2;

                void *lin_args[] = {
                    &src_y, &src_u, &src_v,
                    &src_y_stride, &src_u_stride, &src_v_stride,
                    &d_r, &d_g, &d_b,
                    &iw, &ih, &in_fid, &inv_max,
                    &chroma_shift_x, &chroma_shift_y, &d_params, &gamut_tex
                };
                ret = CHECK_CU(cu->cuLaunchKernel(s->cu_func_dovi_linearize_4k,
                                                  DIV_UP(iw, 32), DIV_UP(ih, 8), 1,
                                                  32, 8, 1,
                                                  0, s->hwctx->stream, lin_args, NULL));
                if (ret < 0) goto fail;

                void *hrgb_args[] = {
                    &d_r, &d_g, &d_b,
                    &d_hr, &d_hg, &d_hb,
                    &iw, &ih, &ow
                };
                ret = CHECK_CU(cu->cuLaunchKernel(s->cu_func_mitchell_h_rgb,
                                                  DIV_UP(ow, 32), DIV_UP(ih, 8), 1,
                                                  32, 8, 1,
                                                  0, s->hwctx->stream, hrgb_args, NULL));
                if (ret < 0) goto fail;

                void *vrgb_args[] = {
                    &d_hr, &d_hg, &d_hb,
                    &dst_y, &dst_y_stride, &s->d_tm_uv,
                    &ih, &ow, &oh, &dither, &d_params, &gamut_tex
                };
                ret = CHECK_CU(cu->cuLaunchKernel(s->cu_func_mitchell_v_tonemap_rgb,
                                                  DIV_UP(ow, 32), DIV_UP(oh, 8), 1,
                                                  32, 8, 1,
                                                  0, s->hwctx->stream, vrgb_args, NULL));
                if (ret < 0) goto fail;
            } else {
                if (use_tab) {
                    void *hy_args[] = {
                        &src_y, &src_y_stride, &s->d_horiz_y, &s->d_tab[0],
                        &iw, &ih, &ow, &in_fid, &inv_max
                    };
                    ret = CHECK_CU(cu->cuLaunchKernel(s->cu_func_tab_h_y[ti],
                                                      DIV_UP(ow, 32), DIV_UP(DIV_UP(ih, SILO_TAB_ROWS), 8), 1,
                                                      32, 8, 1,
                                                      0, s->hwctx->stream, hy_args, NULL));
                    if (ret < 0) goto fail;

                    void *huv_args[] = {
                        &src_u, &src_v, &src_u_stride, &src_v_stride, &s->d_horiz_uv, &s->d_tab[2],
                        &in_cw, &in_ch, &ow, &in_fid, &inv_max
                    };
                    ret = CHECK_CU(cu->cuLaunchKernel(s->cu_func_tab_h_uv,
                                                      DIV_UP(ow, 32), DIV_UP(DIV_UP(in_ch, SILO_TAB_ROWS), 8), 1,
                                                      32, 8, 1,
                                                      0, s->hwctx->stream, huv_args, NULL));
                    if (ret < 0) goto fail;

                    /* LUT coordinates for samples already normalised to [0, 1] */
                    float lsy = sy / inv_max, lsu = su / inv_max, lsv = sv / inv_max;
                    void *vtm_args[] = {
                        &s->d_horiz_y, &s->d_horiz_uv,
                        &dst_y, &dst_y_stride, &s->d_tm_uv, &s->d_tab[1], &s->d_tab[3],
                        &ih, &in_ch, &ow, &oh, &dither, &d_params, &gamut_tex,
                        &tex3d, &lsy, &oy, &lsu, &ou, &lsv, &ov
                    };
                    ret = CHECK_CU(cu->cuLaunchKernel(lut_eval ? s->cu_func_tab_v_tm_lut[ti] : s->cu_func_tab_v_tm[ti],
                                                      DIV_UP(ow, 32), DIV_UP(oh, 8), 1,
                                                      32, 8, 1,
                                                      0, s->hwctx->stream, vtm_args, NULL));
                    if (ret < 0) goto fail;
                } else {
                    void *hy_args[] = {
                        &src_y, &src_y_stride, &s->d_horiz_y,
                        &iw, &ih, &ow, &in_fid, &inv_max
                    };
                    ret = CHECK_CU(cu->cuLaunchKernel(s->cu_func_mitchell_h_y,
                                                      DIV_UP(ow, 32), DIV_UP(ih, 8), 1,
                                                      32, 8, 1,
                                                      0, s->hwctx->stream, hy_args, NULL));
                    if (ret < 0) goto fail;

                    void *huv_args[] = {
                        &src_u, &src_v, &src_u_stride, &src_v_stride, &s->d_horiz_uv,
                        &in_cw, &in_ch, &ow, &in_fid, &inv_max, &chroma_shift_x
                    };
                    ret = CHECK_CU(cu->cuLaunchKernel(s->cu_func_mitchell_h_uv,
                                                      DIV_UP(ow, 32), DIV_UP(in_ch, 8), 1,
                                                      32, 8, 1,
                                                      0, s->hwctx->stream, huv_args, NULL));
                    if (ret < 0) goto fail;

                    void *vtm_args[] = {
                        &s->d_horiz_y, &s->d_horiz_uv,
                        &dst_y, &dst_y_stride, &s->d_tm_uv,
                        &ih, &in_ch, &ow, &oh, &dither, &chroma_shift_y, &d_params, &gamut_tex
                    };
                    ret = CHECK_CU(cu->cuLaunchKernel(s->cu_func_mitchell_v_tonemap_444,
                                                      DIV_UP(ow, 32), DIV_UP(oh, 8), 1,
                                                      32, 8, 1,
                                                      0, s->hwctx->stream, vtm_args, NULL));
                    if (ret < 0) goto fail;
                }
            }

            /* Separable 4:4:4 -> 4:2:0 Mitchell chroma downsampling (reuses d_horiz_uv) */
            void *ch_args[] = {
                &s->d_tm_uv, &s->d_horiz_uv,
                &ow, &oh, &out_cw
            };
            ret = CHECK_CU(cu->cuLaunchKernel(s->cu_func_chroma_h_mitchell_420,
                                              DIV_UP(out_cw, 32), DIV_UP(oh, 8), 1,
                                              32, 8, 1,
                                              0, s->hwctx->stream, ch_args, NULL));
            if (ret < 0) goto fail;

            void *cv_args[] = {
                &s->d_horiz_uv, &dst_u, &dst_v,
                &dst_u_stride, &dst_v_stride,
                &out_cw, &oh, &out_ch, &out_fid, &dither
            };
            ret = CHECK_CU(cu->cuLaunchKernel(s->cu_func_chroma_v_mitchell_420,
                                              DIV_UP(out_cw, 32), DIV_UP(out_ch, 8), 1,
                                              32, 8, 1,
                                              0, s->hwctx->stream, cv_args, NULL));
        } else if (!s->is_scaled && s->in_fmt == AV_PIX_FMT_P010 &&
            s->out_fmt == AV_PIX_FMT_NV12 && !s->opt.dither) {
            int w = s->in_w, h = s->in_h;
            float sy16 = sy * (1.0f / 64.0f);
            float su16 = su * (1.0f / 64.0f);
            float sv16 = sv * (1.0f / 64.0f);
            void *args[] = {
                &src_y, &src_u, &dst_y, &dst_u,
                &src_y_stride, &src_u_stride, &dst_y_stride, &dst_u_stride,
                &w, &h, &tex3d,
                &sy16, &oy, &su16, &ou, &sv16, &ov
            };
            if (is_u8res) {
                CUfunction fn = (s->opt.quality == SILO_QUALITY_FAST)
                              ? s->cu_func_p010_u8res_fast
                              : s->cu_func_p010_u8res_bilerp;
                int gx = DIV_UP(DIV_UP(w, 4), 32);
                int gy = DIV_UP(DIV_UP(h, 2), 4);
                ret = CHECK_CU(cu->cuLaunchKernel(fn, gx, gy, 1, 32, 4, 1,
                                                  0, s->hwctx->stream, args, NULL));
            } else {
                int gx = DIV_UP(DIV_UP(w, 4), 32);
                int gy = DIV_UP(DIV_UP(h, 2), 8);
                ret = CHECK_CU(cu->cuLaunchKernel(s->cu_func_p010_f16_ultra, gx, gy, 1, 32, 8, 1,
                                                  0, s->hwctx->stream, args, NULL));
            }
        } else if (!s->is_scaled) {
            int w = s->in_w, h = s->in_h;
            int in_fid = s->in_fmt_id, out_fid = s->out_fmt_id;
            int dither = s->opt.dither;
            void *args[] = {
                &src_y, &src_u, &src_v, &dst_y, &dst_u, &dst_v,
                &src_y_stride, &src_u_stride, &src_v_stride,
                &dst_y_stride, &dst_u_stride, &dst_v_stride,
                &w, &h, &in_fid, &out_fid, &dither, &is_u8res, &tex3d,
                &sy, &oy, &su, &ou, &sv, &ov
            };
            int gx = DIV_UP(DIV_UP(w, 2), 32);
            int gy = DIV_UP(DIV_UP(h, 2), 8);
            ret = CHECK_CU(cu->cuLaunchKernel(s->cu_func_generic_2x2, gx, gy, 1, 32, 8, 1,
                                              0, s->hwctx->stream, args, NULL));
        } else if (s->in_fmt == AV_PIX_FMT_P010 && s->out_fmt == AV_PIX_FMT_NV12) {
            int iw = s->in_w, ih = s->in_h, ow = s->out_w, oh = s->out_h;
            int dither = s->opt.dither;
            float sy16 = sy * (1.0f / 64.0f);
            float su16 = su * (1.0f / 64.0f);
            float sv16 = sv * (1.0f / 64.0f);
            void *args[] = {
                &src_y, &src_u, &dst_y, &dst_u,
                &src_y_stride, &src_u_stride, &dst_y_stride, &dst_u_stride,
                &iw, &ih, &ow, &oh, &dither, &is_u8res, &tex3d,
                &sy16, &oy, &su16, &ou, &sv16, &ov
            };
            int gx = DIV_UP(DIV_UP(ow, 4), 32);
            int gy = DIV_UP(DIV_UP(oh, 2), 8);
            ret = CHECK_CU(cu->cuLaunchKernel(s->cu_func_scale_p010, gx, gy, 1, 32, 8, 1,
                                              0, s->hwctx->stream, args, NULL));
        } else {
            int iw = s->in_w, ih = s->in_h, ow = s->out_w, oh = s->out_h;
            int in_fid = s->in_fmt_id, out_fid = s->out_fmt_id;
            int dither = s->opt.dither;
            void *args[] = {
                &src_y, &src_u, &src_v, &dst_y, &dst_u, &dst_v,
                &src_y_stride, &src_u_stride, &src_v_stride,
                &dst_y_stride, &dst_u_stride, &dst_v_stride,
                &iw, &ih, &ow, &oh, &in_fid, &out_fid, &dither, &is_u8res, &tex3d,
                &sy, &oy, &su, &ou, &sv, &ov
            };
            int gx = DIV_UP(DIV_UP(ow, 2), 32);
            int gy = DIV_UP(DIV_UP(oh, 2), 8);
            ret = CHECK_CU(cu->cuLaunchKernel(s->cu_func_scale_generic, gx, gy, 1, 32, 8, 1,
                                              0, s->hwctx->stream, args, NULL));
        }
        if (ret < 0)
            goto fail;
    }

    ret = CHECK_CU(cu->cuCtxPopCurrent(&dummy));
    pushed = 0;
    if (ret < 0)
        goto fail;

    av_frame_free(&in);
    return ff_filter_frame(outlink, out);

fail:
    if (pushed)
        CHECK_CU(cu->cuCtxPopCurrent(&dummy));
    av_frame_free(&in);
    av_frame_free(&out);
    return ret;
}

static int query_formats(AVFilterContext *avctx)
{
    SiloTonemapCUDAContext *s = avctx->priv;
    AVFilterFormats *formats;
    int ret;
    static const enum AVPixelFormat pix_fmts[] = { AV_PIX_FMT_CUDA, AV_PIX_FMT_NONE };

    formats = ff_make_format_list(pix_fmts);
    if ((ret = ff_formats_ref(formats, &avctx->inputs[0]->outcfg.formats)) < 0)
        return ret;
    if ((ret = ff_formats_ref(formats, &avctx->outputs[0]->incfg.formats)) < 0)
        return ret;

    if ((ret = ff_formats_ref(ff_all_color_spaces(),
                              &avctx->inputs[0]->outcfg.color_spaces)) < 0)
        return ret;
    if ((ret = ff_formats_ref(ff_all_color_ranges(),
                              &avctx->inputs[0]->outcfg.color_ranges)) < 0)
        return ret;

    formats = ff_make_formats_list_singleton(s->opt.matrix >= 0 ? s->opt.matrix : AVCOL_SPC_BT709);
    if ((ret = ff_formats_ref(formats, &avctx->outputs[0]->incfg.color_spaces)) < 0)
        return ret;

    formats = ff_make_formats_list_singleton(s->opt.range >= 0 ? s->opt.range : AVCOL_RANGE_MPEG);
    if ((ret = ff_formats_ref(formats, &avctx->outputs[0]->incfg.color_ranges)) < 0)
        return ret;

    return 0;
}

#define OFFSET(x) offsetof(SiloTonemapCUDAContext, x)
static const AVOption silo_tonemap_cuda_options[] = {
    SILO_TONEMAP_COMMON_OPTIONS(SiloTonemapCUDAContext, opt),
    { "format", "Output pixel format (nv12, yuv420p)", OFFSET(format_str), AV_OPT_TYPE_STRING, { .str = "nv12" }, .flags = SILO_TONEMAP_OPT_FLAGS },
    { NULL }
};

static const AVClass silo_tonemap_cuda_class = {
    .class_name = "silo_tonemap_cuda",
    .item_name  = av_default_item_name,
    .option     = silo_tonemap_cuda_options,
    .version    = LIBAVUTIL_VERSION_INT,
};

static const AVFilterPad silo_tonemap_cuda_inputs[] = {
    {
        .name         = "default",
        .type         = AVMEDIA_TYPE_VIDEO,
        .filter_frame = filter_frame,
    },
};

static const AVFilterPad silo_tonemap_cuda_outputs[] = {
    {
        .name         = "default",
        .type         = AVMEDIA_TYPE_VIDEO,
        .config_props = config_props,
    },
};

const FFFilter ff_vf_silo_tonemap_cuda = {
    .p.name        = "silo_tonemap_cuda",
    .p.description = NULL_IF_CONFIG_SMALL("Silo GPU-accelerated HDR-to-SDR tone mapping and scaling (CUDA)"),

    .init          = init,
    .uninit        = uninit,

    .priv_size     = sizeof(SiloTonemapCUDAContext),
    .p.priv_class  = &silo_tonemap_cuda_class,

    FILTER_INPUTS(silo_tonemap_cuda_inputs),
    FILTER_OUTPUTS(silo_tonemap_cuda_outputs),

    FILTER_QUERY_FUNC(query_formats),

    .flags_internal = FF_FILTER_FLAG_HWFRAME_AWARE,
};
