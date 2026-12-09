/*
 * Silo high-speed GPU 3D-LUT OpenCL HDR-to-SDR tone mapping filter
 * with optional fused downscale (w/h) and 16-slot LRU 3D-LUT cache.
 *
 * Uses portable OpenCL 1.2 staging buffer -> clEnqueueCopyBufferToImage
 * (no cl_khr_3d_image_writes or cl_khr_fp16 dependency) for universal
 * Intel Arc / QSV / VAAPI, AMD, and NVIDIA compatibility.
 *
 * Copyright (c) 2026 Silo Contributors
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#define CL_USE_DEPRECATED_OPENCL_1_2_APIS

#include "libavutil/bprint.h"
#include "libavutil/common.h"
#include "libavutil/imgutils.h"
#include "libavutil/mathematics.h"
#include "libavutil/mem.h"
#include "libavutil/opt.h"
#include "libavutil/pixdesc.h"

#include "avfilter.h"
#include "filters.h"
#include "formats.h"
#include "opencl.h"
#include "video.h"

#include "silo_color.h"
#include "silo_ff_common.h"

extern const char *ff_source_silo_tonemap_cl;

#define SILO_OCL_LUT_CACHE_SIZE      16
#define SILO_OCL_DOVI_LUT_CACHE_SIZE 4
#define SILO_OCL_DOVI_LUT_MAX_DIM    65

static const enum AVPixelFormat supported_in_formats[] = {
    AV_PIX_FMT_P010,
    AV_PIX_FMT_P012,
    AV_PIX_FMT_P016,
    AV_PIX_FMT_NV12,
    AV_PIX_FMT_YUV420P,
    AV_PIX_FMT_YUV420P16,
};

static const enum AVPixelFormat supported_out_formats[] = {
    AV_PIX_FMT_NV12,
    AV_PIX_FMT_YUV420P,
};

typedef struct SiloOCLLutEntry {
    uint64_t hash;
    uint64_t last_used;
    cl_mem   image3d;
    int      lut_size;
    int      is_dovi_pq_rgb_in;
} SiloOCLLutEntry;

typedef struct SiloTonemapOpenCLContext {
    OpenCLFilterContext ocf;

    SiloTonemapOptions opt;
    enum AVPixelFormat format;

    enum AVPixelFormat in_fmt;
    enum AVPixelFormat out_fmt;
    const AVPixFmtDescriptor *in_desc;
    const AVPixFmtDescriptor *out_desc;
    int in_planes;
    int out_planes;
    int in_w, in_h;
    int out_w, out_h;
    int is_scaled;
    int use_mitchell_scaled;
    int balanced;   /* quality=balanced: triangle resize tables, every source kind resized before the 3D LUT */
    int lut_size;
    float norm_scale;

    SiloColorState    color_state;
    SiloColorResolved resolved_staging;
    int               last_desc_valid;
    SiloFrameColorDesc last_desc;
    SiloColorResolved  last_resolved;
    int               uploaded_params_valid;
    uint64_t          uploaded_params_hash;

    int              initialised;
    cl_command_queue command_queue;
    cl_kernel        kernel_gamut_lut_gen;
    cl_kernel        kernel_dovi_pq_lut_gen;
    cl_kernel        kernel_lut_gen;
    cl_kernel        kernel_apply;
    cl_kernel        kernel_mitchell_h_y;
    cl_kernel        kernel_mitchell_h_uv;
    cl_kernel        kernel_mitchell_v_tm;
    cl_kernel        kernel_chroma_420;
    cl_kernel        kernel_dovi_h;
    cl_kernel        kernel_mitchell_v_tm_rgb;
    cl_mem           params_buf;
    cl_mem           lut_staging_buf;
    cl_mem           gamut_staging_buf;
    cl_mem           gamut_lut_img;
    cl_mem           dummy_gamut_img;
    uint64_t         gamut_lut_hash;
    int              gamut_lut_valid;
    cl_mem           horiz_y_img;
    cl_mem           horiz_uv_img;
    cl_mem           tm_uv_img;
    cl_mem           dovi_hrgb_img;

    cl_mem           hy_spans_buf;
    cl_mem           hy_taps_buf;
    cl_mem           vy_spans_buf;
    cl_mem           vy_taps_buf;
    cl_mem           huv_spans_buf;
    cl_mem           huv_taps_buf;
    cl_mem           vuv_spans_buf;
    cl_mem           vuv_taps_buf;
    cl_mem           dv_h_spans_buf;
    cl_mem           dv_h_weights_buf;
    int              uv_tables_valid;
    enum AVChromaLocation uv_tables_chroma_loc;

    SiloOCLLutEntry  lut_cache[SILO_OCL_LUT_CACHE_SIZE];
    SiloOCLLutEntry  dovi_pq_cache[SILO_OCL_DOVI_LUT_CACHE_SIZE];
    uint64_t         lru_counter;

    /* Intel block-IO path (see bio_setup) */
    int              opt_block_io;
    struct {
        int state;                       /* 0 = not tried, 1 = ready, -1 = unavailable for this stream */
        enum AVChromaLocation chroma_loc;
        int rows;                        /* output rows per thread in the vertical passes */
        cl_program program;
        cl_kernel  k_vy, k_final, k_c420_v, k_c420_h;   /* k_vy filters both source planes */
        cl_mem     img[6];
        /* Dolby Vision: reshape each source pixel once in the vertical pass, then filter PQ R'G'B' */
        int        dv_ok, dv_rows;
        cl_kernel  k_vdv, k_final_dv;
        cl_mem     img_dv[3];
    } bio;
} SiloTonemapOpenCLContext;

static void bio_free(AVFilterContext *avctx);

static int format_in_list(enum AVPixelFormat fmt,
                          const enum AVPixelFormat *list, int nb)
{
    for (int i = 0; i < nb; i++)
        if (list[i] == fmt)
            return 1;
    return 0;
}

static int resolve_lut_size(const SiloTonemapOptions *opt)
{
    if (opt->lut_size >= 17 && opt->lut_size <= 65)
        return opt->lut_size;
    if (opt->quality == SILO_QUALITY_FAST)
        return 49;
    return 65;
}

static av_cold int silo_tonemap_opencl_init(AVFilterContext *avctx)
{
    SiloTonemapOpenCLContext *ctx = avctx->priv;
    int err = silo_ff_validate_options(avctx, &ctx->opt);
    if (err < 0)
        return err;
    err = ff_opencl_filter_init(avctx);
    if (err < 0)
        return err;
    silo_color_state_init(&ctx->color_state);
    return 0;
}

static void silo_tonemap_opencl_release_cl(AVFilterContext *avctx)
{
    SiloTonemapOpenCLContext *ctx = avctx->priv;
    cl_int cle;

    for (int i = 0; i < SILO_OCL_LUT_CACHE_SIZE; i++) {
        CL_RELEASE_MEMORY(ctx->lut_cache[i].image3d);
        ctx->lut_cache[i].image3d = NULL;
        ctx->lut_cache[i].hash = 0;
        ctx->lut_cache[i].last_used = 0;
        ctx->lut_cache[i].lut_size = 0;
        ctx->lut_cache[i].is_dovi_pq_rgb_in = 0;
    }
    for (int i = 0; i < SILO_OCL_DOVI_LUT_CACHE_SIZE; i++) {
        CL_RELEASE_MEMORY(ctx->dovi_pq_cache[i].image3d);
        ctx->dovi_pq_cache[i].image3d = NULL;
        ctx->dovi_pq_cache[i].hash = 0;
        ctx->dovi_pq_cache[i].last_used = 0;
        ctx->dovi_pq_cache[i].lut_size = 0;
    }

    CL_RELEASE_MEMORY(ctx->dv_h_weights_buf);
    ctx->dv_h_weights_buf = NULL;
    CL_RELEASE_MEMORY(ctx->dv_h_spans_buf);
    ctx->dv_h_spans_buf = NULL;
    CL_RELEASE_MEMORY(ctx->vuv_taps_buf);
    ctx->vuv_taps_buf = NULL;
    CL_RELEASE_MEMORY(ctx->vuv_spans_buf);
    ctx->vuv_spans_buf = NULL;
    CL_RELEASE_MEMORY(ctx->huv_taps_buf);
    ctx->huv_taps_buf = NULL;
    CL_RELEASE_MEMORY(ctx->huv_spans_buf);
    ctx->huv_spans_buf = NULL;
    CL_RELEASE_MEMORY(ctx->vy_taps_buf);
    ctx->vy_taps_buf = NULL;
    CL_RELEASE_MEMORY(ctx->vy_spans_buf);
    ctx->vy_spans_buf = NULL;
    CL_RELEASE_MEMORY(ctx->hy_taps_buf);
    ctx->hy_taps_buf = NULL;
    CL_RELEASE_MEMORY(ctx->hy_spans_buf);
    ctx->hy_spans_buf = NULL;
    ctx->uv_tables_valid = 0;

    bio_free(avctx);
    CL_RELEASE_MEMORY(ctx->dovi_hrgb_img);
    ctx->dovi_hrgb_img = NULL;
    CL_RELEASE_MEMORY(ctx->tm_uv_img);
    ctx->tm_uv_img = NULL;
    CL_RELEASE_MEMORY(ctx->horiz_uv_img);
    ctx->horiz_uv_img = NULL;
    CL_RELEASE_MEMORY(ctx->horiz_y_img);
    ctx->horiz_y_img = NULL;

    CL_RELEASE_MEMORY(ctx->dummy_gamut_img);
    ctx->dummy_gamut_img = NULL;
    CL_RELEASE_MEMORY(ctx->gamut_lut_img);
    ctx->gamut_lut_img = NULL;
    CL_RELEASE_MEMORY(ctx->gamut_staging_buf);
    ctx->gamut_staging_buf = NULL;
    ctx->gamut_lut_valid = 0;
    ctx->gamut_lut_hash = 0;

    CL_RELEASE_MEMORY(ctx->lut_staging_buf);
    ctx->lut_staging_buf = NULL;

    CL_RELEASE_MEMORY(ctx->params_buf);
    ctx->params_buf = NULL;

    CL_RELEASE_KERNEL(ctx->kernel_mitchell_v_tm_rgb);
    ctx->kernel_mitchell_v_tm_rgb = NULL;
    CL_RELEASE_KERNEL(ctx->kernel_dovi_h);
    ctx->kernel_dovi_h = NULL;
    CL_RELEASE_KERNEL(ctx->kernel_chroma_420);
    ctx->kernel_chroma_420 = NULL;
    CL_RELEASE_KERNEL(ctx->kernel_mitchell_v_tm);
    ctx->kernel_mitchell_v_tm = NULL;
    CL_RELEASE_KERNEL(ctx->kernel_mitchell_h_uv);
    ctx->kernel_mitchell_h_uv = NULL;
    CL_RELEASE_KERNEL(ctx->kernel_mitchell_h_y);
    ctx->kernel_mitchell_h_y = NULL;

    CL_RELEASE_KERNEL(ctx->kernel_lut_gen);
    ctx->kernel_lut_gen = NULL;
    CL_RELEASE_KERNEL(ctx->kernel_dovi_pq_lut_gen);
    ctx->kernel_dovi_pq_lut_gen = NULL;
    CL_RELEASE_KERNEL(ctx->kernel_gamut_lut_gen);
    ctx->kernel_gamut_lut_gen = NULL;

    CL_RELEASE_KERNEL(ctx->kernel_apply);
    ctx->kernel_apply = NULL;

    if (ctx->command_queue) {
        cle = clReleaseCommandQueue(ctx->command_queue);
        if (cle != CL_SUCCESS)
            av_log(avctx, AV_LOG_ERROR, "Failed to release OpenCL command queue: %d.\n", cle);
        ctx->command_queue = NULL;
    }

    if (ctx->ocf.program) {
        cle = clReleaseProgram(ctx->ocf.program);
        if (cle != CL_SUCCESS)
            av_log(avctx, AV_LOG_ERROR, "Failed to release OpenCL program: %d.\n", cle);
        ctx->ocf.program = NULL;
    }

    ctx->uploaded_params_valid = 0;
    ctx->uploaded_params_hash = 0;
    ctx->initialised = 0;
}

static av_cold void silo_tonemap_opencl_uninit(AVFilterContext *avctx)
{
    silo_tonemap_opencl_release_cl(avctx);
    ff_opencl_filter_uninit(avctx);
}

/*
 * Build the OpenCL program directly with "-cl-finite-math-only" and WITHOUT
 * "-cl-unsafe-math-optimizations" (which ff_opencl_filter_load_program adds
 * unconditionally and which triggers Intel IGC 2.34.x pow/math miscompiles).
 */
static int silo_opencl_load_program(AVFilterContext *avctx, const char *src)
{
    SiloTonemapOpenCLContext *ctx = avctx->priv;
    cl_int cle;

    ctx->ocf.program = clCreateProgramWithSource(ctx->ocf.hwctx->context,
                                                 1, &src, NULL, &cle);
    if (!ctx->ocf.program || cle != CL_SUCCESS) {
        av_log(avctx, AV_LOG_ERROR, "Failed to create OpenCL program: %d.\n", cle);
        return AVERROR(EIO);
    }

    cle = clBuildProgram(ctx->ocf.program, 1, &ctx->ocf.hwctx->device_id,
                         "-cl-finite-math-only", NULL, NULL);
    if (cle != CL_SUCCESS) {
        size_t log_len = 0;
        av_log(avctx, AV_LOG_ERROR, "Failed to build OpenCL program: %d.\n", cle);
        if (clGetProgramBuildInfo(ctx->ocf.program, ctx->ocf.hwctx->device_id,
                                  CL_PROGRAM_BUILD_LOG, 0, NULL, &log_len) == CL_SUCCESS &&
            log_len > 0) {
            char *log_buf = av_malloc(log_len + 1);
            if (log_buf) {
                if (clGetProgramBuildInfo(ctx->ocf.program, ctx->ocf.hwctx->device_id,
                                          CL_PROGRAM_BUILD_LOG, log_len, log_buf, NULL) == CL_SUCCESS) {
                    log_buf[log_len] = '\0';
                    av_log(avctx, AV_LOG_ERROR, "OpenCL build log:\n%s\n", log_buf);
                }
                av_free(log_buf);
            }
        }
        clReleaseProgram(ctx->ocf.program);
        ctx->ocf.program = NULL;
        return AVERROR(EIO);
    }

    return 0;
}

static uint64_t ocl_fnv1a_bytes(const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t compute_gamut_lut_hash(const SiloColorResolved *r)
{
    uint64_t h = 14695981039346656037ULL;
    h ^= ocl_fnv1a_bytes(r->src_lms_to_rgb, sizeof(r->src_lms_to_rgb));
    h *= 1099511628211ULL;
    h ^= ocl_fnv1a_bytes(r->dst_rgb_to_lms, sizeof(r->dst_rgb_to_lms));
    h *= 1099511628211ULL;
    h ^= ocl_fnv1a_bytes(r->dst_lms_to_rgb, sizeof(r->dst_lms_to_rgb));
    h *= 1099511628211ULL;
    float fvals[7] = {
        r->gamut_min_pq, r->gamut_max_pq,
        r->gamut_min_rgb, r->gamut_max_rgb,
        r->perceptual_deadzone, r->perceptual_strength, r->softclip_knee
    };
    h ^= ocl_fnv1a_bytes(fvals, sizeof(fvals));
    return h;
}

/* Requires ctx->params_buf to already hold *resolved */
static int ensure_gamut_lut_cl(AVFilterContext *avctx,
                               const SiloColorResolved *resolved,
                               cl_mem *out_gamut_img)
{
    SiloTonemapOpenCLContext *ctx = avctx->priv;
    cl_int cle;
    int err;

    if (!resolved->need_gamut_map || resolved->gamut_mode != SILO_GAMUT_PERCEPTUAL) {
        *out_gamut_img = ctx->dummy_gamut_img;
        return 0;
    }

    uint64_t ghash = compute_gamut_lut_hash(resolved);
    if (ctx->gamut_lut_valid && ctx->gamut_lut_img && ctx->gamut_lut_hash == ghash) {
        *out_gamut_img = ctx->gamut_lut_img;
        return 0;
    }

    if (!ctx->gamut_staging_buf) {
        size_t bytes = (size_t)48 * 32 * 256 * 4 * sizeof(cl_ushort);
        ctx->gamut_staging_buf = clCreateBuffer(ctx->ocf.hwctx->context,
                                                CL_MEM_READ_WRITE | CL_MEM_HOST_NO_ACCESS,
                                                bytes, NULL, &cle);
        CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to allocate OpenCL gamut staging buffer: %d.\n", cle);
    }

    if (!ctx->gamut_lut_img) {
        cl_image_format img_fmt = {
            .image_channel_order     = CL_RGBA,
            .image_channel_data_type = CL_UNORM_INT16,
        };
        cl_image_desc img_desc = {
            .image_type        = CL_MEM_OBJECT_IMAGE3D,
            .image_width       = 48,
            .image_height      = 32,
            .image_depth       = 256,
            .image_row_pitch   = 0,
            .image_slice_pitch = 0,
        };
        ctx->gamut_lut_img = clCreateImage(ctx->ocf.hwctx->context,
                                           CL_MEM_READ_ONLY | CL_MEM_HOST_NO_ACCESS,
                                           &img_fmt, &img_desc, NULL, &cle);
        CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to create OpenCL 48x32x256 gamut 3D image: %d.\n", cle);
    }

    {
        size_t total     = (size_t)48 * 32 * 256;
        size_t local_sz  = 64;
        size_t global_sz = FFALIGN(total, local_sz);

        CL_SET_KERNEL_ARG(ctx->kernel_gamut_lut_gen, 0, cl_mem, &ctx->gamut_staging_buf);
        CL_SET_KERNEL_ARG(ctx->kernel_gamut_lut_gen, 1, cl_mem, &ctx->params_buf);

        cle = clEnqueueNDRangeKernel(ctx->command_queue, ctx->kernel_gamut_lut_gen,
                                     1, NULL, &global_sz, &local_sz,
                                     0, NULL, NULL);
        CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to enqueue silo_gamut_lut_gen_cl: %d.\n", cle);
    }

    {
        const size_t origin[3] = { 0, 0, 0 };
        const size_t region[3] = { 48, 32, 256 };
        cle = clEnqueueCopyBufferToImage(ctx->command_queue,
                                         ctx->gamut_staging_buf,
                                         ctx->gamut_lut_img,
                                         0, origin, region,
                                         0, NULL, NULL);
        CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to copy OpenCL gamut LUT to 3D image: %d.\n", cle);
    }

    ctx->gamut_lut_hash  = ghash;
    ctx->gamut_lut_valid = 1;
    *out_gamut_img = ctx->gamut_lut_img;
    return 0;

fail:
    return err;
}

static float ocl_mitchell_w(float x)
{
    x = fabsf(x);
    if (x < 1.0f)
        return ((21.0f * x - 36.0f) * x * x + 16.0f) * (1.0f / 18.0f);
    if (x < 2.0f)
        return (((-7.0f * x + 36.0f) * x - 60.0f) * x + 32.0f) * (1.0f / 18.0f);
    return 0.0f;
}

/*
 * Build CPU-precomputed Mitchell-Netravali 1D tap table folded into consecutive
 * same-sign hardware-bilinear pairs (u_norm, weight), with norm_scale baked in.
 */
static int build_bilinear_table_cl(AVFilterContext *avctx,
                                   int in_dim, int out_dim,
                                   float shift, float scale_mult,
                                   cl_mem *out_spans, cl_mem *out_taps)
{
    SiloTonemapOpenCLContext *ctx = avctx->priv;
    const float scale  = (float)in_dim / (float)out_dim;
    const float fs     = fmaxf(scale, 1.0f);
    const float inv_fs = 1.0f / fs;
    const int triangle = ctx->balanced;
    const float rad    = (triangle ? 1.0f : 2.0f) * fs;
    const int max_raw  = (int)ceilf(2.0f * rad) + 4;
    cl_int2   *spans   = NULL;
    cl_float2 *taps    = NULL;
    int       *raw_idx = NULL;
    float     *raw_wt  = NULL;
    size_t tap_cap = (size_t)out_dim * (size_t)((max_raw + 1) / 2 + 2);
    size_t tap_cnt = 0;
    cl_int cle;
    int err = 0;

    spans   = av_calloc((size_t)out_dim, sizeof(*spans));
    taps    = av_calloc(tap_cap, sizeof(*taps));
    raw_idx = av_calloc((size_t)max_raw, sizeof(*raw_idx));
    raw_wt  = av_calloc((size_t)max_raw, sizeof(*raw_wt));
    if (!spans || !taps || !raw_idx || !raw_wt) {
        err = AVERROR(ENOMEM);
        goto done;
    }

    for (int o = 0; o < out_dim; o++) {
        float c = ((float)o + 0.5f) * scale - 0.5f + shift;
        int i0 = (int)ceilf(c - rad);
        int i1 = (int)floorf(c + rad);
        int m = 0;
        float wsum = 0.0f;

        for (int ix = i0; ix <= i1; ix++) {
            float wx = (c - (float)ix) * inv_fs;
            float w = triangle ? fmaxf(1.0f - fabsf(wx), 0.0f) : ocl_mitchell_w(wx);
            int sx = av_clip(ix, 0, in_dim - 1);
            wsum += w;
            if (m > 0 && raw_idx[m - 1] == sx) {
                raw_wt[m - 1] += w;
            } else {
                raw_idx[m] = sx;
                raw_wt[m]  = w;
                m++;
            }
        }
        float inv_w = (wsum > 1e-6f) ? (scale_mult / wsum) : 0.0f;
        for (int k = 0; k < m; k++)
            raw_wt[k] *= inv_w;

        size_t start = tap_cnt;
        int k = 0;
        while (k < m) {
            if (tap_cnt >= tap_cap) {
                size_t new_cap = tap_cap * 2;
                cl_float2 *nt = av_realloc_array(taps, new_cap, sizeof(*taps));
                if (!nt) {
                    err = AVERROR(ENOMEM);
                    goto done;
                }
                taps = nt;
                tap_cap = new_cap;
            }
            if (k + 1 < m && raw_idx[k + 1] == raw_idx[k] + 1 &&
                ((raw_wt[k] > 0.0f && raw_wt[k + 1] > 0.0f) ||
                 (raw_wt[k] < 0.0f && raw_wt[k + 1] < 0.0f))) {
                float W = raw_wt[k] + raw_wt[k + 1];
                float pos = ((float)raw_idx[k] * raw_wt[k] + (float)raw_idx[k + 1] * raw_wt[k + 1]) / W;
                taps[tap_cnt].s[0] = (pos + 0.5f) / (float)in_dim;
                taps[tap_cnt].s[1] = W;
                tap_cnt++;
                k += 2;
            } else {
                taps[tap_cnt].s[0] = ((float)raw_idx[k] + 0.5f) / (float)in_dim;
                taps[tap_cnt].s[1] = raw_wt[k];
                tap_cnt++;
                k += 1;
            }
        }
        spans[o].s[0] = (cl_int)start;
        spans[o].s[1] = (cl_int)(tap_cnt - start);
    }

    if (tap_cnt == 0)
        tap_cnt = 1;

    CL_RELEASE_MEMORY(*out_spans);
    *out_spans = NULL;
    CL_RELEASE_MEMORY(*out_taps);
    *out_taps = NULL;

    *out_spans = clCreateBuffer(ctx->ocf.hwctx->context,
                                CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                (size_t)out_dim * sizeof(*spans), spans, &cle);
    CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to create OpenCL Mitchell span table: %d.\n", cle);

    *out_taps = clCreateBuffer(ctx->ocf.hwctx->context,
                               CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                               tap_cnt * sizeof(*taps), taps, &cle);
    CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to create OpenCL Mitchell tap table: %d.\n", cle);

    err = 0;
    goto done;
fail:
    CL_RELEASE_MEMORY(*out_spans);
    *out_spans = NULL;
    CL_RELEASE_MEMORY(*out_taps);
    *out_taps = NULL;
done:
    av_free(raw_wt);
    av_free(raw_idx);
    av_free(taps);
    av_free(spans);
    return err;
}

static int build_dovi_h_table_cl(AVFilterContext *avctx,
                                 int in_w, int out_w,
                                 cl_mem *out_spans, cl_mem *out_weights)
{
    SiloTonemapOpenCLContext *ctx = avctx->priv;
    const float scale  = (float)in_w / (float)out_w;
    const float fs     = fmaxf(scale, 1.0f);
    const float inv_fs = 1.0f / fs;
    const float rad    = 2.0f * fs;
    const int max_raw  = (int)ceilf(2.0f * rad) + 4;
    cl_int4 *spans = NULL;
    float   *wts   = NULL;
    size_t wt_cap  = (size_t)out_w * (size_t)max_raw;
    size_t wt_cnt  = 0;
    cl_int cle;
    int err = 0;

    spans = av_calloc((size_t)out_w, sizeof(*spans));
    wts   = av_calloc(wt_cap, sizeof(*wts));
    if (!spans || !wts) {
        err = AVERROR(ENOMEM);
        goto done;
    }

    for (int ox = 0; ox < out_w; ox++) {
        float c = ((float)ox + 0.5f) * scale - 0.5f;
        int x0 = (int)ceilf(c - rad);
        int x1 = (int)floorf(c + rad);
        int cnt = x1 - x0 + 1;
        size_t start = wt_cnt;
        float wsum = 0.0f;

        if (wt_cnt + (size_t)cnt > wt_cap) {
            size_t new_cap = FFMAX(wt_cap * 2, wt_cnt + (size_t)cnt);
            float *nw = av_realloc_array(wts, new_cap, sizeof(*wts));
            if (!nw) {
                err = AVERROR(ENOMEM);
                goto done;
            }
            wts = nw;
            wt_cap = new_cap;
        }
        for (int ix = x0; ix <= x1; ix++) {
            float w = ocl_mitchell_w((c - (float)ix) * inv_fs);
            wts[wt_cnt++] = w;
            wsum += w;
        }
        float inv_w = (wsum > 1e-6f) ? (1.0f / wsum) : 0.0f;
        for (int k = 0; k < cnt; k++)
            wts[start + (size_t)k] *= inv_w;

        spans[ox].s[0] = (cl_int)start;
        spans[ox].s[1] = (cl_int)cnt;
        spans[ox].s[2] = (cl_int)x0;
        spans[ox].s[3] = 0;
    }

    if (wt_cnt == 0)
        wt_cnt = 1;

    CL_RELEASE_MEMORY(*out_spans);
    *out_spans = NULL;
    CL_RELEASE_MEMORY(*out_weights);
    *out_weights = NULL;

    *out_spans = clCreateBuffer(ctx->ocf.hwctx->context,
                                CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                (size_t)out_w * sizeof(*spans), spans, &cle);
    CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to create OpenCL DV span table: %d.\n", cle);

    *out_weights = clCreateBuffer(ctx->ocf.hwctx->context,
                                  CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                  wt_cnt * sizeof(*wts), wts, &cle);
    CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to create OpenCL DV weight table: %d.\n", cle);

    err = 0;
    goto done;
fail:
    CL_RELEASE_MEMORY(*out_spans);
    *out_spans = NULL;
    CL_RELEASE_MEMORY(*out_weights);
    *out_weights = NULL;
done:
    av_free(wts);
    av_free(spans);
    return err;
}

static int ensure_dovi_cl_resources(AVFilterContext *avctx)
{
    SiloTonemapOpenCLContext *ctx = avctx->priv;
    cl_int cle;
    int err;

    if (!ctx->dovi_hrgb_img) {
        cl_image_format fmt = {
            .image_channel_order     = CL_RGBA,
            .image_channel_data_type = CL_HALF_FLOAT,
        };
        cl_image_desc desc = {
            .image_type      = CL_MEM_OBJECT_IMAGE2D,
            .image_width     = (size_t)ctx->out_w,
            .image_height    = (size_t)ctx->in_h,
            .image_row_pitch = 0,
        };
        ctx->dovi_hrgb_img = clCreateImage(ctx->ocf.hwctx->context,
                                           CL_MEM_READ_WRITE | CL_MEM_HOST_NO_ACCESS,
                                           &fmt, &desc, NULL, &cle);
        CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to allocate OpenCL DV H-RGB image (%dx%d): %d.\n",
                         ctx->out_w, ctx->in_h, cle);
    }

    if (!ctx->dv_h_spans_buf) {
        err = build_dovi_h_table_cl(avctx, ctx->in_w, ctx->out_w,
                                    &ctx->dv_h_spans_buf, &ctx->dv_h_weights_buf);
        if (err < 0)
            goto fail;
    }
    return 0;

fail:
    return err;
}

/* ==========================================================================
 * Intel block-IO path (cl_intel_media_block_io) for the fused Mitchell resize
 *
 * Same filter as the generic kernels (separable Mitchell-Netravali, 3D LUT,
 * Mitchell 4:2:0), restructured around the data port instead of the sampler:
 *   1. vertical pass: lanes = 16 source columns, 8 rows per block read, the
 *      results are written as raw half-float words into RGBA16F images;
 *   2. horizontal pass + LUT: one lane makes 4 adjacent output pixels from
 *      packed texels (4 luma or 2 chroma samples each) with literal weights;
 *   3. 4:2:0 chroma: block reads over a "column = 4-pixel group" layout.
 * The kernel source is generated for the exact geometry at first use. It is
 * used when the scaling ratios repeat with a short period (16:9 sources to
 * the usual targets); every other case keeps the generic kernels.
 * ========================================================================== */

#define SILO_BIO_G        4     /* output pixels per lane in the horizontal pass */
#define SILO_BIO_MAX_TAPS 32

typedef struct SiloBioTaps {
    int   start;
    int   n;
    float w[SILO_BIO_MAX_TAPS];
} SiloBioTaps;

/* Same construction as build_bilinear_table_cl(), without the bilinear folding. Zero-weight ends are trimmed. */
static int bio_taps(int in_dim, int out_dim, float shift, int o, SiloBioTaps *t)
{
    const float scale  = (float)in_dim / (float)out_dim;
    const float fs     = fmaxf(scale, 1.0f);
    const float inv_fs = 1.0f / fs;
    const float rad    = 2.0f * fs;
    const float c      = ((float)o + 0.5f) * scale - 0.5f + shift;
    const int i0 = (int)ceilf(c - rad);
    const int i1 = (int)floorf(c + rad);
    float w[SILO_BIO_MAX_TAPS + 8];
    float wsum = 0.0f;
    int n = i1 - i0 + 1, a = 0, b;

    if (n < 1 || n > SILO_BIO_MAX_TAPS)
        return AVERROR(EINVAL);
    for (int k = 0; k < n; k++) {
        w[k] = ocl_mitchell_w((c - (float)(i0 + k)) * inv_fs);
        wsum += w[k];
    }
    if (!(wsum > 1e-6f))
        return AVERROR(EINVAL);
    for (int k = 0; k < n; k++)
        w[k] /= wsum;
    b = n;
    while (a < b - 1 && fabsf(w[a]) < 1e-9f) a++;
    while (b > a + 1 && fabsf(w[b - 1]) < 1e-9f) b--;
    t->start = i0 + a;
    t->n     = b - a;
    memcpy(t->w, w + a, (size_t)t->n * sizeof(float));
    return 0;
}

/* The taps must repeat every `period` outputs with a source advance of `adv`. */
static int bio_periodic(int in_dim, int out_dim, float shift, int period, int adv)
{
    SiloBioTaps a, b;
    for (int o = 0; o + period < out_dim; o++) {
        if (bio_taps(in_dim, out_dim, shift, o, &a) < 0 ||
            bio_taps(in_dim, out_dim, shift, o + period, &b) < 0)
            return 0;
        if (b.start != a.start + adv || b.n != a.n)
            return 0;
        for (int k = 0; k < a.n; k++)
            if (fabsf(a.w[k] - b.w[k]) > 2e-6f)
                return 0;
    }
    return 1;
}

static int bio_floor_div(int a, int b)
{
    int q = a / b;
    return (a % b != 0 && ((a < 0) != (b < 0))) ? q - 1 : q;
}

/* Rows a boundary group's block read `rd` must deliver once the read is moved inside the image:
 * element j holds source row clamp(first + j), as an index into the 8 rows actually read.
 * Returns 1 when that differs from the rows as read. */
static int bio_edge_rows(int first, int in_dim, int sel[8])
{
    const int q = av_clip(first, 0, in_dim - 8);
    int moved = 0;
    for (int j = 0; j < 8; j++) {
        sel[j] = av_clip(first + j, 0, in_dim - 1) - q;
        moved |= sel[j] != j;
    }
    return moved;
}

/* Vertical pass of one plane: R output rows per thread from ceil(span / 8) block reads of 8 rows.
 * Emits a scoped block that reads image `src` and writes image `dst`; xb and g1 come from the kernel.
 * Block reads never leave the image: the extension replicates edge texels only when the texel is no
 * larger than the read's element (the interleaved chroma plane has 4-byte texels, read as words), so
 * the first and last groups read a window moved inside the image and reorder its rows. */
static int bio_gen_vpass(AVBPrint *bp, const char *src, const char *dst, int in_dim, int out_dim, float shift,
                         int R, float code_scale)
{
    SiloBioTaps t[8];
    int base = INT_MAX, top = INT_MIN, nrd;
    const int adv = (int)((int64_t)in_dim * R / out_dim);
    const int groups = out_dim / R;

    for (int j = 0; j < R; j++) {
        if (bio_taps(in_dim, out_dim, shift, j, &t[j]) < 0)
            return AVERROR(EINVAL);
        base = FFMIN(base, t[j].start);
        top  = FFMAX(top, t[j].start + t[j].n);
    }
    nrd = (top - base + 7) / 8;
    if (nrd > 8 || in_dim < 8)
        return AVERROR(EINVAL);
    /* only the first and the last group may reach outside the image */
    if (groups > 2 && (adv + base < 0 || (groups - 2) * adv + base + 8 * nrd > in_dim))
        return AVERROR(EINVAL);

    av_bprintf(bp, "    {\n    const int r0 = g1 * %d + (%d);\n", adv, base);
    for (int i = 0; i < nrd; i++)
        av_bprintf(bp, "    ushort8 u%d = intel_sub_group_media_block_read_us8((int2)(xb, clamp(r0 + %d, 0, %d)), 16, 8, %s);\n",
                   i, 8 * i, in_dim - 8, src);
    for (int e = 0; e < 2; e++) {
        const int g = e ? groups - 1 : 0;
        int any = 0;
        if (e && groups == 1)
            break;
        for (int i = 0; i < nrd; i++) {
            int sel[8];
            if (!bio_edge_rows(g * adv + base + 8 * i, in_dim, sel))
                continue;
            if (!any)
                av_bprintf(bp, "    if (g1 == %d) {\n", g);
            any = 1;
            av_bprintf(bp, "        u%d = u%d.s%d%d%d%d%d%d%d%d;\n", i, i,
                       sel[0], sel[1], sel[2], sel[3], sel[4], sel[5], sel[6], sel[7]);
        }
        if (any)
            av_bprintf(bp, "    }\n");
    }
    for (int i = 0; i < nrd; i++)
        av_bprintf(bp, "    const float8 b%d = convert_float8(u%d);\n", i, i);
    for (int j = 0; j < R; j++) {
        av_bprintf(bp, "    const float o%d = ", j);
        for (int k = 0; k < t[j].n; k++) {
            const int e = t[j].start - base + k;
            av_bprintf(bp, "%s%.9ef * b%d.s%d", k ? " + " : "", (double)(t[j].w[k] * code_scale), e / 8, e % 8);
        }
        av_bprintf(bp, ";\n");
    }
    if (R == 1) {
        av_bprintf(bp, "    intel_sub_group_media_block_write_us((int2)(xb, g1), 16, 1, as_ushort(BIO_HALF(o0)), %s);\n    }\n", dst);
    } else {
        av_bprintf(bp, "    intel_sub_group_media_block_write_us%d((int2)(xb, g1 * %d), 16, %d, (ushort%d)(", R, R, R, R);
        for (int j = 0; j < R; j++)
            av_bprintf(bp, "%sas_ushort(BIO_HALF(o%d))", j ? ", " : "", j);
        av_bprintf(bp, "), %s);\n    }\n", dst);
    }
    return 0;
}

static const char silo_bio_prelude[] =
    "#pragma OPENCL EXTENSION cl_intel_media_block_io : enable\n"
    "#pragma OPENCL EXTENSION cl_intel_subgroups : enable\n"
    "#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n"
    "#ifndef BIO_HALF\n#define BIO_HALF(x) convert_half_rtz(x)\n#endif\n"
    "__constant sampler_t bio_lin = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;\n"
    "__constant sampler_t bio_nn  = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_NEAREST;\n"
    "/* packed luma texel = 4 samples; outside the row the edge sample is replicated */\n"
    "static inline float4 bio_ld4(__read_only image2d_t im, int t, int y, int tmax) {\n"
    "    float4 v = read_imagef(im, bio_nn, (int2)(clamp(t, 0, tmax), y));\n"
    "    v = (t < 0) ? v.xxxx : v;\n"
    "    return (t > tmax) ? v.wwww : v;\n"
    "}\n"
    "/* packed chroma texel = (U, V, U, V) of two pixels */\n"
    "static inline float4 bio_ld4c(__read_only image2d_t im, int t, int y, int tmax) {\n"
    "    float4 v = read_imagef(im, bio_nn, (int2)(clamp(t, 0, tmax), y));\n"
    "    v = (t < 0) ? v.xyxy : v;\n"
    "    return (t > tmax) ? v.zwzw : v;\n"
    "}\n\n";

/* 4:4:4 -> 4:2:0 with the same 8-tap vertical and 7-tap horizontal Mitchell as the generic kernel.
 * Layout of the tone-mapped chroma planes: column = group of 4 pixels, row = 4 * line + pixel in group. */
static const char silo_bio_c420[] =
    "__attribute__((intel_reqd_sub_group_size(16)))\n"
    "__kernel void silo_bio_c420_v(__read_only image2d_t tmu, __read_only image2d_t tmv,\n"
    "                              __write_only image2d_t tvu, __write_only image2d_t tvv, int lmax)\n{\n"
    "    const int xb = ((int)get_global_id(0) - (int)get_sub_group_local_id()) * 2;\n"
    "    const int cy = get_global_id(1);\n"
    "    const float w0 = 901.0f / 2304.0f, w1 = 295.0f / 2304.0f, w2 = -27.0f / 2304.0f, w3 = -17.0f / 2304.0f;\n"
    "#define BIO_RD8(IM, R) convert_float8(as_half8(intel_sub_group_media_block_read_us8((int2)(xb, 4 * (2 * cy - 3) + (R)), 16, 8, IM)))\n"
    "#define BIO_LN(IM, L) convert_float4(as_half4(intel_sub_group_media_block_read_us4((int2)(xb, 4 * clamp(L, 0, lmax)), 16, 4, IM)))\n"
    "#define BIO_C420V(IN, OUT) { \\\n"
    "    float4 o; \\\n"
    "    if (cy >= 2 && 2 * cy + 4 <= lmax) { \\\n"
    "        const float8 a = BIO_RD8(IN, 0), b = BIO_RD8(IN, 8), c = BIO_RD8(IN, 16), d = BIO_RD8(IN, 24); \\\n"
    "        o = w3 * (a.lo + d.hi) + w2 * (a.hi + d.lo) + w1 * (b.lo + c.hi) + w0 * (b.hi + c.lo); \\\n"
    "    } else { \\\n"
    "        const int l = 2 * cy; \\\n"
    "        o = w3 * (BIO_LN(IN, l - 3) + BIO_LN(IN, l + 4)) + w2 * (BIO_LN(IN, l - 2) + BIO_LN(IN, l + 3)) \\\n"
    "          + w1 * (BIO_LN(IN, l - 1) + BIO_LN(IN, l + 2)) + w0 * (BIO_LN(IN, l) + BIO_LN(IN, l + 1)); \\\n"
    "    } \\\n"
    "    intel_sub_group_media_block_write_us4((int2)(xb, cy * 4), 16, 4, (ushort4)(as_ushort((half)o.x), as_ushort((half)o.y), as_ushort((half)o.z), as_ushort((half)o.w)), OUT); }\n"
    "    BIO_C420V(tmu, tvu) BIO_C420V(tmv, tvv)\n"
    "}\n"
    "static inline float2 bio_c420h(__read_only image2d_t tv, int xb, int cy, int g, int gmax) {\n"
    "    const float w0 = 128.0f / 288.0f, w1 = 77.0f / 288.0f, w2 = 8.0f / 288.0f, w3 = -5.0f / 288.0f;\n"
    "    /* Block reads need 4-byte-aligned x offsets, so the neighbouring groups come from the lanes\n"
    "     * next door: the subgroup's own block, or the last / first lane of the block before / after it. */\n"
    "    const float4 l = convert_float4(as_half4(intel_sub_group_media_block_read_us4((int2)(xb - 16, cy * 4), 8, 4, tv)));\n"
    "    const float4 b = convert_float4(as_half4(intel_sub_group_media_block_read_us4((int2)(xb, cy * 4), 8, 4, tv)));\n"
    "    const float4 r = convert_float4(as_half4(intel_sub_group_media_block_read_us4((int2)(xb + 16, cy * 4), 8, 4, tv)));\n"
    "    float4 a = intel_sub_group_shuffle_up(l, b, 1u);\n"
    "    float4 c = intel_sub_group_shuffle_down(b, r, 1u);\n"
    "    a = (g == 0) ? b.xxxx : a;\n"
    "    c = (g == gmax) ? b.wwww : c;\n"
    "    const float e = w3 * (a.y + b.w) + w2 * (a.z + b.z) + w1 * (a.w + b.y) + w0 * b.x;\n"
    "    const float o = w3 * (a.w + c.y) + w2 * (b.x + c.x) + w1 * (b.y + b.w) + w0 * b.z;\n"
    "    return (float2)(e, o);\n"
    "}\n"
    "__attribute__((intel_reqd_sub_group_size(8)))\n"
    "__kernel void silo_bio_c420_h(__read_only image2d_t tvu, __read_only image2d_t tvv, __write_only image2d_t duv, int gmax)\n{\n"
    "    const int g = get_global_id(0), cy = get_global_id(1);\n"
    "    const int g0 = g - (int)get_sub_group_local_id();\n"
    "    const float2 u = clamp(bio_c420h(tvu, g0 * 2, cy, g, gmax), 0.0f, 1.0f);\n"
    "    const float2 v = clamp(bio_c420h(tvv, g0 * 2, cy, g, gmax), 0.0f, 1.0f);\n"
    "    const uint p = (uint)convert_uchar_sat_rte(u.x * 255.0f) | ((uint)convert_uchar_sat_rte(v.x * 255.0f) << 8)\n"
    "                 | ((uint)convert_uchar_sat_rte(u.y * 255.0f) << 16) | ((uint)convert_uchar_sat_rte(v.y * 255.0f) << 24);\n"
    "    intel_sub_group_media_block_write_ui((int2)(g0 * 4, cy), 8, 1, p, duv);\n"
    "}\n";


/* Bilinear chroma position of luma sample parity `par` (0/1) for siting shift `shift`:
 * offsets relative to the co-located chroma index and their weights. Same positions as the sampler path. */
static int bio_chroma_terms(int par, float shift, int *d, float *w)
{
    const float f  = ((float)par + 0.5f) * 0.5f + shift - 0.5f;
    const int   i0 = (int)floorf(f);
    const float fr = f - (float)i0;
    int n = 0;
    if (1.0f - fr > 1e-6f) { d[n] = i0;     w[n++] = 1.0f - fr; }
    if (fr > 1e-6f)        { d[n] = i0 + 1; w[n++] = fr; }
    return n;
}

/* Dolby Vision vertical pass. Lane = one chroma column = two luma columns (32-bit block reads, 8 lanes).
 * Every source pixel goes through the reshaping LUT once; the PQ R'G'B' result is filtered vertically. */
static int bio_gen_vdv(AVBPrint *bp, int in_h, int out_h, int in_cw, int R, float shift_x, float shift_y)
{
    SiloBioTaps t[8];
    int base = INT_MAX, top = INT_MIN, span, ny, nc, cbase, ctop;
    int vd[2][2], hd[2][2], vn[2], hn[2];
    float vw[2][2], hw[2][2];
    int dcmin = 0, dcmax = 0, drmin = 0, drmax = 0;
    const int adv = (int)((int64_t)in_h * R / out_h);

    if (((int64_t)in_h * R) % out_h || (adv & 1) || !bio_periodic(in_h, out_h, 0.0f, R, adv))
        return AVERROR(EINVAL);
    for (int j = 0; j < R; j++) {
        if (bio_taps(in_h, out_h, 0.0f, j, &t[j]) < 0)
            return AVERROR(EINVAL);
        base = FFMIN(base, t[j].start);
        top  = FFMAX(top, t[j].start + t[j].n);
    }
    span = top - base;
    ny   = (span + 7) / 8;
    for (int q = 0; q < 2; q++) {
        vn[q] = bio_chroma_terms(q, shift_y, vd[q], vw[q]);
        hn[q] = bio_chroma_terms(q, shift_x, hd[q], hw[q]);
        for (int k = 0; k < vn[q]; k++) { drmin = FFMIN(drmin, vd[q][k]); drmax = FFMAX(drmax, vd[q][k]); }
        for (int k = 0; k < hn[q]; k++) { dcmin = FFMIN(dcmin, hd[q][k]); dcmax = FFMAX(dcmax, hd[q][k]); }
    }
    if (dcmin < -1 || dcmax > 1 || drmin < -1 || drmax > 1)
        return AVERROR(EINVAL);
    cbase = bio_floor_div(base, 2) + drmin;
    ctop  = bio_floor_div(base + span - 1, 2) + drmax;
    nc    = (ctop - cbase + 1 + 7) / 8;
    if (ny > 4 || nc > 3)
        return AVERROR(EINVAL);

    av_bprintf(bp,
        "__attribute__((intel_reqd_sub_group_size(8)))\n"
        "__kernel void silo_bio_vdv(__read_only image2d_t sy, __read_only image2d_t suv, __read_only image3d_t dlut,\n"
        "                           __write_only image2d_t dr, __write_only image2d_t dg, __write_only image2d_t db,\n"
        "                           float4 ds, float4 dof)\n{\n"
        "    const int c  = get_global_id(0);\n"
        "    const int xb = (c - (int)get_sub_group_local_id()) * 4;\n"
        "    const int g1 = get_global_id(1);\n"
        "    const int r0 = g1 * %d + (%d);\n"
        "    const int c0 = g1 * %d + (%d);\n", adv, base, adv / 2, cbase);
    for (int j = 0; j < R; j++)
        av_bprintf(bp, "    float3 a%d_0 = (float3)(0.0f), a%d_1 = (float3)(0.0f);\n", j, j);
    av_bprintf(bp, "    const float k16 = 1.0f / 65535.0f;\n");

    /* Blocks are read where they are first used, each chroma row is converted and interpolated
     * horizontally once, and outputs are packed as soon as they are complete, so the live set stays
     * small enough for the register file. */
    {
        int y_done = 0, c_done = 0, h_done = 0;
        for (int n = 0; n < span; n++) {
            const int rr  = base + n;
            const int par = ((rr % 2) + 2) % 2;
            int need_e = 0;
            for (int a2 = 0; a2 < vn[par]; a2++)
                need_e = FFMAX(need_e, bio_floor_div(rr, 2) + vd[par][a2] - cbase);
            for (; y_done <= n / 8; y_done++)
                av_bprintf(bp, "    const uint8 yb%d = intel_sub_group_media_block_read_ui8((int2)(xb, r0 + %d), 8, 8, sy);\n",
                           y_done, 8 * y_done);
            for (; c_done <= need_e / 8; c_done++) {
                for (int dc = dcmin; dc <= dcmax; dc++) {
                    const char *nm = dc < 0 ? "m" : dc > 0 ? "p" : "z";
                    av_bprintf(bp, "    %suint8 c%s%d = intel_sub_group_media_block_read_ui8((int2)(xb + (%d), c0 + %d), 8, 8, suv);\n",
                               dc ? "" : "const ", nm, c_done, 4 * dc, 8 * c_done);
                }
                /* outside the picture the neighbouring chroma column is the edge column itself */
                if (dcmin < 0)
                    av_bprintf(bp, "    cm%d = (c == 0) ? cz%d : cm%d;\n", c_done, c_done, c_done);
                if (dcmax > 0)
                    av_bprintf(bp, "    cp%d = (c == %d) ? cz%d : cp%d;\n", c_done, in_cw - 1, c_done, c_done);
            }
            /* chroma row e, interpolated horizontally for the two luma columns of the lane */
            for (; h_done <= need_e; h_done++) {
                for (int q = 0; q < 2; q++) {
                    av_bprintf(bp, "    const float2 h%d_%d = ", h_done, q);
                    for (int b2 = 0; b2 < hn[q]; b2++) {
                        const char *nm = hd[q][b2] < 0 ? "m" : hd[q][b2] > 0 ? "p" : "z";
                        av_bprintf(bp, "%s%.9ef * (float2)((float)(c%s%d.s%d & 0xFFFFu), (float)(c%s%d.s%d >> 16))",
                                   b2 ? " + " : "", (double)(hw[q][b2] / 65535.0f), nm, h_done / 8, h_done % 8, nm, h_done / 8, h_done % 8);
                    }
                    av_bprintf(bp, ";\n");
                }
            }
            av_bprintf(bp, "    {\n");
            for (int q = 0; q < 2; q++) {
                av_bprintf(bp, "        const float y%d = (float)((yb%d.s%d >> %d) & 0xFFFFu) * k16;\n", q, n / 8, n % 8, 16 * q);
                av_bprintf(bp, "        const float2 uv%d = ", q);
                for (int a2 = 0; a2 < vn[par]; a2++)
                    av_bprintf(bp, "%s%.9ef * h%d_%d", a2 ? " + " : "", (double)vw[par][a2],
                               bio_floor_div(rr, 2) + vd[par][a2] - cbase, q);
                av_bprintf(bp, ";\n");
                av_bprintf(bp, "        const float3 p%d = read_imagef(dlut, bio_lin, (float4)(fma(uv%d.x, ds.y, dof.y), fma(uv%d.y, ds.z, dof.z), fma(y%d, ds.x, dof.x), 0.0f)).xyz;\n",
                           q, q, q, q);
            }
            for (int j = 0; j < R; j++) {
                const int k = rr - t[j].start;
                if (k < 0 || k >= t[j].n || fabsf(t[j].w[k]) < 1e-12f)
                    continue;
                av_bprintf(bp, "        a%d_0 = fma((float3)(%.9ef), p0, a%d_0); a%d_1 = fma((float3)(%.9ef), p1, a%d_1);\n",
                           j, (double)t[j].w[k], j, j, (double)t[j].w[k], j);
            }
            av_bprintf(bp, "    }\n");
            for (int j = 0; j < R; j++) {
                if (rr != t[j].start + t[j].n - 1)
                    continue;
                for (int ch = 0; ch < 3; ch++)
                    av_bprintf(bp, "    const uint f%d_%c = (uint)as_ushort(BIO_HALF(a%d_0.%c)) | ((uint)as_ushort(BIO_HALF(a%d_1.%c)) << 16);\n",
                               j, "xyz"[ch], j, "xyz"[ch], j, "xyz"[ch]);
            }
        }
    }
    for (int ch = 0; ch < 3; ch++) {
        const char comp = "xyz"[ch];
        const char *img = ch == 0 ? "dr" : ch == 1 ? "dg" : "db";
        if (R == 1) {
            av_bprintf(bp, "    intel_sub_group_media_block_write_ui((int2)(xb, g1), 8, 1, f0_%c, %s);\n", comp, img);
        } else {
            av_bprintf(bp, "    intel_sub_group_media_block_write_ui%d((int2)(xb, g1 * %d), 8, %d, (uint%d)(", R, R, R, R);
            for (int j = 0; j < R; j++)
                av_bprintf(bp, "%sf%d_%c", j ? ", " : "", j, comp);
            av_bprintf(bp, "), %s);\n", img);
        }
    }
    av_bprintf(bp, "}\n\n");
    return 0;
}

/* Horizontal pass + 3D LUT: lane = SILO_BIO_G adjacent output pixels. */
static int bio_gen_final(AVBPrint *bp, int in_w, int in_cw, int out_w, float shift_x, int dv)
{
    SiloBioTaps ly[SILO_BIO_G], lc[SILO_BIO_G];
    const int adv_l = (int)((int64_t)in_w  * SILO_BIO_G / out_w);   /* luma samples per lane */
    const int adv_c = (int)((int64_t)in_cw * SILO_BIO_G / out_w);   /* chroma pixels per lane */
    int lmin = INT_MAX, lmax = INT_MIN, cmin = INT_MAX, cmax = INT_MIN;
    int lbase, ln, cbase, cn;

    for (int j = 0; j < SILO_BIO_G; j++) {
        if (bio_taps(in_w, out_w, 0.0f, j, &ly[j]) < 0 || bio_taps(in_cw, out_w, shift_x, j, &lc[j]) < 0)
            return AVERROR(EINVAL);
        lmin = FFMIN(lmin, ly[j].start); lmax = FFMAX(lmax, ly[j].start + ly[j].n - 1);
        cmin = FFMIN(cmin, lc[j].start); cmax = FFMAX(cmax, lc[j].start + lc[j].n - 1);
    }
    lbase = bio_floor_div(lmin, 4); ln = bio_floor_div(lmax, 4) - lbase + 1;
    cbase = bio_floor_div(cmin, 2); cn = bio_floor_div(cmax, 2) - cbase + 1;
    if (ln > 12 || cn > 12)
        return AVERROR(EINVAL);

    if (dv) {
        av_bprintf(bp,
            "__attribute__((intel_reqd_sub_group_size(8)))\n"
            "__kernel void silo_bio_final_dv(__read_only image2d_t ir, __read_only image2d_t ig, __read_only image2d_t ib,\n"
            "                                __read_only image3d_t lut, __write_only image2d_t dy,\n"
            "                                __write_only image2d_t tmu, __write_only image2d_t tmv, float4 ts, float4 to)\n{\n"
            "    const int g = get_global_id(0), oy = get_global_id(1);\n"
            "    const int g0 = g - (int)get_sub_group_local_id();\n");
        for (int ch = 0; ch < 3; ch++) {
            const char cn = "rgb"[ch];
            for (int i = 0; i < ln; i++)
                av_bprintf(bp, "    const float4 t%c%d = bio_ld4(i%c, g * %d + (%d), oy, %d);\n", cn, i, cn, adv_l / 4, lbase + i, in_w / 4 - 1);
            for (int j = 0; j < SILO_BIO_G; j++) {
                av_bprintf(bp, "    const float v%c%d = ", cn, j);
                for (int k = 0; k < ly[j].n; k++) {
                    const int e = ly[j].start - 4 * lbase + k;
                    av_bprintf(bp, "%s%.9ef * t%c%d.s%d", k ? " + " : "", (double)ly[j].w[k], cn, e / 4, e % 4);
                }
                av_bprintf(bp, ";\n");
            }
        }
        for (int j = 0; j < SILO_BIO_G; j++)
            av_bprintf(bp, "    const float4 o%d = read_imagef(lut, bio_lin, (float4)(fma(vg%d, ts.y, to.y), fma(vb%d, ts.z, to.z), fma(vr%d, ts.x, to.x), 0.0f));\n",
                       j, j, j, j);
    } else {
    av_bprintf(bp,
        "__attribute__((intel_reqd_sub_group_size(8)))\n"
        "__kernel void silo_bio_final(__read_only image2d_t iy, __read_only image2d_t iuv, __read_only image3d_t lut,\n"
        "                             __write_only image2d_t dy, __write_only image2d_t tmu, __write_only image2d_t tmv,\n"
        "                             float4 ts, float4 to)\n{\n"
        "    const int g = get_global_id(0), oy = get_global_id(1);\n"
        "    const int g0 = g - (int)get_sub_group_local_id();\n");
    for (int i = 0; i < ln; i++)
        av_bprintf(bp, "    const float4 l%d = bio_ld4(iy, g * %d + (%d), oy, %d);\n", i, adv_l / 4, lbase + i, in_w / 4 - 1);
    for (int j = 0; j < SILO_BIO_G; j++) {
        av_bprintf(bp, "    const float y%d = ", j);
        for (int k = 0; k < ly[j].n; k++) {
            const int e = ly[j].start - 4 * lbase + k;
            av_bprintf(bp, "%s%.9ef * l%d.s%d", k ? " + " : "", (double)ly[j].w[k], e / 4, e % 4);
        }
        av_bprintf(bp, ";\n");
    }
    for (int i = 0; i < cn; i++)
        av_bprintf(bp, "    const float4 c%d = bio_ld4c(iuv, g * %d + (%d), oy, %d);\n", i, adv_c / 2, cbase + i, in_cw / 2 - 1);
    for (int j = 0; j < SILO_BIO_G; j++) {
        av_bprintf(bp, "    const float2 uv%d = ", j);
        for (int k = 0; k < lc[j].n; k++) {
            const int e = lc[j].start - 2 * cbase + k;
            av_bprintf(bp, "%s%.9ef * c%d.%s", k ? " + " : "", (double)lc[j].w[k], e / 2, (e % 2) ? "zw" : "xy");
        }
        av_bprintf(bp, ";\n");
    }
    for (int j = 0; j < SILO_BIO_G; j++)
        av_bprintf(bp, "    const float4 o%d = read_imagef(lut, bio_lin, (float4)(fma(uv%d.x, ts.y, to.y), fma(uv%d.y, ts.z, to.z), fma(y%d, ts.x, to.x), 0.0f));\n",
                   j, j, j, j);
    }
    av_bprintf(bp, "    const uint yy = ");
    for (int j = 0; j < SILO_BIO_G; j++)
        av_bprintf(bp, "%s((uint)convert_uchar_sat_rte(clamp(o%d.x, 0.0f, 1.0f) * 255.0f) << %d)", j ? " | " : "", j, 8 * j);
    av_bprintf(bp, ";\n    intel_sub_group_media_block_write_ui((int2)(g0 * 4, oy), 8, 1, yy, dy);\n");
    for (int p = 0; p < 2; p++) {
        av_bprintf(bp, "    intel_sub_group_media_block_write_us4((int2)(g0 * 2, oy * 4), 8, 4, (ushort4)(");
        for (int j = 0; j < SILO_BIO_G; j++)
            av_bprintf(bp, "%sas_ushort(BIO_HALF(o%d.%c))", j ? ", " : "", j, p ? 'z' : 'y');
        av_bprintf(bp, "), %s);\n", p ? "tmv" : "tmu");
    }
    av_bprintf(bp, "}\n\n");
    return 0;
}

static void bio_free(AVFilterContext *avctx)
{
    SiloTonemapOpenCLContext *ctx = avctx->priv;
    cl_int cle;
    CL_RELEASE_KERNEL(ctx->bio.k_vy);     ctx->bio.k_vy = NULL;
    CL_RELEASE_KERNEL(ctx->bio.k_final);  ctx->bio.k_final = NULL;
    CL_RELEASE_KERNEL(ctx->bio.k_c420_v); ctx->bio.k_c420_v = NULL;
    CL_RELEASE_KERNEL(ctx->bio.k_c420_h); ctx->bio.k_c420_h = NULL;
    CL_RELEASE_KERNEL(ctx->bio.k_vdv);      ctx->bio.k_vdv = NULL;
    CL_RELEASE_KERNEL(ctx->bio.k_final_dv); ctx->bio.k_final_dv = NULL;
    for (int i = 0; i < 3; i++) {
        CL_RELEASE_MEMORY(ctx->bio.img_dv[i]);
        ctx->bio.img_dv[i] = NULL;
    }
    ctx->bio.dv_ok = ctx->bio.dv_rows = 0;
    for (int i = 0; i < 6; i++) {
        CL_RELEASE_MEMORY(ctx->bio.img[i]);
        ctx->bio.img[i] = NULL;
    }
    if (ctx->bio.program) {
        clReleaseProgram(ctx->bio.program);
        ctx->bio.program = NULL;
    }
    ctx->bio.state = 0;
}

static int bio_device_ok(SiloTonemapOpenCLContext *ctx)
{
    size_t len = 0;
    char *ext;
    int ok;

    if (clGetDeviceInfo(ctx->ocf.hwctx->device_id, CL_DEVICE_EXTENSIONS, 0, NULL, &len) != CL_SUCCESS || !len)
        return 0;
    ext = av_malloc(len + 1);
    if (!ext)
        return 0;
    ok = clGetDeviceInfo(ctx->ocf.hwctx->device_id, CL_DEVICE_EXTENSIONS, len, ext, NULL) == CL_SUCCESS;
    ext[len] = 0;
    ok = ok && strstr(ext, "cl_intel_media_block_io") && strstr(ext, "cl_khr_fp16") &&
         strstr(ext, "cl_intel_required_subgroup_size") && strstr(ext, "cl_intel_subgroups");
    av_free(ext);
    return ok;
}

/* Builds the kernels and intermediates for this geometry and chroma siting. Sets bio.state to 1 (ready) or -1. */
static void bio_setup(AVFilterContext *avctx, enum AVChromaLocation loc, float shift_x, float shift_y)
{
    SiloTonemapOpenCLContext *ctx = avctx->priv;
    const int iw = ctx->in_w, ih = ctx->in_h, ow = ctx->out_w, oh = ctx->out_h;
    const int icw = iw >> 1, ich = ih >> 1;
    const cl_image_format fmt_rgba16f = { .image_channel_order = CL_RGBA, .image_channel_data_type = CL_HALF_FLOAT };
    const cl_image_format fmt_r16     = { .image_channel_order = CL_R,    .image_channel_data_type = CL_UNORM_INT16 };
    const float code_scale = ctx->norm_scale / 65535.0f;
    AVBPrint bp;
    const char *src;
    cl_int cle;
    int R = 0, err = 0;

    bio_free(avctx);
    ctx->bio.state = -1;
    ctx->bio.chroma_loc = loc;

    if (!ctx->opt_block_io || !ctx->use_mitchell_scaled || ctx->balanced || ctx->opt.dither)
        return;
    if (ctx->in_planes != 2 || ctx->out_planes != 2 || ctx->in_desc->comp[0].depth <= 8 ||
        ctx->out_desc->comp[0].depth != 8)
        return;
    if ((iw & 15) || (ih & 1) || (ow & 63) || (oh & 1) || iw < 64 || ow < 64)
        return;
    if (!bio_device_ok(ctx))
        return;

    /* rows per thread in the vertical passes */
    for (int r = 8; r >= 1 && !R; r >>= 1) {
        if (oh % r || ((int64_t)ih * r) % oh || ((int64_t)ich * r) % oh)
            continue;
        if (bio_periodic(ih, oh, 0.0f, r, (int)((int64_t)ih * r / oh)) &&
            bio_periodic(ich, oh, shift_y, r, (int)((int64_t)ich * r / oh)))
            R = r;
    }
    if (!R)
        return;
    /* horizontal: 4 outputs per lane must advance by whole packed texels */
    if (((int64_t)iw * SILO_BIO_G) % ow || ((int64_t)icw * SILO_BIO_G) % ow ||
        (((int64_t)iw * SILO_BIO_G / ow) & 3) || (((int64_t)icw * SILO_BIO_G / ow) & 1))
        return;
    if (!bio_periodic(iw, ow, 0.0f, SILO_BIO_G, (int)((int64_t)iw * SILO_BIO_G / ow)) ||
        !bio_periodic(icw, ow, shift_x, SILO_BIO_G, (int)((int64_t)icw * SILO_BIO_G / ow)))
        return;

    av_bprint_init(&bp, 0, AV_BPRINT_SIZE_UNLIMITED);
    av_bprintf(&bp, "%s", silo_bio_prelude);
    /* the chroma plane is U,V interleaved: as 16-bit columns it is in_w wide, same vertical filter per column */
    av_bprintf(&bp,
        "__attribute__((intel_reqd_sub_group_size(16)))\n"
        "__kernel void silo_bio_v(__read_only image2d_t sy, __read_only image2d_t suv,\n"
        "                         __write_only image2d_t dy, __write_only image2d_t duv)\n{\n"
        "    const int xb = ((int)get_global_id(0) - (int)get_sub_group_local_id()) * 2;\n"
        "    const int g1 = (int)get_global_id(1);\n");
    err = bio_gen_vpass(&bp, "sy", "dy", ih, oh, 0.0f, R, code_scale);
    if (err >= 0)
        err = bio_gen_vpass(&bp, "suv", "duv", ich, oh, shift_y, R, code_scale);
    av_bprintf(&bp, "}\n\n");
    if (err >= 0)
        err = bio_gen_final(&bp, iw, icw, ow, shift_x, 0);
    {
        /* Dolby Vision kernels are optional: without them that source kind keeps the generic kernels */
        AVBPrint dvbp;
        const int rdv = R;
        av_bprint_init(&dvbp, 0, AV_BPRINT_SIZE_UNLIMITED);
        if (err >= 0 && bio_gen_vdv(&dvbp, ih, oh, icw, rdv, shift_x, shift_y) >= 0 &&
            bio_gen_final(&dvbp, iw, icw, ow, shift_x, 1) >= 0 && av_bprint_is_complete(&dvbp)) {
            av_bprintf(&bp, "%s", dvbp.str);
            ctx->bio.dv_rows = rdv;
        }
        av_bprint_finalize(&dvbp, NULL);
    }
    av_bprintf(&bp, "%s", silo_bio_c420);
    if (err < 0 || !av_bprint_is_complete(&bp)) {
        av_bprint_finalize(&bp, NULL);
        return;
    }

    src = bp.str;
    ctx->bio.program = clCreateProgramWithSource(ctx->ocf.hwctx->context, 1, &src, NULL, &cle);
    if (ctx->bio.program && cle == CL_SUCCESS)
        cle = clBuildProgram(ctx->bio.program, 1, &ctx->ocf.hwctx->device_id, NULL, NULL, NULL);
    if (!ctx->bio.program || cle != CL_SUCCESS) {
        av_log(avctx, AV_LOG_VERBOSE, "Block-IO kernels did not build (%d); using the generic kernels.\n", cle);
        av_bprint_finalize(&bp, NULL);
        bio_free(avctx);
        ctx->bio.state = -1;
        return;
    }
    av_bprint_finalize(&bp, NULL);

#define BIO_KERNEL(field, name) do { \
        ctx->bio.field = clCreateKernel(ctx->bio.program, name, &cle); \
        if (!ctx->bio.field || cle != CL_SUCCESS) goto unavailable; \
    } while (0)
    BIO_KERNEL(k_vy,     "silo_bio_v");
    BIO_KERNEL(k_final,  "silo_bio_final");
    BIO_KERNEL(k_c420_v, "silo_bio_c420_v");
    BIO_KERNEL(k_c420_h, "silo_bio_c420_h");
#undef BIO_KERNEL
    if (ctx->bio.dv_rows) {
        ctx->bio.k_vdv      = clCreateKernel(ctx->bio.program, "silo_bio_vdv", &cle);
        ctx->bio.k_final_dv = (cle == CL_SUCCESS) ? clCreateKernel(ctx->bio.program, "silo_bio_final_dv", &cle) : NULL;
        ctx->bio.dv_ok      = (ctx->bio.k_vdv && ctx->bio.k_final_dv && cle == CL_SUCCESS);
    }

    {
        /* 0: vertical luma, 1: vertical chroma (4 words per texel); 2,3: tone-mapped U,V; 4,5: after the vertical 4:2:0 pass */
        const size_t w[6] = { iw / 4, iw / 4, ow / 4, ow / 4, ow / 4, ow / 4 };
        const size_t h[6] = { oh, oh, (size_t)oh * 4, (size_t)oh * 4, (size_t)(oh / 2) * 4, (size_t)(oh / 2) * 4 };
        for (int i = 0; i < 6; i++) {
            cl_image_desc desc = { .image_type = CL_MEM_OBJECT_IMAGE2D, .image_width = w[i], .image_height = h[i] };
            ctx->bio.img[i] = clCreateImage(ctx->ocf.hwctx->context, CL_MEM_READ_WRITE,
                                            i < 2 ? &fmt_rgba16f : &fmt_r16, &desc, NULL, &cle);
            if (!ctx->bio.img[i] || cle != CL_SUCCESS)
                goto unavailable;
        }
    }
    ctx->bio.rows  = R;
    ctx->bio.state = 1;
    av_log(avctx, AV_LOG_VERBOSE, "Using Intel block-IO kernels (%dx%d -> %dx%d, %d rows per thread).\n", iw, ih, ow, oh, R);
    return;

unavailable:
    bio_free(avctx);
    ctx->bio.state = -1;
}

static int bio_run_c420(AVFilterContext *avctx, AVFrame *output)
{
    SiloTonemapOpenCLContext *ctx = avctx->priv;
    cl_mem dst_uv = (cl_mem)output->data[1];
    cl_int gmax = ctx->out_w / 4 - 1;
    cl_int lmax = ctx->out_h - 1;
    size_t gw[2], lw[2];
    cl_int cle;
    int err = 0, a;

    /* 4:2:0 chroma */
    lw[0] = 16; lw[1] = 1;
    gw[0] = (size_t)(ctx->out_w / 4); gw[1] = (size_t)(ctx->out_h / 2);
    a = 0;
    CL_SET_KERNEL_ARG(ctx->bio.k_c420_v, a++, cl_mem, &ctx->bio.img[2]);
    CL_SET_KERNEL_ARG(ctx->bio.k_c420_v, a++, cl_mem, &ctx->bio.img[3]);
    CL_SET_KERNEL_ARG(ctx->bio.k_c420_v, a++, cl_mem, &ctx->bio.img[4]);
    CL_SET_KERNEL_ARG(ctx->bio.k_c420_v, a++, cl_mem, &ctx->bio.img[5]);
    CL_SET_KERNEL_ARG(ctx->bio.k_c420_v, a++, cl_int, &lmax);
    cle = clEnqueueNDRangeKernel(ctx->command_queue, ctx->bio.k_c420_v, 2, NULL, gw, lw, 0, NULL, NULL);
    CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to enqueue silo_bio_c420_v: %d.\n", cle);
    lw[0] = 8;
    a = 0;
    CL_SET_KERNEL_ARG(ctx->bio.k_c420_h, a++, cl_mem, &ctx->bio.img[4]);
    CL_SET_KERNEL_ARG(ctx->bio.k_c420_h, a++, cl_mem, &ctx->bio.img[5]);
    CL_SET_KERNEL_ARG(ctx->bio.k_c420_h, a++, cl_mem, &dst_uv);
    CL_SET_KERNEL_ARG(ctx->bio.k_c420_h, a++, cl_int, &gmax);
    cle = clEnqueueNDRangeKernel(ctx->command_queue, ctx->bio.k_c420_h, 2, NULL, gw, lw, 0, NULL, NULL);
    CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to enqueue silo_bio_c420_h: %d.\n", cle);
    return 0;
fail:
    return err;
}

static int bio_run_dv(AVFilterContext *avctx, AVFrame *input, AVFrame *output, cl_mem dovi_lut, cl_mem lut3d,
                      cl_float4 dv_scale, cl_float4 dv_offset, cl_float4 tm_scale, cl_float4 tm_offset)
{
    SiloTonemapOpenCLContext *ctx = avctx->priv;
    const cl_image_format fmt_rgba16f = { .image_channel_order = CL_RGBA, .image_channel_data_type = CL_HALF_FLOAT };
    cl_mem src_y = (cl_mem)input->data[0], src_uv = (cl_mem)input->data[1];
    cl_mem dst_y = (cl_mem)output->data[0];
    size_t gw[2], lw[2];
    cl_int cle;
    int err = 0, a;

    for (int i = 0; i < 3; i++) {
        cl_image_desc desc = { .image_type = CL_MEM_OBJECT_IMAGE2D, .image_width = (size_t)(ctx->in_w / 4),
                               .image_height = (size_t)ctx->out_h };
        if (ctx->bio.img_dv[i])
            continue;
        ctx->bio.img_dv[i] = clCreateImage(ctx->ocf.hwctx->context, CL_MEM_READ_WRITE, &fmt_rgba16f, &desc, NULL, &cle);
        CL_FAIL_ON_ERROR(AVERROR(ENOMEM), "Failed to create the Dolby Vision intermediate image: %d.\n", cle);
    }

    lw[0] = 8; lw[1] = 1;
    gw[0] = (size_t)(ctx->in_w / 2); gw[1] = (size_t)(ctx->out_h / ctx->bio.dv_rows);
    a = 0;
    CL_SET_KERNEL_ARG(ctx->bio.k_vdv, a++, cl_mem,    &src_y);
    CL_SET_KERNEL_ARG(ctx->bio.k_vdv, a++, cl_mem,    &src_uv);
    CL_SET_KERNEL_ARG(ctx->bio.k_vdv, a++, cl_mem,    &dovi_lut);
    CL_SET_KERNEL_ARG(ctx->bio.k_vdv, a++, cl_mem,    &ctx->bio.img_dv[0]);
    CL_SET_KERNEL_ARG(ctx->bio.k_vdv, a++, cl_mem,    &ctx->bio.img_dv[1]);
    CL_SET_KERNEL_ARG(ctx->bio.k_vdv, a++, cl_mem,    &ctx->bio.img_dv[2]);
    CL_SET_KERNEL_ARG(ctx->bio.k_vdv, a++, cl_float4, &dv_scale);
    CL_SET_KERNEL_ARG(ctx->bio.k_vdv, a++, cl_float4, &dv_offset);
    cle = clEnqueueNDRangeKernel(ctx->command_queue, ctx->bio.k_vdv, 2, NULL, gw, lw, 0, NULL, NULL);
    CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to enqueue silo_bio_vdv: %d.\n", cle);

    gw[0] = (size_t)(ctx->out_w / 4); gw[1] = (size_t)ctx->out_h;
    a = 0;
    CL_SET_KERNEL_ARG(ctx->bio.k_final_dv, a++, cl_mem,    &ctx->bio.img_dv[0]);
    CL_SET_KERNEL_ARG(ctx->bio.k_final_dv, a++, cl_mem,    &ctx->bio.img_dv[1]);
    CL_SET_KERNEL_ARG(ctx->bio.k_final_dv, a++, cl_mem,    &ctx->bio.img_dv[2]);
    CL_SET_KERNEL_ARG(ctx->bio.k_final_dv, a++, cl_mem,    &lut3d);
    CL_SET_KERNEL_ARG(ctx->bio.k_final_dv, a++, cl_mem,    &dst_y);
    CL_SET_KERNEL_ARG(ctx->bio.k_final_dv, a++, cl_mem,    &ctx->bio.img[2]);
    CL_SET_KERNEL_ARG(ctx->bio.k_final_dv, a++, cl_mem,    &ctx->bio.img[3]);
    CL_SET_KERNEL_ARG(ctx->bio.k_final_dv, a++, cl_float4, &tm_scale);
    CL_SET_KERNEL_ARG(ctx->bio.k_final_dv, a++, cl_float4, &tm_offset);
    cle = clEnqueueNDRangeKernel(ctx->command_queue, ctx->bio.k_final_dv, 2, NULL, gw, lw, 0, NULL, NULL);
    CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to enqueue silo_bio_final_dv: %d.\n", cle);
    return bio_run_c420(avctx, output);
fail:
    return err;
}

static int bio_run(AVFilterContext *avctx, AVFrame *input, AVFrame *output, cl_mem lut3d,
                   cl_float4 tex_scale, cl_float4 tex_offset)
{
    SiloTonemapOpenCLContext *ctx = avctx->priv;
    const int R = ctx->bio.rows;
    cl_mem src_y = (cl_mem)input->data[0], src_uv = (cl_mem)input->data[1];
    cl_mem dst_y = (cl_mem)output->data[0];
    size_t gw[2], lw[2];
    cl_int cle;
    int err = 0, a;

    /* vertical passes: lanes are 16-bit columns of the source planes */
    lw[0] = 16; lw[1] = 1;
    gw[0] = (size_t)ctx->in_w; gw[1] = (size_t)(ctx->out_h / R);
    CL_SET_KERNEL_ARG(ctx->bio.k_vy, 0, cl_mem, &src_y);
    CL_SET_KERNEL_ARG(ctx->bio.k_vy, 1, cl_mem, &src_uv);
    CL_SET_KERNEL_ARG(ctx->bio.k_vy, 2, cl_mem, &ctx->bio.img[0]);
    CL_SET_KERNEL_ARG(ctx->bio.k_vy, 3, cl_mem, &ctx->bio.img[1]);
    cle = clEnqueueNDRangeKernel(ctx->command_queue, ctx->bio.k_vy, 2, NULL, gw, lw, 0, NULL, NULL);
    CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to enqueue silo_bio_v: %d.\n", cle);

    /* horizontal pass + LUT: lanes are groups of 4 output pixels */
    lw[0] = 8; lw[1] = 1;
    gw[0] = (size_t)(ctx->out_w / 4); gw[1] = (size_t)ctx->out_h;
    a = 0;
    CL_SET_KERNEL_ARG(ctx->bio.k_final, a++, cl_mem,    &ctx->bio.img[0]);
    CL_SET_KERNEL_ARG(ctx->bio.k_final, a++, cl_mem,    &ctx->bio.img[1]);
    CL_SET_KERNEL_ARG(ctx->bio.k_final, a++, cl_mem,    &lut3d);
    CL_SET_KERNEL_ARG(ctx->bio.k_final, a++, cl_mem,    &dst_y);
    CL_SET_KERNEL_ARG(ctx->bio.k_final, a++, cl_mem,    &ctx->bio.img[2]);
    CL_SET_KERNEL_ARG(ctx->bio.k_final, a++, cl_mem,    &ctx->bio.img[3]);
    CL_SET_KERNEL_ARG(ctx->bio.k_final, a++, cl_float4, &tex_scale);
    CL_SET_KERNEL_ARG(ctx->bio.k_final, a++, cl_float4, &tex_offset);
    cle = clEnqueueNDRangeKernel(ctx->command_queue, ctx->bio.k_final, 2, NULL, gw, lw, 0, NULL, NULL);
    CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to enqueue silo_bio_final: %d.\n", cle);

    return bio_run_c420(avctx, output);
fail:
    return err;
}

static int silo_tonemap_opencl_init_cl(AVFilterContext *avctx)
{
    SiloTonemapOpenCLContext *ctx = avctx->priv;
    const char *src = ff_source_silo_tonemap_cl;
    const char *apply_name;
    size_t staging_bytes;
    cl_int cle;
    int err;

    err = silo_opencl_load_program(avctx, src);
    if (err < 0)
        return err;

    ctx->command_queue = clCreateCommandQueue(ctx->ocf.hwctx->context,
                                              ctx->ocf.hwctx->device_id,
                                              0, &cle);
    CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to create OpenCL command queue: %d.\n", cle);

    ctx->params_buf = clCreateBuffer(ctx->ocf.hwctx->context,
                                     CL_MEM_READ_ONLY,
                                     sizeof(SiloColorResolved),
                                     NULL, &cle);
    CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to allocate OpenCL params buffer: %d.\n", cle);

    ctx->kernel_gamut_lut_gen = clCreateKernel(ctx->ocf.program, "silo_gamut_lut_gen_cl", &cle);
    CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to create silo_gamut_lut_gen_cl kernel: %d.\n", cle);
    ctx->kernel_dovi_pq_lut_gen = clCreateKernel(ctx->ocf.program, "silo_dovi_pq_lut_gen_cl", &cle);
    CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to create silo_dovi_pq_lut_gen_cl kernel: %d.\n", cle);
    ctx->kernel_lut_gen = clCreateKernel(ctx->ocf.program, "silo_lut_gen_cl", &cle);
    CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to create silo_lut_gen_cl kernel: %d.\n", cle);

    staging_bytes = (size_t)ctx->lut_size * (size_t)ctx->lut_size * (size_t)ctx->lut_size *
                    4 * sizeof(cl_ushort);
    ctx->lut_staging_buf = clCreateBuffer(ctx->ocf.hwctx->context,
                                          CL_MEM_READ_WRITE | CL_MEM_HOST_NO_ACCESS,
                                          staging_bytes, NULL, &cle);
    CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to allocate OpenCL LUT staging buffer (%zu bytes): %d.\n",
                     staging_bytes, cle);

    {
        cl_image_format dummy_fmt = {
            .image_channel_order     = CL_RGBA,
            .image_channel_data_type = CL_UNORM_INT16,
        };
        cl_image_desc dummy_desc = {
            .image_type        = CL_MEM_OBJECT_IMAGE3D,
            .image_width       = 1,
            .image_height      = 1,
            .image_depth       = 1,
            .image_row_pitch   = 0,
            .image_slice_pitch = 0,
        };
        cl_ushort zero_texel[4] = { 0, 32768, 32768, 65535 };
        ctx->dummy_gamut_img = clCreateImage(ctx->ocf.hwctx->context,
                                             CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                             &dummy_fmt, &dummy_desc, zero_texel, &cle);
        CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to create dummy OpenCL 3D gamut image: %d.\n", cle);
    }

    if (ctx->use_mitchell_scaled) {
        const char *huv_name = (ctx->in_planes == 2) ? "silo_mitchell_h_uv_sp_cl"
                                                     : "silo_mitchell_h_uv_p_cl";
        const char *c420_name = (ctx->out_planes == 2) ? "silo_chroma_420_mitchell_sp_cl"
                                                       : "silo_chroma_420_mitchell_p_cl";
        const char *dv_name  = (ctx->in_planes == 2) ? "silo_dovi_mitchell_h_sp_cl"
                                                     : "silo_dovi_mitchell_h_p_cl";
        int in_ch = (ctx->in_h + 1) >> 1;

        ctx->kernel_mitchell_h_y = clCreateKernel(ctx->ocf.program, "silo_mitchell_h_y_cl", &cle);
        CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to create silo_mitchell_h_y_cl kernel: %d.\n", cle);
        ctx->kernel_mitchell_h_uv = clCreateKernel(ctx->ocf.program, huv_name, &cle);
        CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to create %s kernel: %d.\n", huv_name, cle);
        ctx->kernel_mitchell_v_tm = clCreateKernel(ctx->ocf.program, "silo_mitchell_v_tonemap_444_cl", &cle);
        CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to create silo_mitchell_v_tonemap_444_cl kernel: %d.\n", cle);
        ctx->kernel_chroma_420 = clCreateKernel(ctx->ocf.program, c420_name, &cle);
        CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to create %s kernel: %d.\n", c420_name, cle);
        ctx->kernel_dovi_h = clCreateKernel(ctx->ocf.program, dv_name, &cle);
        CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to create %s kernel: %d.\n", dv_name, cle);
        ctx->kernel_mitchell_v_tm_rgb = clCreateKernel(ctx->ocf.program, "silo_mitchell_v_tonemap_rgb_cl", &cle);
        CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to create silo_mitchell_v_tonemap_rgb_cl kernel: %d.\n", cle);

        {
            cl_image_format fmt_r = { .image_channel_order = CL_R, .image_channel_data_type = CL_HALF_FLOAT };
            cl_image_format fmt_rg = { .image_channel_order = CL_RG, .image_channel_data_type = CL_HALF_FLOAT };
            cl_image_desc desc_hy = {
                .image_type   = CL_MEM_OBJECT_IMAGE2D,
                .image_width  = (size_t)ctx->out_w,
                .image_height = (size_t)ctx->in_h,
            };
            cl_image_desc desc_huv = {
                .image_type   = CL_MEM_OBJECT_IMAGE2D,
                .image_width  = (size_t)ctx->out_w,
                .image_height = (size_t)in_ch,
            };
            cl_image_desc desc_tm = {
                .image_type   = CL_MEM_OBJECT_IMAGE2D,
                .image_width  = (size_t)ctx->out_w,
                .image_height = (size_t)ctx->out_h,
            };

            ctx->horiz_y_img = clCreateImage(ctx->ocf.hwctx->context,
                                             CL_MEM_READ_WRITE | CL_MEM_HOST_NO_ACCESS,
                                             &fmt_r, &desc_hy, NULL, &cle);
            CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to allocate OpenCL horiz_y image: %d.\n", cle);

            ctx->horiz_uv_img = clCreateImage(ctx->ocf.hwctx->context,
                                              CL_MEM_READ_WRITE | CL_MEM_HOST_NO_ACCESS,
                                              &fmt_rg, &desc_huv, NULL, &cle);
            CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to allocate OpenCL horiz_uv image: %d.\n", cle);

            ctx->tm_uv_img = clCreateImage(ctx->ocf.hwctx->context,
                                           CL_MEM_READ_WRITE | CL_MEM_HOST_NO_ACCESS,
                                           &fmt_rg, &desc_tm, NULL, &cle);
            CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to allocate OpenCL tm_uv image: %d.\n", cle);
        }

        err = build_bilinear_table_cl(avctx, ctx->in_w, ctx->out_w, 0.0f, ctx->norm_scale,
                                      &ctx->hy_spans_buf, &ctx->hy_taps_buf);
        if (err < 0)
            goto fail;
        err = build_bilinear_table_cl(avctx, ctx->in_h, ctx->out_h, 0.0f, 1.0f,
                                      &ctx->vy_spans_buf, &ctx->vy_taps_buf);
        if (err < 0)
            goto fail;
        ctx->uv_tables_valid = 0;
    } else {
        if (!ctx->is_scaled) {
            if (ctx->in_planes == 2 && ctx->out_planes == 2)
                apply_name = "silo_apply_1to1_sp_to_sp";
            else if (ctx->in_planes == 3 && ctx->out_planes == 2)
                apply_name = "silo_apply_1to1_p_to_sp";
            else if (ctx->in_planes == 2 && ctx->out_planes == 3)
                apply_name = "silo_apply_1to1_sp_to_p";
            else
                apply_name = "silo_apply_1to1_p_to_p";
        } else {
            if (ctx->in_planes == 2 && ctx->out_planes == 2)
                apply_name = "silo_apply_scale_sp_to_sp";
            else if (ctx->in_planes == 3 && ctx->out_planes == 2)
                apply_name = "silo_apply_scale_p_to_sp";
            else if (ctx->in_planes == 2 && ctx->out_planes == 3)
                apply_name = "silo_apply_scale_sp_to_p";
            else
                apply_name = "silo_apply_scale_p_to_p";
        }

        ctx->kernel_apply = clCreateKernel(ctx->ocf.program, apply_name, &cle);
        CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to create %s kernel: %d.\n", apply_name, cle);
    }

    ctx->initialised = 1;
    return 0;

fail:
    silo_tonemap_opencl_release_cl(avctx);
    return err;
}

static int silo_tonemap_opencl_config_output(AVFilterLink *outlink)
{
    AVFilterContext *avctx = outlink->src;
    AVFilterLink *inlink = avctx->inputs[0];
    FilterLink *inl = ff_filter_link(inlink);
    SiloTonemapOpenCLContext *ctx = avctx->priv;
    AVHWFramesContext *in_frames_ctx;
    enum AVPixelFormat in_fmt, out_fmt;
    const AVPixFmtDescriptor *in_desc, *out_desc;
    int depth, shift, total_bits;
    int ret;

    if (!inl->hw_frames_ctx) {
        av_log(avctx, AV_LOG_ERROR, "silo_tonemap_opencl requires an OpenCL hardware frames context.\n");
        return AVERROR(EINVAL);
    }

    in_frames_ctx = (AVHWFramesContext *)inl->hw_frames_ctx->data;
    in_fmt = in_frames_ctx->sw_format;
    out_fmt = (ctx->format == AV_PIX_FMT_NONE) ? AV_PIX_FMT_NV12 : ctx->format;

    if (!format_in_list(in_fmt, supported_in_formats, FF_ARRAY_ELEMS(supported_in_formats))) {
        av_log(avctx, AV_LOG_ERROR, "Unsupported OpenCL input format: %s\n",
               av_get_pix_fmt_name(in_fmt));
        return AVERROR(ENOSYS);
    }
    if (!format_in_list(out_fmt, supported_out_formats, FF_ARRAY_ELEMS(supported_out_formats))) {
        av_log(avctx, AV_LOG_ERROR, "Unsupported OpenCL output format: %s\n",
               av_get_pix_fmt_name(out_fmt));
        return AVERROR(ENOSYS);
    }

    in_desc = av_pix_fmt_desc_get(in_fmt);
    out_desc = av_pix_fmt_desc_get(out_fmt);
    if (!in_desc || !out_desc)
        return AVERROR(EINVAL);

    ctx->in_fmt     = in_fmt;
    ctx->out_fmt    = out_fmt;
    ctx->in_desc    = in_desc;
    ctx->out_desc   = out_desc;
    ctx->in_planes  = av_pix_fmt_count_planes(in_fmt);
    ctx->out_planes = av_pix_fmt_count_planes(out_fmt);
    ctx->in_w       = inlink->w;
    ctx->in_h       = inlink->h;
    ctx->lut_size   = resolve_lut_size(&ctx->opt);

    /*
     * Compute P010/P012 CL_UNORM_INT16 rescaling factor:
     * For P010, samples are stored as (v10 << 6), read by CL_UNORM_INT16 as
     * (v10 * 64) / 65535.0, while silo_color expects v10 / 1023.0.
     * Ratio = 65535.0 / 65472.0.
     */
    depth = in_desc->comp[0].depth;
    shift = in_desc->comp[0].shift;
    total_bits = depth + shift;
    ctx->norm_scale = (float)((double)((1ULL << total_bits) - 1ULL) /
                              (double)(((1ULL << depth) - 1ULL) << shift));

    ret = silo_ff_resolve_scale_dims(inlink->w, inlink->h,
                                     ctx->opt.out_w, ctx->opt.out_h,
                                     &ctx->out_w, &ctx->out_h);
    if (ret < 0) {
        av_log(avctx, AV_LOG_ERROR, "Invalid scale dimensions w=%d h=%d for input %dx%d\n",
               ctx->opt.out_w, ctx->opt.out_h, inlink->w, inlink->h);
        return ret;
    }
    ctx->is_scaled = (ctx->out_w != ctx->in_w || ctx->out_h != ctx->in_h);
    ctx->use_mitchell_scaled = (ctx->is_scaled && ctx->opt.quality != SILO_QUALITY_FAST);
    ctx->balanced = (ctx->use_mitchell_scaled && ctx->opt.quality == SILO_QUALITY_BALANCED);
    ctx->last_desc_valid = 0;

    if (ctx->initialised)
        silo_tonemap_opencl_release_cl(avctx);

    ctx->ocf.output_format = out_fmt;
    ctx->ocf.output_width  = ctx->out_w;
    ctx->ocf.output_height = ctx->out_h;

    ret = ff_opencl_filter_config_output(outlink);
    if (ret < 0)
        return ret;

    if (ctx->is_scaled && inlink->sample_aspect_ratio.num) {
        av_reduce(&outlink->sample_aspect_ratio.num,
                  &outlink->sample_aspect_ratio.den,
                  (int64_t)inlink->sample_aspect_ratio.num * ctx->in_w * ctx->out_h,
                  (int64_t)inlink->sample_aspect_ratio.den * ctx->out_w * ctx->in_h,
                  INT_MAX);
    } else {
        outlink->sample_aspect_ratio = inlink->sample_aspect_ratio;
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

static uint64_t compute_dovi_pq_lut_hash(const SiloColorResolved *r)
{
    uint64_t h = 14695981039346656037ULL;
    h ^= ocl_fnv1a_bytes(r->dovi.comp, sizeof(r->dovi.comp));
    h *= 1099511628211ULL;
    h ^= ocl_fnv1a_bytes(r->yuv_to_rgb, sizeof(r->yuv_to_rgb));
    h *= 1099511628211ULL;
    h ^= ocl_fnv1a_bytes(r->yuv_to_rgb_offset, sizeof(r->yuv_to_rgb_offset));
    h *= 1099511628211ULL;
    h ^= ocl_fnv1a_bytes(r->dovi_lms_to_bt2020, sizeof(r->dovi_lms_to_bt2020));
    h *= 1099511628211ULL;
    h ^= ocl_fnv1a_bytes(r->lut_min, sizeof(r->lut_min));
    h *= 1099511628211ULL;
    h ^= ocl_fnv1a_bytes(r->lut_max, sizeof(r->lut_max));
    return h;
}

static int get_or_build_dovi_pq_lut3d(AVFilterContext *avctx,
                                      const SiloColorResolved *resolved,
                                      int *out_dim,
                                      cl_mem *out_image3d)
{
    SiloTonemapOpenCLContext *ctx = avctx->priv;
    const int n = FFMIN(ctx->lut_size, SILO_OCL_DOVI_LUT_MAX_DIM);
    uint64_t dhash = compute_dovi_pq_lut_hash(resolved);
    int hit = -1, victim = 0;
    uint64_t oldest = UINT64_MAX;
    cl_int cle;
    int err;

    *out_dim = n;
    for (int i = 0; i < SILO_OCL_DOVI_LUT_CACHE_SIZE; i++) {
        if (ctx->dovi_pq_cache[i].image3d &&
            ctx->dovi_pq_cache[i].lut_size == n &&
            ctx->dovi_pq_cache[i].hash == dhash) {
            hit = i;
            break;
        }
        if (!ctx->dovi_pq_cache[i].image3d) {
            victim = i;
            oldest = 0;
        } else if (ctx->dovi_pq_cache[i].last_used < oldest) {
            oldest = ctx->dovi_pq_cache[i].last_used;
            victim = i;
        }
    }

    if (hit >= 0) {
        ctx->dovi_pq_cache[hit].last_used = ++ctx->lru_counter;
        *out_image3d = ctx->dovi_pq_cache[hit].image3d;
        return 0;
    }

    SiloOCLLutEntry *slot = &ctx->dovi_pq_cache[victim];
    if (!slot->image3d || slot->lut_size != n) {
        if (slot->image3d) {
            clReleaseMemObject(slot->image3d);
            slot->image3d = NULL;
        }
        cl_image_format img_fmt = {
            .image_channel_order     = CL_RGBA,
            .image_channel_data_type = CL_HALF_FLOAT,
        };
        cl_image_desc img_desc = {
            .image_type        = CL_MEM_OBJECT_IMAGE3D,
            .image_width       = (size_t)n,
            .image_height      = (size_t)n,
            .image_depth       = (size_t)n,
            .image_row_pitch   = 0,
            .image_slice_pitch = 0,
        };
        slot->image3d = clCreateImage(ctx->ocf.hwctx->context,
                                      CL_MEM_READ_ONLY | CL_MEM_HOST_NO_ACCESS,
                                      &img_fmt, &img_desc, NULL, &cle);
        CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to create OpenCL DV PQ 3D LUT image (%d^3): %d.\n", n, cle);
        slot->lut_size = n;
    }

    if (!ctx->uploaded_params_valid || ctx->uploaded_params_hash != resolved->hash) {
        ctx->resolved_staging = *resolved;
        cle = clEnqueueWriteBuffer(ctx->command_queue, ctx->params_buf, CL_FALSE,
                                   0, sizeof(SiloColorResolved), &ctx->resolved_staging,
                                   0, NULL, NULL);
        CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to write OpenCL color params buffer: %d.\n", cle);
        ctx->uploaded_params_hash = resolved->hash;
        ctx->uploaded_params_valid = 1;
    }

    {
        cl_int cl_n = n;
        size_t total = (size_t)n * (size_t)n * (size_t)n;
        size_t local_sz = 64;
        size_t global_sz = FFALIGN(total, local_sz);

        CL_SET_KERNEL_ARG(ctx->kernel_dovi_pq_lut_gen, 0, cl_mem, &ctx->lut_staging_buf);
        CL_SET_KERNEL_ARG(ctx->kernel_dovi_pq_lut_gen, 1, cl_mem, &ctx->params_buf);
        CL_SET_KERNEL_ARG(ctx->kernel_dovi_pq_lut_gen, 2, cl_int, &cl_n);

        cle = clEnqueueNDRangeKernel(ctx->command_queue, ctx->kernel_dovi_pq_lut_gen,
                                     1, NULL, &global_sz, &local_sz, 0, NULL, NULL);
        CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to enqueue silo_dovi_pq_lut_gen_cl: %d.\n", cle);
    }

    {
        const size_t origin[3] = { 0, 0, 0 };
        const size_t region[3] = { (size_t)n, (size_t)n, (size_t)n };
        cle = clEnqueueCopyBufferToImage(ctx->command_queue,
                                         ctx->lut_staging_buf,
                                         slot->image3d,
                                         0, origin, region,
                                         0, NULL, NULL);
        CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to copy OpenCL DV PQ LUT buffer to 3D image: %d.\n", cle);
    }

    slot->hash = dhash;
    slot->last_used = ++ctx->lru_counter;
    *out_image3d = slot->image3d;
    return 0;

fail:
    return err;
}

static int get_or_build_lut3d(AVFilterContext *avctx,
                              const SiloColorResolved *resolved,
                              int is_dovi_pq_rgb_in,
                              cl_mem *out_image3d)
{
    SiloTonemapOpenCLContext *ctx = avctx->priv;
    const int n = ctx->lut_size;
    int hit = -1;
    int victim = 0;
    uint64_t oldest = UINT64_MAX;
    cl_int cle;
    int err;

    for (int i = 0; i < SILO_OCL_LUT_CACHE_SIZE; i++) {
        if (ctx->lut_cache[i].image3d &&
            ctx->lut_cache[i].lut_size == n &&
            ctx->lut_cache[i].is_dovi_pq_rgb_in == is_dovi_pq_rgb_in &&
            ctx->lut_cache[i].hash == resolved->hash) {
            hit = i;
            break;
        }
        if (!ctx->lut_cache[i].image3d) {
            victim = i;
            oldest = 0;
        } else if (ctx->lut_cache[i].last_used < oldest) {
            oldest = ctx->lut_cache[i].last_used;
            victim = i;
        }
    }

    if (hit >= 0) {
        ctx->lut_cache[hit].last_used = ++ctx->lru_counter;
        *out_image3d = ctx->lut_cache[hit].image3d;
        return 0;
    }

    /* Cache miss: allocate 3D RGBA16F image if needed */
    SiloOCLLutEntry *slot = &ctx->lut_cache[victim];
    if (!slot->image3d || slot->lut_size != n) {
        if (slot->image3d) {
            clReleaseMemObject(slot->image3d);
            slot->image3d = NULL;
        }
        cl_image_format img_fmt = {
            .image_channel_order     = CL_RGBA,
            .image_channel_data_type = CL_HALF_FLOAT,
        };
        cl_image_desc img_desc = {
            .image_type        = CL_MEM_OBJECT_IMAGE3D,
            .image_width       = (size_t)n,
            .image_height      = (size_t)n,
            .image_depth       = (size_t)n,
            .image_row_pitch   = 0,
            .image_slice_pitch = 0,
        };
        slot->image3d = clCreateImage(ctx->ocf.hwctx->context,
                                      CL_MEM_READ_ONLY | CL_MEM_HOST_NO_ACCESS,
                                      &img_fmt, &img_desc, NULL, &cle);
        CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to create OpenCL 3D LUT image (%d^3): %d.\n", n, cle);
        slot->lut_size = n;
    }

    /* Copy params to persistent struct before async write */
    if (!ctx->uploaded_params_valid || ctx->uploaded_params_hash != resolved->hash) {
        ctx->resolved_staging = *resolved;
        cle = clEnqueueWriteBuffer(ctx->command_queue, ctx->params_buf, CL_FALSE,
                                   0, sizeof(SiloColorResolved), &ctx->resolved_staging,
                                   0, NULL, NULL);
        CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to write OpenCL color params buffer: %d.\n", cle);
        ctx->uploaded_params_hash = resolved->hash;
        ctx->uploaded_params_valid = 1;
    }

    cl_mem gamut_img = ctx->dummy_gamut_img;
    err = ensure_gamut_lut_cl(avctx, resolved, &gamut_img);
    if (err < 0)
        goto fail;

    /* Dispatch GPU 3D LUT generator into flat staging buffer */
    {
        cl_int cl_n = n;
        cl_int cl_dv_rgb = is_dovi_pq_rgb_in ? 1 : 0;
        size_t total = (size_t)n * (size_t)n * (size_t)n;
        size_t local_sz = 64;
        size_t global_sz = FFALIGN(total, local_sz);

        CL_SET_KERNEL_ARG(ctx->kernel_lut_gen, 0, cl_mem, &ctx->lut_staging_buf);
        CL_SET_KERNEL_ARG(ctx->kernel_lut_gen, 1, cl_mem, &ctx->params_buf);
        CL_SET_KERNEL_ARG(ctx->kernel_lut_gen, 2, cl_mem, &gamut_img);
        CL_SET_KERNEL_ARG(ctx->kernel_lut_gen, 3, cl_int, &cl_n);
        CL_SET_KERNEL_ARG(ctx->kernel_lut_gen, 4, cl_int, &cl_dv_rgb);

        cle = clEnqueueNDRangeKernel(ctx->command_queue, ctx->kernel_lut_gen,
                                     1, NULL, &global_sz, &local_sz,
                                     0, NULL, NULL);
        CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to enqueue silo_lut_gen_cl: %d.\n", cle);
    }

    /* Portable OpenCL 1.2 copy: flat staging buffer -> cached image3d_t */
    {
        const size_t origin[3] = { 0, 0, 0 };
        const size_t region[3] = { (size_t)n, (size_t)n, (size_t)n };
        cle = clEnqueueCopyBufferToImage(ctx->command_queue,
                                         ctx->lut_staging_buf,
                                         slot->image3d,
                                         0, origin, region,
                                         0, NULL, NULL);
        CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to copy OpenCL LUT buffer to 3D image: %d.\n", cle);
    }

    slot->hash = resolved->hash;
    slot->is_dovi_pq_rgb_in = is_dovi_pq_rgb_in;
    slot->last_used = ++ctx->lru_counter;
    *out_image3d = slot->image3d;
    return 0;

fail:
    return err;
}

static int silo_tonemap_opencl_filter_frame(AVFilterLink *inlink, AVFrame *input)
{
    AVFilterContext *avctx = inlink->dst;
    AVFilterLink *outlink = avctx->outputs[0];
    SiloTonemapOpenCLContext *ctx = avctx->priv;
    AVFrame *output = NULL;
    SiloFrameColorDesc desc;
    SiloColorResolved resolved;
    cl_mem lut3d = NULL;
    cl_float4 tex_scale, tex_offset;
    int bio_done = 0;
    cl_float2 chroma_delta, tap_delta;
    cl_int out_w_cl, out_h_cl, do_dither_cl;
    size_t global_work[2], local_work[2];
    cl_int cle;
    int idx_arg = 0;
    int err;

    if (!input->hw_frames_ctx) {
        av_frame_free(&input);
        return AVERROR(EINVAL);
    }

    if (!ctx->initialised) {
        err = silo_tonemap_opencl_init_cl(avctx);
        if (err < 0)
            goto fail;
    }

    output = ff_get_video_buffer(outlink, outlink->w, outlink->h);
    if (!output) {
        err = AVERROR(ENOMEM);
        goto fail;
    }

    err = av_frame_copy_props(output, input);
    if (err < 0)
        goto fail;

    output->width  = outlink->w;
    output->height = outlink->h;
    if (ctx->is_scaled) {
        output->sample_aspect_ratio = outlink->sample_aspect_ratio;
        output->crop_top = output->crop_bottom = output->crop_left = output->crop_right = 0;
    }

    silo_ff_extract_frame_color_desc(input, ctx->in_fmt, &ctx->opt, &desc);
    if (ctx->last_desc_valid && memcmp(&desc, &ctx->last_desc, sizeof(desc)) == 0) {
        resolved = ctx->last_resolved;
    } else {
        silo_color_resolve(&ctx->color_state, &desc, &resolved);
        ctx->last_desc = desc;
        ctx->last_resolved = resolved;
        ctx->last_desc_valid = 1;
    }

    if (!output->data[0] || !output->data[1] || !input->data[0] || !input->data[1] ||
        (ctx->out_planes == 3 && !output->data[2]) ||
        (ctx->in_planes  == 3 && !input->data[2])) {
        err = AVERROR(EIO);
        goto fail;
    }

    if (ctx->use_mitchell_scaled) {
        cl_int in_w_cl  = ctx->in_w,  in_h_cl  = ctx->in_h;
        cl_int in_cw_cl = (ctx->in_w + 1) >> 1, in_ch_cl = (ctx->in_h + 1) >> 1;
        cl_int out_cw_cl = (ctx->out_w + 1) >> 1, out_ch_cl = (ctx->out_h + 1) >> 1;
        cl_float shift_x_cl = 0.25f, shift_y_cl = 0.0f;

        out_w_cl     = ctx->out_w;
        out_h_cl     = ctx->out_h;
        do_dither_cl = ctx->opt.dither ? 1 : 0;

        switch (input->chroma_location) {
        case AVCHROMA_LOC_TOPLEFT:
            shift_x_cl = 0.25f; shift_y_cl = 0.25f; break;
        case AVCHROMA_LOC_CENTER:
            shift_x_cl = 0.0f;  shift_y_cl = 0.0f;  break;
        case AVCHROMA_LOC_TOP:
            shift_x_cl = 0.0f;  shift_y_cl = 0.25f; break;
        case AVCHROMA_LOC_BOTTOMLEFT:
            shift_x_cl = 0.25f; shift_y_cl = -0.25f; break;
        case AVCHROMA_LOC_BOTTOM:
            shift_x_cl = 0.0f;  shift_y_cl = -0.25f; break;
        case AVCHROMA_LOC_LEFT:
        case AVCHROMA_LOC_UNSPECIFIED:
        default:
            shift_x_cl = 0.25f; shift_y_cl = 0.0f;  break;
        }

        const float n_f        = (float)ctx->lut_size;
        const float grid_scale = (n_f - 1.0f) / n_f;
        const float half_texel = 0.5f / n_f;

        if (resolved.src_is_dovi_ipt && !ctx->balanced) {
            cl_mem dovi_pq_lut3d = NULL;
            int dv_n = 0;
            cl_float4 dv_tex_scale, dv_tex_offset;
            cl_float4 tm_tex_scale, tm_tex_offset;
            cl_float2 dv_chroma_delta;
            dv_chroma_delta.s[0] = shift_x_cl / (float)in_cw_cl;
            dv_chroma_delta.s[1] = shift_y_cl / (float)in_ch_cl;

            err = ensure_dovi_cl_resources(avctx);
            if (err < 0)
                goto fail;
            err = get_or_build_dovi_pq_lut3d(avctx, &resolved, &dv_n, &dovi_pq_lut3d);
            if (err < 0)
                goto fail;
            err = get_or_build_lut3d(avctx, &resolved, 1, &lut3d);
            if (err < 0)
                goto fail;

            {
                const float dn_f = (float)dv_n;
                const float d_gs = (dn_f - 1.0f) / dn_f;
                const float d_ht = 0.5f / dn_f;
                dv_tex_scale.s[0]  = ctx->norm_scale * resolved.lut_scale[0] * d_gs;
                dv_tex_scale.s[1]  = ctx->norm_scale * resolved.lut_scale[1] * d_gs;
                dv_tex_scale.s[2]  = ctx->norm_scale * resolved.lut_scale[2] * d_gs;
                dv_tex_scale.s[3]  = 0.0f;
                dv_tex_offset.s[0] = resolved.lut_offset[0] * d_gs + d_ht;
                dv_tex_offset.s[1] = resolved.lut_offset[1] * d_gs + d_ht;
                dv_tex_offset.s[2] = resolved.lut_offset[2] * d_gs + d_ht;
                dv_tex_offset.s[3] = 0.0f;
            }

            tm_tex_scale.s[0] = tm_tex_scale.s[1] = tm_tex_scale.s[2] = grid_scale;
            tm_tex_scale.s[3] = 0.0f;
            tm_tex_offset.s[0] = tm_tex_offset.s[1] = tm_tex_offset.s[2] = half_texel;
            tm_tex_offset.s[3] = 0.0f;

            if (!ctx->bio.state || ctx->bio.chroma_loc != input->chroma_location)
                bio_setup(avctx, input->chroma_location, shift_x_cl, shift_y_cl);
            if (ctx->bio.state > 0 && ctx->bio.dv_ok) {
                err = bio_run_dv(avctx, input, output, dovi_pq_lut3d, lut3d,
                                 dv_tex_scale, dv_tex_offset, tm_tex_scale, tm_tex_offset);
                if (err < 0)
                    goto fail;
                bio_done = 1;
            }
            if (!bio_done) {
            /* SLM-tiled L2-resident 41^3 DV P5 3D-LUT + precomputed H-Mitchell (32x4) */
            idx_arg = 0;
            CL_SET_KERNEL_ARG(ctx->kernel_dovi_h, idx_arg++, cl_mem, &input->data[0]);
            CL_SET_KERNEL_ARG(ctx->kernel_dovi_h, idx_arg++, cl_mem, &input->data[1]);
            if (ctx->in_planes == 3) {
                CL_SET_KERNEL_ARG(ctx->kernel_dovi_h, idx_arg++, cl_mem, &input->data[2]);
            }
            CL_SET_KERNEL_ARG(ctx->kernel_dovi_h, idx_arg++, cl_mem,    &dovi_pq_lut3d);
            CL_SET_KERNEL_ARG(ctx->kernel_dovi_h, idx_arg++, cl_mem,    &ctx->dovi_hrgb_img);
            CL_SET_KERNEL_ARG(ctx->kernel_dovi_h, idx_arg++, cl_mem,    &ctx->dv_h_spans_buf);
            CL_SET_KERNEL_ARG(ctx->kernel_dovi_h, idx_arg++, cl_mem,    &ctx->dv_h_weights_buf);
            CL_SET_KERNEL_ARG(ctx->kernel_dovi_h, idx_arg++, cl_int,    &in_w_cl);
            CL_SET_KERNEL_ARG(ctx->kernel_dovi_h, idx_arg++, cl_int,    &in_h_cl);
            CL_SET_KERNEL_ARG(ctx->kernel_dovi_h, idx_arg++, cl_int,    &out_w_cl);
            CL_SET_KERNEL_ARG(ctx->kernel_dovi_h, idx_arg++, cl_float4, &dv_tex_scale);
            CL_SET_KERNEL_ARG(ctx->kernel_dovi_h, idx_arg++, cl_float4, &dv_tex_offset);
            CL_SET_KERNEL_ARG(ctx->kernel_dovi_h, idx_arg++, cl_float2, &dv_chroma_delta);

            local_work[0]  = 32;
            local_work[1]  = 4;
            global_work[0] = FFALIGN((size_t)ctx->out_w, local_work[0]);
            global_work[1] = FFALIGN((size_t)ctx->in_h,  local_work[1]);
            cle = clEnqueueNDRangeKernel(ctx->command_queue, ctx->kernel_dovi_h,
                                         2, NULL, global_work, local_work, 0, NULL, NULL);
            CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to enqueue silo_dovi_mitchell_h_cl: %d.\n", cle);

            /* 2-columns-per-thread Vertical bilinear-pair Mitchell + 65^3 3D-LUT */
            idx_arg = 0;
            CL_SET_KERNEL_ARG(ctx->kernel_mitchell_v_tm_rgb, idx_arg++, cl_mem,    &ctx->dovi_hrgb_img);
            CL_SET_KERNEL_ARG(ctx->kernel_mitchell_v_tm_rgb, idx_arg++, cl_mem,    &output->data[0]);
            CL_SET_KERNEL_ARG(ctx->kernel_mitchell_v_tm_rgb, idx_arg++, cl_mem,    &ctx->tm_uv_img);
            CL_SET_KERNEL_ARG(ctx->kernel_mitchell_v_tm_rgb, idx_arg++, cl_mem,    &ctx->vy_spans_buf);
            CL_SET_KERNEL_ARG(ctx->kernel_mitchell_v_tm_rgb, idx_arg++, cl_mem,    &ctx->vy_taps_buf);
            CL_SET_KERNEL_ARG(ctx->kernel_mitchell_v_tm_rgb, idx_arg++, cl_int,    &out_w_cl);
            CL_SET_KERNEL_ARG(ctx->kernel_mitchell_v_tm_rgb, idx_arg++, cl_int,    &out_h_cl);
            CL_SET_KERNEL_ARG(ctx->kernel_mitchell_v_tm_rgb, idx_arg++, cl_int,    &do_dither_cl);
            CL_SET_KERNEL_ARG(ctx->kernel_mitchell_v_tm_rgb, idx_arg++, cl_mem,    &lut3d);
            CL_SET_KERNEL_ARG(ctx->kernel_mitchell_v_tm_rgb, idx_arg++, cl_float4, &tm_tex_scale);
            CL_SET_KERNEL_ARG(ctx->kernel_mitchell_v_tm_rgb, idx_arg++, cl_float4, &tm_tex_offset);

            local_work[0]  = 16;
            local_work[1]  = 8;
            global_work[0] = FFALIGN((size_t)((ctx->out_w + 1) >> 1), local_work[0]);
            global_work[1] = FFALIGN((size_t)ctx->out_h, local_work[1]);
            cle = clEnqueueNDRangeKernel(ctx->command_queue, ctx->kernel_mitchell_v_tm_rgb,
                                         2, NULL, global_work, local_work, 0, NULL, NULL);
            CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to enqueue silo_mitchell_v_tonemap_rgb_cl: %d.\n", cle);
            }
        } else {
            if (!ctx->uv_tables_valid || ctx->uv_tables_chroma_loc != input->chroma_location) {
                err = build_bilinear_table_cl(avctx, in_cw_cl, ctx->out_w,
                                              shift_x_cl, ctx->norm_scale,
                                              &ctx->huv_spans_buf, &ctx->huv_taps_buf);
                if (err < 0)
                    goto fail;
                err = build_bilinear_table_cl(avctx, in_ch_cl, ctx->out_h,
                                              shift_y_cl, 1.0f,
                                              &ctx->vuv_spans_buf, &ctx->vuv_taps_buf);
                if (err < 0)
                    goto fail;
                ctx->uv_tables_chroma_loc = input->chroma_location;
                ctx->uv_tables_valid = 1;
            }

            err = get_or_build_lut3d(avctx, &resolved, 0, &lut3d);
            if (err < 0)
                goto fail;

            /* Mitchell-H already baked norm_scale into weights; fold LUT domain + texel center */
            tex_scale.s[0]  = resolved.lut_scale[0] * grid_scale;
            tex_scale.s[1]  = resolved.lut_scale[1] * grid_scale;
            tex_scale.s[2]  = resolved.lut_scale[2] * grid_scale;
            tex_scale.s[3]  = 0.0f;
            tex_offset.s[0] = resolved.lut_offset[0] * grid_scale + half_texel;
            tex_offset.s[1] = resolved.lut_offset[1] * grid_scale + half_texel;
            tex_offset.s[2] = resolved.lut_offset[2] * grid_scale + half_texel;
            tex_offset.s[3] = 0.0f;

            if (!ctx->bio.state || ctx->bio.chroma_loc != input->chroma_location)
                bio_setup(avctx, input->chroma_location, shift_x_cl, shift_y_cl);
            if (ctx->bio.state > 0) {
                err = bio_run(avctx, input, output, lut3d, tex_scale, tex_offset);
                if (err < 0)
                    goto fail;
                bio_done = 1;
            } else {
                /* 4-rows-per-thread Horizontal bilinear-pair Mitchell Y (Tile4-aligned 32x8) */
                local_work[0] = 32;
                local_work[1] = 8;
                idx_arg = 0;
                CL_SET_KERNEL_ARG(ctx->kernel_mitchell_h_y, idx_arg++, cl_mem, &input->data[0]);
                CL_SET_KERNEL_ARG(ctx->kernel_mitchell_h_y, idx_arg++, cl_mem, &ctx->horiz_y_img);
                CL_SET_KERNEL_ARG(ctx->kernel_mitchell_h_y, idx_arg++, cl_mem, &ctx->hy_spans_buf);
                CL_SET_KERNEL_ARG(ctx->kernel_mitchell_h_y, idx_arg++, cl_mem, &ctx->hy_taps_buf);
                CL_SET_KERNEL_ARG(ctx->kernel_mitchell_h_y, idx_arg++, cl_int, &in_h_cl);
                CL_SET_KERNEL_ARG(ctx->kernel_mitchell_h_y, idx_arg++, cl_int, &out_w_cl);

                global_work[0] = FFALIGN((size_t)ctx->out_w, local_work[0]);
                global_work[1] = FFALIGN((size_t)((ctx->in_h + 3) >> 2), local_work[1]);
                cle = clEnqueueNDRangeKernel(ctx->command_queue, ctx->kernel_mitchell_h_y,
                                             2, NULL, global_work, local_work, 0, NULL, NULL);
                CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to enqueue silo_mitchell_h_y_cl: %d.\n", cle);

                /* 4-rows-per-thread Horizontal bilinear-pair Mitchell UV (Tile4-aligned 32x8) */
                idx_arg = 0;
                CL_SET_KERNEL_ARG(ctx->kernel_mitchell_h_uv, idx_arg++, cl_mem, &input->data[1]);
                if (ctx->in_planes == 3) {
                    CL_SET_KERNEL_ARG(ctx->kernel_mitchell_h_uv, idx_arg++, cl_mem, &input->data[2]);
                }
                CL_SET_KERNEL_ARG(ctx->kernel_mitchell_h_uv, idx_arg++, cl_mem, &ctx->horiz_uv_img);
                CL_SET_KERNEL_ARG(ctx->kernel_mitchell_h_uv, idx_arg++, cl_mem, &ctx->huv_spans_buf);
                CL_SET_KERNEL_ARG(ctx->kernel_mitchell_h_uv, idx_arg++, cl_mem, &ctx->huv_taps_buf);
                CL_SET_KERNEL_ARG(ctx->kernel_mitchell_h_uv, idx_arg++, cl_int, &in_ch_cl);
                CL_SET_KERNEL_ARG(ctx->kernel_mitchell_h_uv, idx_arg++, cl_int, &out_w_cl);

                global_work[0] = FFALIGN((size_t)ctx->out_w, local_work[0]);
                global_work[1] = FFALIGN((size_t)((in_ch_cl + 3) >> 2), local_work[1]);
                cle = clEnqueueNDRangeKernel(ctx->command_queue, ctx->kernel_mitchell_h_uv,
                                             2, NULL, global_work, local_work, 0, NULL, NULL);
                CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to enqueue silo_mitchell_h_uv_cl: %d.\n", cle);

                /* 4-columns-per-thread Vertical bilinear-pair Mitchell + 65^3 3D-LUT */
                local_work[0] = 16;
                local_work[1] = 8;
                idx_arg = 0;
                CL_SET_KERNEL_ARG(ctx->kernel_mitchell_v_tm, idx_arg++, cl_mem,    &ctx->horiz_y_img);
                CL_SET_KERNEL_ARG(ctx->kernel_mitchell_v_tm, idx_arg++, cl_mem,    &ctx->horiz_uv_img);
                CL_SET_KERNEL_ARG(ctx->kernel_mitchell_v_tm, idx_arg++, cl_mem,    &output->data[0]);
                CL_SET_KERNEL_ARG(ctx->kernel_mitchell_v_tm, idx_arg++, cl_mem,    &ctx->tm_uv_img);
                CL_SET_KERNEL_ARG(ctx->kernel_mitchell_v_tm, idx_arg++, cl_mem,    &ctx->vy_spans_buf);
                CL_SET_KERNEL_ARG(ctx->kernel_mitchell_v_tm, idx_arg++, cl_mem,    &ctx->vy_taps_buf);
                CL_SET_KERNEL_ARG(ctx->kernel_mitchell_v_tm, idx_arg++, cl_mem,    &ctx->vuv_spans_buf);
                CL_SET_KERNEL_ARG(ctx->kernel_mitchell_v_tm, idx_arg++, cl_mem,    &ctx->vuv_taps_buf);
                CL_SET_KERNEL_ARG(ctx->kernel_mitchell_v_tm, idx_arg++, cl_int,    &out_w_cl);
                CL_SET_KERNEL_ARG(ctx->kernel_mitchell_v_tm, idx_arg++, cl_int,    &out_h_cl);
                CL_SET_KERNEL_ARG(ctx->kernel_mitchell_v_tm, idx_arg++, cl_int,    &do_dither_cl);
                CL_SET_KERNEL_ARG(ctx->kernel_mitchell_v_tm, idx_arg++, cl_mem,    &lut3d);
                CL_SET_KERNEL_ARG(ctx->kernel_mitchell_v_tm, idx_arg++, cl_float4, &tex_scale);
                CL_SET_KERNEL_ARG(ctx->kernel_mitchell_v_tm, idx_arg++, cl_float4, &tex_offset);

                global_work[0] = FFALIGN((size_t)((ctx->out_w + 3) >> 2), local_work[0]);
                global_work[1] = FFALIGN((size_t)ctx->out_h, local_work[1]);
                cle = clEnqueueNDRangeKernel(ctx->command_queue, ctx->kernel_mitchell_v_tm,
                                             2, NULL, global_work, local_work, 0, NULL, NULL);
                CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to enqueue silo_mitchell_v_tonemap_444_cl: %d.\n", cle);
            }
        }
        /* Single-pass 7x8 Mitchell 4:2:0 chroma downsampling via 5x4 bilinear folding */
        if (!bio_done) {
        idx_arg = 0;
        CL_SET_KERNEL_ARG(ctx->kernel_chroma_420, idx_arg++, cl_mem, &ctx->tm_uv_img);
        CL_SET_KERNEL_ARG(ctx->kernel_chroma_420, idx_arg++, cl_mem, &output->data[1]);
        if (ctx->out_planes == 3) {
            CL_SET_KERNEL_ARG(ctx->kernel_chroma_420, idx_arg++, cl_mem, &output->data[2]);
        }
        CL_SET_KERNEL_ARG(ctx->kernel_chroma_420, idx_arg++, cl_int, &out_w_cl);
        CL_SET_KERNEL_ARG(ctx->kernel_chroma_420, idx_arg++, cl_int, &out_h_cl);
        CL_SET_KERNEL_ARG(ctx->kernel_chroma_420, idx_arg++, cl_int, &out_cw_cl);
        CL_SET_KERNEL_ARG(ctx->kernel_chroma_420, idx_arg++, cl_int, &out_ch_cl);
        CL_SET_KERNEL_ARG(ctx->kernel_chroma_420, idx_arg++, cl_int, &do_dither_cl);

        local_work[0]  = 16;
        local_work[1]  = 16;
        global_work[0] = FFALIGN((size_t)out_cw_cl, local_work[0]);
        global_work[1] = FFALIGN((size_t)out_ch_cl, local_work[1]);
        cle = clEnqueueNDRangeKernel(ctx->command_queue, ctx->kernel_chroma_420,
                                     2, NULL, global_work, local_work, 0, NULL, NULL);
        CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to enqueue silo_chroma_420_mitchell_cl: %d.\n", cle);
        }

        output->chroma_location = AVCHROMA_LOC_LEFT;
    } else {
        err = get_or_build_lut3d(avctx, &resolved, 0, &lut3d);
        if (err < 0)
            goto fail;

        /* Fold P010 normalization, tight LUT domain, and texel-center [0.5/N .. (N-0.5)/N] */
        {
            const float n_f = (float)ctx->lut_size;
            const float grid_scale = (n_f - 1.0f) / n_f;
            const float half_texel = 0.5f / n_f;

            tex_scale.s[0] = ctx->norm_scale * resolved.lut_scale[0] * grid_scale;
            tex_scale.s[1] = ctx->norm_scale * resolved.lut_scale[1] * grid_scale;
            tex_scale.s[2] = ctx->norm_scale * resolved.lut_scale[2] * grid_scale;
            tex_scale.s[3] = 0.0f;

            tex_offset.s[0] = resolved.lut_offset[0] * grid_scale + half_texel;
            tex_offset.s[1] = resolved.lut_offset[1] * grid_scale + half_texel;
            tex_offset.s[2] = resolved.lut_offset[2] * grid_scale + half_texel;
            tex_offset.s[3] = 0.0f;
        }

        /* Chroma siting offset in normalized UV texture coordinates */
        {
            const float in_cw = (float)((ctx->in_w + 1) >> 1);
            const float in_ch = (float)((ctx->in_h + 1) >> 1);
            switch (input->chroma_location) {
            case AVCHROMA_LOC_TOPLEFT:
                chroma_delta.s[0] = 0.25f / in_cw;
                chroma_delta.s[1] = 0.25f / in_ch;
                break;
            case AVCHROMA_LOC_CENTER:
                chroma_delta.s[0] = 0.0f;
                chroma_delta.s[1] = 0.0f;
                break;
            case AVCHROMA_LOC_LEFT:
            case AVCHROMA_LOC_UNSPECIFIED:
            default:
                chroma_delta.s[0] = 0.25f / in_cw;
                chroma_delta.s[1] = 0.0f;
                break;
            }
        }

        /* 4-tap area downscale offset (enabled when downscaling > 1.25x) */
        {
            float ratio_x = (float)ctx->in_w / (float)ctx->out_w;
            float ratio_y = (float)ctx->in_h / (float)ctx->out_h;
            tap_delta.s[0] = (ratio_x > 1.25f) ? (0.25f / (float)ctx->out_w) : 0.0f;
            tap_delta.s[1] = (ratio_y > 1.25f) ? (0.25f / (float)ctx->out_h) : 0.0f;
        }

        CL_SET_KERNEL_ARG(ctx->kernel_apply, idx_arg++, cl_mem, &output->data[0]);
        CL_SET_KERNEL_ARG(ctx->kernel_apply, idx_arg++, cl_mem, &output->data[1]);
        if (ctx->out_planes == 3) {
            CL_SET_KERNEL_ARG(ctx->kernel_apply, idx_arg++, cl_mem, &output->data[2]);
        }

        CL_SET_KERNEL_ARG(ctx->kernel_apply, idx_arg++, cl_mem, &input->data[0]);
        CL_SET_KERNEL_ARG(ctx->kernel_apply, idx_arg++, cl_mem, &input->data[1]);
        if (ctx->in_planes == 3) {
            CL_SET_KERNEL_ARG(ctx->kernel_apply, idx_arg++, cl_mem, &input->data[2]);
        }

        CL_SET_KERNEL_ARG(ctx->kernel_apply, idx_arg++, cl_mem,    &lut3d);
        CL_SET_KERNEL_ARG(ctx->kernel_apply, idx_arg++, cl_float4, &tex_scale);
        CL_SET_KERNEL_ARG(ctx->kernel_apply, idx_arg++, cl_float4, &tex_offset);
        CL_SET_KERNEL_ARG(ctx->kernel_apply, idx_arg++, cl_float2, &chroma_delta);
        if (ctx->is_scaled) {
            CL_SET_KERNEL_ARG(ctx->kernel_apply, idx_arg++, cl_float2, &tap_delta);
        }

        out_w_cl     = ctx->out_w;
        out_h_cl     = ctx->out_h;
        do_dither_cl = ctx->opt.dither ? 1 : 0;
        CL_SET_KERNEL_ARG(ctx->kernel_apply, idx_arg++, cl_int, &out_w_cl);
        CL_SET_KERNEL_ARG(ctx->kernel_apply, idx_arg++, cl_int, &out_h_cl);
        CL_SET_KERNEL_ARG(ctx->kernel_apply, idx_arg++, cl_int, &do_dither_cl);

        local_work[0]  = 16;
        local_work[1]  = 16;
        global_work[0] = FFALIGN((size_t)((ctx->out_w + 1) >> 1), local_work[0]);
        global_work[1] = FFALIGN((size_t)((ctx->out_h + 1) >> 1), local_work[1]);

        cle = clEnqueueNDRangeKernel(ctx->command_queue, ctx->kernel_apply,
                                     2, NULL, global_work, local_work,
                                     0, NULL, NULL);
        CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to enqueue silo_tonemap_opencl apply kernel: %d.\n", cle);
    }

    /*
     * Explicitly synchronize OpenCL command queue before handing output frame
     * downstream (fixes Intel Arc / Arrow Lake VAAPI-QSV-OpenCL interop
     * surface-ordering corruption).
     */
    cle = clFinish(ctx->command_queue);
    CL_FAIL_ON_ERROR(AVERROR(EIO), "Failed to finish OpenCL command queue: %d.\n", cle);

    silo_ff_update_output_frame_props(output, &ctx->opt);
    output->colorspace  = outlink->colorspace;
    output->color_range = outlink->color_range;

    av_frame_free(&input);
    return ff_filter_frame(outlink, output);

fail:
    if (ctx->command_queue)
        clFinish(ctx->command_queue);
    av_frame_free(&input);
    av_frame_free(&output);
    return err;
}

static int silo_tonemap_opencl_query_formats(AVFilterContext *avctx)
{
    SiloTonemapOpenCLContext *ctx = avctx->priv;
    static const enum AVPixelFormat pix_fmts[] = { AV_PIX_FMT_OPENCL, AV_PIX_FMT_NONE };
    AVFilterFormats *formats;
    int ret;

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

    formats = ff_make_formats_list_singleton(ctx->opt.matrix >= 0 ? ctx->opt.matrix : AVCOL_SPC_BT709);
    if ((ret = ff_formats_ref(formats, &avctx->outputs[0]->incfg.color_spaces)) < 0)
        return ret;

    formats = ff_make_formats_list_singleton(ctx->opt.range >= 0 ? ctx->opt.range : AVCOL_RANGE_MPEG);
    if ((ret = ff_formats_ref(formats, &avctx->outputs[0]->incfg.color_ranges)) < 0)
        return ret;

    return 0;
}

static const AVOption silo_tonemap_opencl_options[] = {
    SILO_TONEMAP_COMMON_OPTIONS(SiloTonemapOpenCLContext, opt),
    { "block_io", "Use the Intel media block-IO kernels for the fused resize when the device supports them",
      offsetof(SiloTonemapOpenCLContext, opt_block_io), AV_OPT_TYPE_BOOL, { .i64 = 1 }, 0, 1, SILO_TONEMAP_OPT_FLAGS },
    { "format", "Output pixel format (nv12 or yuv420p)", offsetof(SiloTonemapOpenCLContext, format),
      AV_OPT_TYPE_PIXEL_FMT, { .i64 = AV_PIX_FMT_NV12 }, AV_PIX_FMT_NONE, INT_MAX, SILO_TONEMAP_OPT_FLAGS },
    { NULL }
};

AVFILTER_DEFINE_CLASS(silo_tonemap_opencl);

static const AVFilterPad silo_tonemap_opencl_inputs[] = {
    {
        .name         = "default",
        .type         = AVMEDIA_TYPE_VIDEO,
        .filter_frame = &silo_tonemap_opencl_filter_frame,
        .config_props = &ff_opencl_filter_config_input,
    },
};

static const AVFilterPad silo_tonemap_opencl_outputs[] = {
    {
        .name         = "default",
        .type         = AVMEDIA_TYPE_VIDEO,
        .config_props = &silo_tonemap_opencl_config_output,
    },
};

const FFFilter ff_vf_silo_tonemap_opencl = {
    .p.name         = "silo_tonemap_opencl",
    .p.description  = NULL_IF_CONFIG_SMALL("Silo high-speed GPU 3D-LUT HDR-to-SDR tone mapping (OpenCL)."),
    .priv_size      = sizeof(SiloTonemapOpenCLContext),
    .p.priv_class   = &silo_tonemap_opencl_class,
    .init           = &silo_tonemap_opencl_init,
    .uninit         = &silo_tonemap_opencl_uninit,
    FILTER_INPUTS(silo_tonemap_opencl_inputs),
    FILTER_OUTPUTS(silo_tonemap_opencl_outputs),
    FILTER_QUERY_FUNC(silo_tonemap_opencl_query_formats),
    .flags_internal = FF_FILTER_FLAG_HWFRAME_AWARE,
    .p.flags        = AVFILTER_FLAG_HWDEVICE,
};
