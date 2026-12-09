/*
 * Silo high-speed GPU OpenCL anti-aliased SDR scaler & 10-bit->8-bit dither filter.
 *
 * Uses CPU-precomputed hardware-bilinear tap-pair folding (2x fewer texture reads)
 * into 2D-tiled CL_HALF_FLOAT intermediates on Intel Arc / UHD / AMD / NVIDIA,
 * supporting Lanczos-3, Mitchell-Netravali, Catmull-Rom, Spline36, Bicubic, and
 * single-pass Bilinear/1:1 P010->NV12 dither.
 *
 * Copyright (c) 2026 Silo Contributors
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#include <math.h>
#include <stdint.h>
#include <string.h>

#define CL_USE_DEPRECATED_OPENCL_1_2_APIS

#include "libavutil/common.h"
#include "libavutil/mathematics.h"
#include "libavutil/mem.h"
#include "libavutil/opt.h"
#include "libavutil/pixdesc.h"

#include "avfilter.h"
#include "filters.h"
#include "formats.h"
#include "opencl.h"
#include "silo_scale_common.h"
#include "video.h"

extern const char *ff_source_silo_scale_cl;

static const enum AVPixelFormat supported_in_formats[] = {
    AV_PIX_FMT_NV12,
    AV_PIX_FMT_P010,
    AV_PIX_FMT_P012,
    AV_PIX_FMT_P016,
    AV_PIX_FMT_YUV420P,
    AV_PIX_FMT_YUV420P16,
};

static const enum AVPixelFormat supported_out_formats[] = {
    AV_PIX_FMT_NV12,
    AV_PIX_FMT_YUV420P,
};

typedef struct SiloScaleOpenCLContext {
    OpenCLFilterContext ocf;

    int opt_w;
    int opt_h;
    int algo;
    enum AVPixelFormat format;
    int dither;
    int passthrough;

    enum AVPixelFormat in_fmt;
    enum AVPixelFormat out_fmt;
    int in_planes;
    int out_planes;
    int in_w, in_h;
    int out_w, out_h;
    int in_cw, in_ch;
    int out_cw, out_ch;
    int is_scaled;
    int is_passthrough;
    int use_separable;
    int effective_dither;
    float norm_scale;

    int initialised;
    cl_command_queue command_queue;
    cl_kernel kernel_h_y;
    cl_kernel kernel_h_uv;
    cl_kernel kernel_v_y;
    cl_kernel kernel_v_uv;
    cl_kernel kernel_fast;

    cl_mem horiz_y_img;
    cl_mem horiz_uv_img;
    cl_mem hy_spans_buf,  hy_taps_buf;
    cl_mem vy_spans_buf,  vy_taps_buf;
    cl_mem huv_spans_buf, huv_taps_buf;
    cl_mem vuv_spans_buf, vuv_taps_buf;

    int tables_valid;
    int cur_crop_x, cur_crop_y;
    int cur_src_w, cur_src_h;
    int cur_src_cw, cur_src_ch;
    enum AVChromaLocation cur_chroma_loc;
} SiloScaleOpenCLContext;

static int fmt_in_list(enum AVPixelFormat fmt, const enum AVPixelFormat *list, int n)
{
    for (int i = 0; i < n; i++)
        if (list[i] == fmt)
            return 1;
    return 0;
}

static av_cold int silo_scale_opencl_init(AVFilterContext *avctx)
{
    return ff_opencl_filter_init(avctx);
}

static void release_cl_resources(AVFilterContext *avctx)
{
    SiloScaleOpenCLContext *ctx = avctx->priv;
    cl_int cle;

    CL_RELEASE_MEMORY(ctx->vuv_taps_buf);  ctx->vuv_taps_buf  = NULL;
    CL_RELEASE_MEMORY(ctx->vuv_spans_buf); ctx->vuv_spans_buf = NULL;
    CL_RELEASE_MEMORY(ctx->huv_taps_buf);  ctx->huv_taps_buf  = NULL;
    CL_RELEASE_MEMORY(ctx->huv_spans_buf); ctx->huv_spans_buf = NULL;
    CL_RELEASE_MEMORY(ctx->vy_taps_buf);   ctx->vy_taps_buf   = NULL;
    CL_RELEASE_MEMORY(ctx->vy_spans_buf);  ctx->vy_spans_buf  = NULL;
    CL_RELEASE_MEMORY(ctx->hy_taps_buf);   ctx->hy_taps_buf   = NULL;
    CL_RELEASE_MEMORY(ctx->hy_spans_buf);  ctx->hy_spans_buf  = NULL;
    ctx->tables_valid = 0;

    CL_RELEASE_MEMORY(ctx->horiz_uv_img);  ctx->horiz_uv_img  = NULL;
    CL_RELEASE_MEMORY(ctx->horiz_y_img);   ctx->horiz_y_img   = NULL;

    CL_RELEASE_KERNEL(ctx->kernel_fast);   ctx->kernel_fast   = NULL;
    CL_RELEASE_KERNEL(ctx->kernel_v_uv);   ctx->kernel_v_uv   = NULL;
    CL_RELEASE_KERNEL(ctx->kernel_v_y);    ctx->kernel_v_y    = NULL;
    CL_RELEASE_KERNEL(ctx->kernel_h_uv);   ctx->kernel_h_uv   = NULL;
    CL_RELEASE_KERNEL(ctx->kernel_h_y);    ctx->kernel_h_y    = NULL;

    if (ctx->command_queue) {
        cle = clReleaseCommandQueue(ctx->command_queue);
        if (cle != CL_SUCCESS)
            av_log(avctx, AV_LOG_ERROR, "silo_scale_opencl: release queue failed: %d\n", cle);
        ctx->command_queue = NULL;
    }
    if (ctx->ocf.program) {
        cle = clReleaseProgram(ctx->ocf.program);
        if (cle != CL_SUCCESS)
            av_log(avctx, AV_LOG_ERROR, "silo_scale_opencl: release program failed: %d\n", cle);
        ctx->ocf.program = NULL;
    }
    ctx->initialised = 0;
}

static av_cold void silo_scale_opencl_uninit(AVFilterContext *avctx)
{
    release_cl_resources(avctx);
    ff_opencl_filter_uninit(avctx);
}

static int load_program_safe(AVFilterContext *avctx, const char *src)
{
    SiloScaleOpenCLContext *ctx = avctx->priv;
    cl_int cle;

    ctx->ocf.program = clCreateProgramWithSource(ctx->ocf.hwctx->context, 1, &src, NULL, &cle);
    if (!ctx->ocf.program || cle != CL_SUCCESS) {
        av_log(avctx, AV_LOG_ERROR, "silo_scale_opencl: clCreateProgramWithSource failed: %d\n", cle);
        return AVERROR(EIO);
    }

    cle = clBuildProgram(ctx->ocf.program, 1, &ctx->ocf.hwctx->device_id,
                         "-cl-finite-math-only", NULL, NULL);
    if (cle != CL_SUCCESS) {
        size_t log_len = 0;
        av_log(avctx, AV_LOG_ERROR, "silo_scale_opencl: clBuildProgram failed: %d\n", cle);
        if (clGetProgramBuildInfo(ctx->ocf.program, ctx->ocf.hwctx->device_id,
                                  CL_PROGRAM_BUILD_LOG, 0, NULL, &log_len) == CL_SUCCESS && log_len > 0) {
            char *buf = av_malloc(log_len + 1);
            if (buf) {
                if (clGetProgramBuildInfo(ctx->ocf.program, ctx->ocf.hwctx->device_id,
                                          CL_PROGRAM_BUILD_LOG, log_len, buf, NULL) == CL_SUCCESS) {
                    buf[log_len] = '\0';
                    av_log(avctx, AV_LOG_ERROR, "OpenCL build log:\n%s\n", buf);
                }
                av_free(buf);
            }
        }
        clReleaseProgram(ctx->ocf.program);
        ctx->ocf.program = NULL;
        return AVERROR(EIO);
    }
    return 0;
}

/*
 * Fold consecutive same-sign taps into hardware-bilinear (coord_unnorm, weight) pairs
 * for CLK_NORMALIZED_COORDS_FALSE | CLK_FILTER_LINEAR.
 * Coordinates are strictly clamped inside [crop_off + 0.5, crop_off + in_dim - 0.5]
 * so 16px-padded hardware backing surfaces (e.g. 1920x1088 for 1920x1080) NEVER drift
 * or bleed padding rows/columns into active pixels.
 */
static int build_bilinear_table_cl(AVFilterContext *avctx,
                                   int crop_off, int in_dim, int out_dim, double scale,
                                   enum SiloScaleAlgo algo,
                                   double shift, float scale_mult,
                                   cl_mem *out_spans, cl_mem *out_taps)
{
    SiloScaleOpenCLContext *ctx = avctx->priv;
    const double fs     = fmax(scale, 1.0);
    const double inv_fs = 1.0 / fs;
    const double rad    = (double)silo_scale_kernel_radius(algo) * fs;
    const int max_raw   = (int)ceil(2.0 * rad) + 4;
    const double coord_lo = (double)crop_off + 0.5;
    const double coord_hi = (double)crop_off + (double)in_dim - 0.5;

    cl_int2   *spans   = av_calloc((size_t)out_dim, sizeof(*spans));
    size_t tap_cap     = (size_t)out_dim * (size_t)((max_raw + 1) / 2 + 2);
    cl_float2 *taps    = av_calloc(tap_cap, sizeof(*taps));
    int       *raw_idx = av_calloc((size_t)max_raw, sizeof(*raw_idx));
    double    *raw_wt  = av_calloc((size_t)max_raw, sizeof(*raw_wt));
    size_t tap_cnt     = 0;
    cl_int cle;
    int err = 0;

    if (!spans || !taps || !raw_idx || !raw_wt) {
        err = AVERROR(ENOMEM);
        goto done;
    }

    for (int o = 0; o < out_dim; o++) {
        double c = ((double)o + 0.5) * scale - 0.5 + shift;
        int i0 = (int)ceil(c - rad);
        int i1 = (int)floor(c + rad);
        int m = 0;
        double wsum = 0.0;

        for (int ix = i0; ix <= i1; ix++) {
            double w = silo_scale_kernel_weight(algo, (c - (double)ix) * inv_fs);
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
        double inv_w = (fabs(wsum) > 1e-12) ? ((double)scale_mult / wsum) : 0.0;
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
                ((raw_wt[k] > 0.0 && raw_wt[k + 1] > 0.0) ||
                 (raw_wt[k] < 0.0 && raw_wt[k + 1] < 0.0))) {
                double W = raw_wt[k] + raw_wt[k + 1];
                double pos = ((double)raw_idx[k] * raw_wt[k] + (double)raw_idx[k + 1] * raw_wt[k + 1]) / W;
                double coord = (double)crop_off + pos + 0.5;
                if (coord < coord_lo) coord = coord_lo;
                if (coord > coord_hi) coord = coord_hi;
                taps[tap_cnt].s[0] = (float)coord;
                taps[tap_cnt].s[1] = (float)W;
                tap_cnt++;
                k += 2;
            } else {
                double coord = (double)crop_off + (double)raw_idx[k] + 0.5;
                if (coord < coord_lo) coord = coord_lo;
                if (coord > coord_hi) coord = coord_hi;
                taps[tap_cnt].s[0] = (float)coord;
                taps[tap_cnt].s[1] = (float)raw_wt[k];
                tap_cnt++;
                k += 1;
            }
        }
        spans[o].s[0] = (cl_int)start;
        spans[o].s[1] = (cl_int)(tap_cnt - start);
    }

    if (tap_cnt == 0)
        tap_cnt = 1;

    CL_RELEASE_MEMORY(*out_spans); *out_spans = NULL;
    CL_RELEASE_MEMORY(*out_taps);  *out_taps  = NULL;

    *out_spans = clCreateBuffer(ctx->ocf.hwctx->context,
                                CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                (size_t)out_dim * sizeof(*spans), spans, &cle);
    CL_FAIL_ON_ERROR(AVERROR(EIO), "silo_scale_opencl: create span buffer failed: %d\n", cle);

    *out_taps = clCreateBuffer(ctx->ocf.hwctx->context,
                               CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                               tap_cnt * sizeof(*taps), taps, &cle);
    CL_FAIL_ON_ERROR(AVERROR(EIO), "silo_scale_opencl: create tap buffer failed: %d\n", cle);

    err = 0;
    goto done;
fail:
    CL_RELEASE_MEMORY(*out_spans); *out_spans = NULL;
    CL_RELEASE_MEMORY(*out_taps);  *out_taps  = NULL;
done:
    av_free(raw_wt);
    av_free(raw_idx);
    av_free(taps);
    av_free(spans);
    return err;
}

static cl_mem create_intermediate_image_cl(AVFilterContext *avctx,
                                           cl_context cl_ctx,
                                           cl_channel_order preferred_order,
                                           const cl_image_desc *desc,
                                           cl_int *out_cle)
{
    const cl_image_format candidates[] = {
        { .image_channel_order = preferred_order, .image_channel_data_type = CL_HALF_FLOAT },
        { .image_channel_order = CL_RGBA,         .image_channel_data_type = CL_HALF_FLOAT },
        { .image_channel_order = CL_RGBA,         .image_channel_data_type = CL_FLOAT },
    };
    cl_int cle = CL_SUCCESS;
    for (size_t i = 0; i < FF_ARRAY_ELEMS(candidates); i++) {
        cl_mem img = clCreateImage(cl_ctx, CL_MEM_READ_WRITE | CL_MEM_HOST_NO_ACCESS,
                                   &candidates[i], desc, NULL, &cle);
        if (img && cle == CL_SUCCESS) {
            if (i > 0) {
                av_log(avctx, AV_LOG_VERBOSE,
                       "silo_scale_opencl: using fallback intermediate image format #%zu\n", i);
            }
            *out_cle = CL_SUCCESS;
            return img;
        }
        if (img)
            clReleaseMemObject(img);
    }
    *out_cle = (cle != CL_SUCCESS) ? cle : CL_INVALID_VALUE;
    return NULL;
}

static int ensure_opencl_separable(AVFilterContext *avctx)
{
    SiloScaleOpenCLContext *ctx = avctx->priv;
    cl_int cle;
    int err;

    if (ctx->kernel_h_y && ctx->kernel_h_uv && ctx->kernel_v_y && ctx->kernel_v_uv &&
        ctx->horiz_y_img && ctx->horiz_uv_img)
        return 0;

    const char *huv_name = (ctx->in_planes == 2) ? "silo_scale_h_uv_sp_cl" : "silo_scale_h_uv_p_cl";
    const char *vuv_name = (ctx->out_planes == 2) ? "silo_scale_v_uv_sp_cl" : "silo_scale_v_uv_p_cl";

    if (!ctx->kernel_h_y) {
        ctx->kernel_h_y = clCreateKernel(ctx->ocf.program, "silo_scale_h_y_cl", &cle);
        CL_FAIL_ON_ERROR(AVERROR(EIO), "silo_scale_opencl: create kernel_h_y failed: %d\n", cle);
    }
    if (!ctx->kernel_h_uv) {
        ctx->kernel_h_uv = clCreateKernel(ctx->ocf.program, huv_name, &cle);
        CL_FAIL_ON_ERROR(AVERROR(EIO), "silo_scale_opencl: create %s failed: %d\n", huv_name, cle);
    }
    if (!ctx->kernel_v_y) {
        ctx->kernel_v_y = clCreateKernel(ctx->ocf.program, "silo_scale_v_y_cl", &cle);
        CL_FAIL_ON_ERROR(AVERROR(EIO), "silo_scale_opencl: create kernel_v_y failed: %d\n", cle);
    }
    if (!ctx->kernel_v_uv) {
        ctx->kernel_v_uv = clCreateKernel(ctx->ocf.program, vuv_name, &cle);
        CL_FAIL_ON_ERROR(AVERROR(EIO), "silo_scale_opencl: create %s failed: %d\n", vuv_name, cle);
    }

    if (!ctx->horiz_y_img) {
        cl_image_desc desc_hy = { .image_type = CL_MEM_OBJECT_IMAGE2D, .image_width = (size_t)ctx->out_w, .image_height = (size_t)ctx->in_h };
        ctx->horiz_y_img = create_intermediate_image_cl(avctx, ctx->ocf.hwctx->context,
                                                        CL_R, &desc_hy, &cle);
        CL_FAIL_ON_ERROR(AVERROR(EIO), "silo_scale_opencl: alloc horiz_y_img failed: %d\n", cle);
    }
    if (!ctx->horiz_uv_img) {
        cl_image_desc desc_huv = { .image_type = CL_MEM_OBJECT_IMAGE2D, .image_width = (size_t)ctx->out_cw, .image_height = (size_t)ctx->in_ch };
        ctx->horiz_uv_img = create_intermediate_image_cl(avctx, ctx->ocf.hwctx->context,
                                                         CL_RG, &desc_huv, &cle);
        CL_FAIL_ON_ERROR(AVERROR(EIO), "silo_scale_opencl: alloc horiz_uv_img failed: %d\n", cle);
    }

    ctx->tables_valid = 0;
    return 0;
fail:
    return err;
}

static int ensure_opencl_fast(AVFilterContext *avctx)
{
    SiloScaleOpenCLContext *ctx = avctx->priv;
    cl_int cle;
    int err;

    if (ctx->kernel_fast)
        return 0;

    ctx->kernel_fast = clCreateKernel(ctx->ocf.program, "silo_scale_fast_sp_to_sp_cl", &cle);
    CL_FAIL_ON_ERROR(AVERROR(EIO), "silo_scale_opencl: create kernel_fast failed: %d\n", cle);
    return 0;
fail:
    return err;
}

static int init_cl(AVFilterContext *avctx)
{
    SiloScaleOpenCLContext *ctx = avctx->priv;
    cl_int cle;
    int err;

    err = load_program_safe(avctx, ff_source_silo_scale_cl);
    if (err < 0)
        return err;

    ctx->command_queue = clCreateCommandQueue(ctx->ocf.hwctx->context,
                                              ctx->ocf.hwctx->device_id, 0, &cle);
    CL_FAIL_ON_ERROR(AVERROR(EIO), "silo_scale_opencl: clCreateCommandQueue failed: %d\n", cle);

    if (ctx->use_separable) {
        err = ensure_opencl_separable(avctx);
        if (err < 0)
            goto fail;
    } else {
        err = ensure_opencl_fast(avctx);
        if (err < 0)
            goto fail;
    }

    ctx->initialised = 1;
    return 0;
fail:
    release_cl_resources(avctx);
    return err;
}

static int silo_scale_opencl_config_output(AVFilterLink *outlink)
{
    AVFilterContext *avctx = outlink->src;
    AVFilterLink *inlink   = avctx->inputs[0];
    FilterLink *inl        = ff_filter_link(inlink);
    FilterLink *outl       = ff_filter_link(outlink);
    SiloScaleOpenCLContext *ctx = avctx->priv;
    AVHWFramesContext *in_frames_ctx;
    const AVPixFmtDescriptor *in_desc;
    int ret;

    if (!inl->hw_frames_ctx) {
        av_log(avctx, AV_LOG_ERROR, "silo_scale_opencl requires an OpenCL hardware frames context\n");
        return AVERROR(EINVAL);
    }

    in_frames_ctx = (AVHWFramesContext *)inl->hw_frames_ctx->data;
    ctx->in_fmt   = in_frames_ctx->sw_format;
    if (!fmt_in_list(ctx->in_fmt, supported_in_formats, FF_ARRAY_ELEMS(supported_in_formats))) {
        av_log(avctx, AV_LOG_ERROR, "silo_scale_opencl: unsupported input sw format %s\n",
               av_get_pix_fmt_name(ctx->in_fmt));
        return AVERROR(ENOSYS);
    }

    if (ctx->format == AV_PIX_FMT_NONE)
        ctx->out_fmt = (ctx->in_fmt == AV_PIX_FMT_YUV420P) ? AV_PIX_FMT_YUV420P : AV_PIX_FMT_NV12;
    else
        ctx->out_fmt = ctx->format;

    if (!fmt_in_list(ctx->out_fmt, supported_out_formats, FF_ARRAY_ELEMS(supported_out_formats))) {
        av_log(avctx, AV_LOG_ERROR, "silo_scale_opencl: unsupported output sw format %s\n",
               av_get_pix_fmt_name(ctx->out_fmt));
        return AVERROR(ENOSYS);
    }

    in_desc = av_pix_fmt_desc_get(ctx->in_fmt);
    if (!in_desc)
        return AVERROR(EINVAL);

    ctx->in_planes  = av_pix_fmt_count_planes(ctx->in_fmt);
    ctx->out_planes = av_pix_fmt_count_planes(ctx->out_fmt);
    ctx->in_w       = inlink->w;
    ctx->in_h       = inlink->h;
    ctx->in_cw      = (ctx->in_w + 1) >> 1;
    ctx->in_ch      = (ctx->in_h + 1) >> 1;

    ret = silo_ff_resolve_scale_dims(ctx->in_w, ctx->in_h, ctx->opt_w, ctx->opt_h, &ctx->out_w, &ctx->out_h);
    if (ret < 0)
        return ret;
    ctx->out_cw    = ctx->out_w >> 1;
    ctx->out_ch    = ctx->out_h >> 1;
    ctx->is_scaled = (ctx->out_w != ctx->in_w || ctx->out_h != ctx->in_h);
    ctx->is_passthrough = (ctx->passthrough && !ctx->is_scaled && ctx->in_fmt == ctx->out_fmt);

    /*
     * Exact ITU-R 10/12/16-bit -> 8-bit UNORM ratio:
     *   CL_UNORM_INT16 reads (v10 << 6) / 65535.0; we want (v10 / 4.0) / 255.0 = (v10 << 6) / 65280.0.
     *   Ratio = 65535.0 / 65280.0 = 257.0 / 256.0.
     */
    int in_high_depth = (in_desc->comp[0].depth > 8);
    ctx->norm_scale = in_high_depth ? (65535.0f / 65280.0f) : 1.0f;
    ctx->effective_dither = (ctx->dither >= 0) ? ctx->dither : (in_high_depth ? 1 : 0);

    /* Use separable path for planar I/O, high-quality scaling, or any downscale
     * (so algo=bilinear also gets scale-widened anti-aliased support). Keep the
     * fast 1-pass kernel for 1:1 semi-planar format conversion and magnification. */
    int is_downscale = (ctx->out_w < ctx->in_w || ctx->out_h < ctx->in_h);
    ctx->use_separable = (ctx->in_planes != 2 || ctx->out_planes != 2 ||
                          (ctx->is_scaled && (ctx->algo != SILO_SCALE_BILINEAR || is_downscale)));

    if (ctx->initialised)
        release_cl_resources(avctx);

    if (ctx->is_passthrough) {
        outlink->w = ctx->out_w;
        outlink->h = ctx->out_h;
        outlink->sample_aspect_ratio = inlink->sample_aspect_ratio;
        av_buffer_unref(&outl->hw_frames_ctx);
        outl->hw_frames_ctx = av_buffer_ref(inl->hw_frames_ctx);
        return outl->hw_frames_ctx ? 0 : AVERROR(ENOMEM);
    }

    ctx->ocf.output_format = ctx->out_fmt;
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
    return 0;
}

static int silo_scale_opencl_filter_frame(AVFilterLink *inlink, AVFrame *input)
{
    AVFilterContext *avctx = inlink->dst;
    AVFilterLink *outlink  = avctx->outputs[0];
    SiloScaleOpenCLContext *ctx = avctx->priv;
    AVFrame *output = NULL;
    size_t global_work[2], local_work[2];
    cl_int cle;
    int err;

    if (!input->hw_frames_ctx) {
        av_frame_free(&input);
        return AVERROR(EINVAL);
    }
    if (ctx->is_passthrough)
        return ff_filter_frame(outlink, input);

    if (!ctx->initialised) {
        err = init_cl(avctx);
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
    /* Compute active source rectangle (handles both 16px-padded textures and AVFrame crop_*).
     * Luma uses the exact (even or odd) crop_left/crop_top origin so excluded
     * border pixels are never sampled; 4:2:0 chroma spans the enclosing chroma
     * samples with a +0.5 chroma-pixel phase shift for odd crop origins. */
    size_t cl = input->crop_left;
    size_t cr = input->crop_right;
    size_t ct = input->crop_top;
    size_t cb = input->crop_bottom;
    int crop_x = 0, crop_y = 0, src_w = ctx->in_w, src_h = ctx->in_h;
    if (cl < (size_t)input->width && cr < (size_t)input->width - cl &&
        ct < (size_t)input->height && cb < (size_t)input->height - ct) {
        int cand_x = (int)cl;
        int cand_y = (int)ct;
        int cand_w = (int)((size_t)input->width  - cl - cr);
        int cand_h = (int)((size_t)input->height - ct - cb);
        if (cand_w > 0 && cand_h > 0 && cand_x + cand_w <= ctx->in_w && cand_y + cand_h <= ctx->in_h) {
            crop_x = cand_x;
            crop_y = cand_y;
            src_w  = cand_w;
            src_h  = cand_h;
        }
    }
    int crop_cx = crop_x >> 1;
    int crop_cy = crop_y >> 1;
    int end_cx  = FFMIN(ctx->in_cw, (crop_x + src_w + 1) >> 1);
    int end_cy  = FFMIN(ctx->in_ch, (crop_y + src_h + 1) >> 1);
    int src_cw  = FFMAX(1, end_cx - crop_cx);
    int src_ch  = FFMAX(1, end_cy - crop_cy);
    int crop_x_odd = crop_x & 1;
    int crop_y_odd = crop_y & 1;
    int has_crop = (crop_x != 0 || crop_y != 0 || src_w != input->width || src_h != input->height);
    int frame_scaled = (src_w != ctx->out_w || src_h != ctx->out_h || has_crop);
    int frame_downscale = (src_w > ctx->out_w || src_h > ctx->out_h);
    int frame_use_sep = (ctx->in_planes != 2 || ctx->out_planes != 2 ||
                         (frame_scaled && (ctx->algo != SILO_SCALE_BILINEAR || frame_downscale)));
    if (frame_scaled) {
        AVRational in_sar = input->sample_aspect_ratio.num ? input->sample_aspect_ratio : inlink->sample_aspect_ratio;
        if (has_crop && in_sar.num > 0 && in_sar.den > 0) {
            av_reduce(&output->sample_aspect_ratio.num,
                      &output->sample_aspect_ratio.den,
                      (int64_t)in_sar.num * src_w * ctx->out_h,
                      (int64_t)in_sar.den * ctx->out_w * src_h,
                      INT_MAX);
        } else {
            output->sample_aspect_ratio = outlink->sample_aspect_ratio;
        }
        output->crop_top = output->crop_bottom = output->crop_left = output->crop_right = 0;
        av_frame_side_data_remove_by_props(&output->side_data, &output->nb_side_data,
                                           AV_SIDE_DATA_PROP_SIZE_DEPENDENT);
    }

    if (frame_use_sep) {
        err = ensure_opencl_separable(avctx);
        if (err < 0)
            goto fail;
    } else {
        err = ensure_opencl_fast(avctx);
        if (err < 0)
            goto fail;
    }

    if (frame_use_sep) {
        enum AVChromaLocation loc = input->chroma_location;
        if (loc == AVCHROMA_LOC_UNSPECIFIED)
            loc = AVCHROMA_LOC_LEFT;
        if (!ctx->tables_valid || ctx->cur_chroma_loc != loc ||
            ctx->cur_crop_x != crop_x || ctx->cur_crop_y != crop_y ||
            ctx->cur_src_w != src_w || ctx->cur_src_h != src_h ||
            ctx->cur_src_cw != src_cw || ctx->cur_src_ch != src_ch) {
            ctx->tables_valid = 0;
            double scale_x = (double)src_w / (double)ctx->out_w;
            double scale_y = (double)src_h / (double)ctx->out_h;
            double csx, csy;
            silo_scale_chroma_shifts_420(loc, scale_x, scale_y, &csx, &csy);
            csx += 0.5 * (double)crop_x_odd;
            csy += 0.5 * (double)crop_y_odd;
            err = build_bilinear_table_cl(avctx, crop_x, src_w, ctx->out_w, scale_x, (enum SiloScaleAlgo)ctx->algo,
                                          0.0, ctx->norm_scale, &ctx->hy_spans_buf, &ctx->hy_taps_buf);
            if (err < 0) goto fail;
            /* V-pass reads our own compact intermediate [0..src_h-1], so crop_off = 0 */
            err = build_bilinear_table_cl(avctx, 0, src_h, ctx->out_h, scale_y, (enum SiloScaleAlgo)ctx->algo,
                                          0.0, 1.0f, &ctx->vy_spans_buf, &ctx->vy_taps_buf);
            if (err < 0) goto fail;
            err = build_bilinear_table_cl(avctx, crop_cx, src_cw, ctx->out_cw, scale_x, (enum SiloScaleAlgo)ctx->algo,
                                          csx, ctx->norm_scale, &ctx->huv_spans_buf, &ctx->huv_taps_buf);
            if (err < 0) goto fail;
            err = build_bilinear_table_cl(avctx, 0, src_ch, ctx->out_ch, scale_y, (enum SiloScaleAlgo)ctx->algo,
                                          csy, 1.0f, &ctx->vuv_spans_buf, &ctx->vuv_taps_buf);
            if (err < 0) goto fail;
            ctx->cur_crop_x     = crop_x;
            ctx->cur_crop_y     = crop_y;
            ctx->cur_src_w      = src_w;
            ctx->cur_src_h      = src_h;
            ctx->cur_src_cw     = src_cw;
            ctx->cur_src_ch     = src_ch;
            ctx->cur_chroma_loc = loc;
            ctx->tables_valid   = 1;
        }

        cl_int crop_y_cl = crop_y, crop_cy_cl = crop_cy;
        cl_int in_h_cl = src_h, out_w_cl = ctx->out_w, out_h_cl = ctx->out_h;
        cl_int in_ch_cl = src_ch, out_cw_cl = ctx->out_cw, out_ch_cl = ctx->out_ch;
        cl_int do_dith = ctx->effective_dither ? 1 : 0;

        /* 1. H-Y (4 rows/thread) */
        CL_SET_KERNEL_ARG(ctx->kernel_h_y, 0, cl_mem, &input->data[0]);
        CL_SET_KERNEL_ARG(ctx->kernel_h_y, 1, cl_mem, &ctx->horiz_y_img);
        CL_SET_KERNEL_ARG(ctx->kernel_h_y, 2, cl_mem, &ctx->hy_spans_buf);
        CL_SET_KERNEL_ARG(ctx->kernel_h_y, 3, cl_mem, &ctx->hy_taps_buf);
        CL_SET_KERNEL_ARG(ctx->kernel_h_y, 4, cl_int, &crop_y_cl);
        CL_SET_KERNEL_ARG(ctx->kernel_h_y, 5, cl_int, &in_h_cl);
        CL_SET_KERNEL_ARG(ctx->kernel_h_y, 6, cl_int, &out_w_cl);
        local_work[0]  = 16; local_work[1]  = 8;
        global_work[0] = FFALIGN((size_t)ctx->out_w, local_work[0]);
        global_work[1] = FFALIGN((size_t)((src_h + 3) >> 2), local_work[1]);
        cle = clEnqueueNDRangeKernel(ctx->command_queue, ctx->kernel_h_y, 2, NULL, global_work, local_work, 0, NULL, NULL);
        CL_FAIL_ON_ERROR(AVERROR(EIO), "silo_scale_opencl: enqueue h_y failed: %d\n", cle);

        /* 2. H-UV (4 rows/thread) */
        int arg_i = 0;
        CL_SET_KERNEL_ARG(ctx->kernel_h_uv, arg_i++, cl_mem, &input->data[1]);
        if (ctx->in_planes == 3) {
            CL_SET_KERNEL_ARG(ctx->kernel_h_uv, arg_i++, cl_mem, &input->data[2]);
        }
        CL_SET_KERNEL_ARG(ctx->kernel_h_uv, arg_i++, cl_mem, &ctx->horiz_uv_img);
        CL_SET_KERNEL_ARG(ctx->kernel_h_uv, arg_i++, cl_mem, &ctx->huv_spans_buf);
        CL_SET_KERNEL_ARG(ctx->kernel_h_uv, arg_i++, cl_mem, &ctx->huv_taps_buf);
        CL_SET_KERNEL_ARG(ctx->kernel_h_uv, arg_i++, cl_int, &crop_cy_cl);
        CL_SET_KERNEL_ARG(ctx->kernel_h_uv, arg_i++, cl_int, &in_ch_cl);
        CL_SET_KERNEL_ARG(ctx->kernel_h_uv, arg_i++, cl_int, &out_cw_cl);
        local_work[0]  = 16; local_work[1]  = 8;
        global_work[0] = FFALIGN((size_t)ctx->out_cw, local_work[0]);
        global_work[1] = FFALIGN((size_t)((src_ch + 3) >> 2), local_work[1]);
        cle = clEnqueueNDRangeKernel(ctx->command_queue, ctx->kernel_h_uv, 2, NULL, global_work, local_work, 0, NULL, NULL);
        CL_FAIL_ON_ERROR(AVERROR(EIO), "silo_scale_opencl: enqueue h_uv failed: %d\n", cle);

        /* 3. V-Y (4 cols/thread) */
        CL_SET_KERNEL_ARG(ctx->kernel_v_y, 0, cl_mem, &ctx->horiz_y_img);
        CL_SET_KERNEL_ARG(ctx->kernel_v_y, 1, cl_mem, &output->data[0]);
        CL_SET_KERNEL_ARG(ctx->kernel_v_y, 2, cl_mem, &ctx->vy_spans_buf);
        CL_SET_KERNEL_ARG(ctx->kernel_v_y, 3, cl_mem, &ctx->vy_taps_buf);
        CL_SET_KERNEL_ARG(ctx->kernel_v_y, 4, cl_int, &out_w_cl);
        CL_SET_KERNEL_ARG(ctx->kernel_v_y, 5, cl_int, &out_h_cl);
        CL_SET_KERNEL_ARG(ctx->kernel_v_y, 6, cl_int, &do_dith);
        local_work[0]  = 16; local_work[1]  = 8;
        global_work[0] = FFALIGN((size_t)((ctx->out_w + 3) >> 2), local_work[0]);
        global_work[1] = FFALIGN((size_t)ctx->out_h, local_work[1]);
        cle = clEnqueueNDRangeKernel(ctx->command_queue, ctx->kernel_v_y, 2, NULL, global_work, local_work, 0, NULL, NULL);
        CL_FAIL_ON_ERROR(AVERROR(EIO), "silo_scale_opencl: enqueue v_y failed: %d\n", cle);

        /* 4. V-UV (4 cols/thread) */
        arg_i = 0;
        CL_SET_KERNEL_ARG(ctx->kernel_v_uv, arg_i++, cl_mem, &ctx->horiz_uv_img);
        CL_SET_KERNEL_ARG(ctx->kernel_v_uv, arg_i++, cl_mem, &output->data[1]);
        if (ctx->out_planes == 3) {
            CL_SET_KERNEL_ARG(ctx->kernel_v_uv, arg_i++, cl_mem, &output->data[2]);
        }
        CL_SET_KERNEL_ARG(ctx->kernel_v_uv, arg_i++, cl_mem, &ctx->vuv_spans_buf);
        CL_SET_KERNEL_ARG(ctx->kernel_v_uv, arg_i++, cl_mem, &ctx->vuv_taps_buf);
        CL_SET_KERNEL_ARG(ctx->kernel_v_uv, arg_i++, cl_int, &out_cw_cl);
        CL_SET_KERNEL_ARG(ctx->kernel_v_uv, arg_i++, cl_int, &out_ch_cl);
        CL_SET_KERNEL_ARG(ctx->kernel_v_uv, arg_i++, cl_int, &do_dith);
        local_work[0]  = 16; local_work[1]  = 8;
        global_work[0] = FFALIGN((size_t)((ctx->out_cw + 3) >> 2), local_work[0]);
        global_work[1] = FFALIGN((size_t)ctx->out_ch, local_work[1]);
        cle = clEnqueueNDRangeKernel(ctx->command_queue, ctx->kernel_v_uv, 2, NULL, global_work, local_work, 0, NULL, NULL);
        CL_FAIL_ON_ERROR(AVERROR(EIO), "silo_scale_opencl: enqueue v_uv failed: %d\n", cle);
    } else {
        double scale_x = (double)src_w / (double)ctx->out_w;
        double scale_y = (double)src_h / (double)ctx->out_h;
        double csx, csy;
        silo_scale_chroma_shifts_420(input->chroma_location, scale_x, scale_y, &csx, &csy);
        csx += 0.5 * (double)crop_x_odd;
        csy += 0.5 * (double)crop_y_odd;
        cl_int4 in_crop = {{ (cl_int)crop_x, (cl_int)crop_y, (cl_int)src_w, (cl_int)src_h }};
        cl_float2 chroma_shift = {{ (cl_float)csx, (cl_float)csy }};
        float sx = (float)scale_x;
        float sy = (float)scale_y;
        cl_float2 tap_delta = {{
            (sx > 1.5f) ? (0.25f * sx) : 0.0f,
            (sy > 1.5f) ? (0.25f * sy) : 0.0f
        }};
        cl_float ns = ctx->norm_scale;
        cl_int ow = ctx->out_w, oh = ctx->out_h;
        cl_int is_1to1 = (src_w == ctx->out_w && src_h == ctx->out_h && !crop_x_odd && !crop_y_odd) ? 1 : 0;
        cl_int do_dith = ctx->effective_dither ? 1 : 0;

        CL_SET_KERNEL_ARG(ctx->kernel_fast,  0, cl_mem,    &output->data[0]);
        CL_SET_KERNEL_ARG(ctx->kernel_fast,  1, cl_mem,    &output->data[1]);
        CL_SET_KERNEL_ARG(ctx->kernel_fast,  2, cl_mem,    &input->data[0]);
        CL_SET_KERNEL_ARG(ctx->kernel_fast,  3, cl_mem,    &input->data[1]);
        CL_SET_KERNEL_ARG(ctx->kernel_fast,  4, cl_int4,   &in_crop);
        CL_SET_KERNEL_ARG(ctx->kernel_fast,  5, cl_float2, &chroma_shift);
        CL_SET_KERNEL_ARG(ctx->kernel_fast,  6, cl_float2, &tap_delta);
        CL_SET_KERNEL_ARG(ctx->kernel_fast,  7, cl_float,  &ns);
        CL_SET_KERNEL_ARG(ctx->kernel_fast,  8, cl_int,    &ow);
        CL_SET_KERNEL_ARG(ctx->kernel_fast,  9, cl_int,    &oh);
        CL_SET_KERNEL_ARG(ctx->kernel_fast, 10, cl_int,    &is_1to1);
        CL_SET_KERNEL_ARG(ctx->kernel_fast, 11, cl_int,    &do_dith);

        local_work[0]  = 16; local_work[1]  = 16;
        global_work[0] = FFALIGN((size_t)((ctx->out_w + 1) >> 1), local_work[0]);
        global_work[1] = FFALIGN((size_t)((ctx->out_h + 1) >> 1), local_work[1]);
        cle = clEnqueueNDRangeKernel(ctx->command_queue, ctx->kernel_fast, 2, NULL, global_work, local_work, 0, NULL, NULL);
        CL_FAIL_ON_ERROR(AVERROR(EIO), "silo_scale_opencl: enqueue kernel_fast failed: %d\n", cle);
    }

    cle = clFinish(ctx->command_queue);
    CL_FAIL_ON_ERROR(AVERROR(EIO), "silo_scale_opencl: clFinish failed: %d\n", cle);

    av_frame_free(&input);
    return ff_filter_frame(outlink, output);

fail:
    if (ctx->command_queue)
        clFinish(ctx->command_queue);
    av_frame_free(&input);
    av_frame_free(&output);
    return err;
}

#define OFFSET(x) offsetof(SiloScaleOpenCLContext, x)
static const AVOption silo_scale_opencl_options[] = {
    { "w", "Output width (0=same, -2=preserve aspect even)", OFFSET(opt_w), AV_OPT_TYPE_INT, { .i64 = 0 }, -2, 16384, SILO_SCALE_OPT_FLAGS },
    { "h", "Output height (0=same, -2=preserve aspect even)", OFFSET(opt_h), AV_OPT_TYPE_INT, { .i64 = 0 }, -2, 16384, SILO_SCALE_OPT_FLAGS },
    SILO_SCALE_ALGO_OPTIONS(SiloScaleOpenCLContext, algo),
    { "format", "Output pixel format (none/same, nv12, yuv420p)", OFFSET(format), AV_OPT_TYPE_PIXEL_FMT, { .i64 = AV_PIX_FMT_NONE }, AV_PIX_FMT_NONE, INT_MAX, SILO_SCALE_OPT_FLAGS },
    { "dither", "Apply 8x8 ordered Bayer dithering (-1=auto, 0=off, 1=on)", OFFSET(dither), AV_OPT_TYPE_INT, { .i64 = -1 }, -1, 1, SILO_SCALE_OPT_FLAGS },
    { "passthrough", "Zero-copy passthrough when 1:1 and format matches", OFFSET(passthrough), AV_OPT_TYPE_BOOL, { .i64 = 1 }, 0, 1, SILO_SCALE_OPT_FLAGS },
    { NULL }
};

AVFILTER_DEFINE_CLASS(silo_scale_opencl);

static const AVFilterPad silo_scale_opencl_inputs[] = {
    {
        .name         = "default",
        .type         = AVMEDIA_TYPE_VIDEO,
        .filter_frame = &silo_scale_opencl_filter_frame,
        .config_props = &ff_opencl_filter_config_input,
    },
};

static const AVFilterPad silo_scale_opencl_outputs[] = {
    {
        .name         = "default",
        .type         = AVMEDIA_TYPE_VIDEO,
        .config_props = &silo_scale_opencl_config_output,
    },
};

const FFFilter ff_vf_silo_scale_opencl = {
    .p.name         = "silo_scale_opencl",
    .p.description  = NULL_IF_CONFIG_SMALL("Silo GPU-accelerated anti-aliased SDR scaler (OpenCL)"),
    .priv_size      = sizeof(SiloScaleOpenCLContext),
    .p.priv_class   = &silo_scale_opencl_class,
    .init           = &silo_scale_opencl_init,
    .uninit         = &silo_scale_opencl_uninit,
    FILTER_INPUTS(silo_scale_opencl_inputs),
    FILTER_OUTPUTS(silo_scale_opencl_outputs),
    FILTER_SINGLE_PIXFMT(AV_PIX_FMT_OPENCL),
    .flags_internal = FF_FILTER_FLAG_HWFRAME_AWARE,
    .p.flags        = AVFILTER_FLAG_HWDEVICE,
};
