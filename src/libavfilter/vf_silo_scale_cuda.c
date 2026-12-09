/*
 * Silo high-speed CUDA SDR scaling & 10-bit->8-bit dither filter.
 *
 * Replaces FFmpeg's scale_cuda with:
 *   - Zero per-frame cuTexObjectCreate/Destroy thrashing
 *   - Proper anti-aliased downscale support widening (Lanczos-3, Mitchell,
 *     Catmull-Rom, Spline36, Bicubic, Bilinear) via cached 1D GPU tap tables
 *   - Exact 4:2:0 chroma siting preservation (AVCHROMA_LOC_LEFT/CENTER/TOPLEFT)
 *   - 2-launch combined Y+UV separable FP16 pipeline (or 1-launch 4x2 P010->NV12
 *     dither / 0-launch passthrough when 1:1)
 *
 * Copyright (c) 2026 Silo Contributors
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#include <math.h>
#include <stdint.h>
#include <string.h>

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
#include "silo_scale_common.h"
#include "video.h"

#define SILO_SCALE_FMT_NV12    0
#define SILO_SCALE_FMT_YUV420P 1
#define SILO_SCALE_FMT_P010    2
#define SILO_SCALE_FMT_P016    3

#define DIV_UP(a, b) (((a) + (b) - 1) / (b))
#define CHECK_CU(x)  FF_CUDA_CHECK_DL(ctx, s->hwctx->internal->cuda_dl, x)

typedef struct SiloInt4 {
    int32_t x, y, z, w;
} SiloInt4;

static const enum AVPixelFormat supported_in_formats[] = {
    AV_PIX_FMT_NV12,
    AV_PIX_FMT_P010,
    AV_PIX_FMT_P016,
    AV_PIX_FMT_YUV420P,
};

static const enum AVPixelFormat supported_out_formats[] = {
    AV_PIX_FMT_NV12,
    AV_PIX_FMT_YUV420P,
};

typedef struct SiloScaleCUDAContext {
    const AVClass *class;

    int opt_w;
    int opt_h;
    int algo;
    char *format_str;
    int dither;       /* -1=auto (1 for 10/16->8, 0 for 8->8), 0=off, 1=on */
    int passthrough;  /* 1=zero-copy pass when 1:1 same format */

    AVCUDADeviceContext *hwctx;
    AVBufferRef *frames_ctx;

    enum AVPixelFormat in_fmt;
    enum AVPixelFormat out_fmt;
    int in_fmt_id;
    int out_fmt_id;
    int in_w, in_h;
    int out_w, out_h;
    int in_cw, in_ch;
    int out_cw, out_ch;
    int is_scaled;
    int is_passthrough;
    int effective_dither;
    float in_scale_factor;

    CUmodule   cu_module;
    CUfunction cu_func_sep_h;
    CUfunction cu_func_sep_v;
    CUfunction cu_func_1to1_p010;
    CUfunction cu_func_1to1_generic;
    CUfunction cu_func_bilinear;

    CUdeviceptr d_hy;
    CUdeviceptr d_huv;
    CUdeviceptr d_hy_spans,  d_hy_weights;
    CUdeviceptr d_vy_spans,  d_vy_weights;
    CUdeviceptr d_huv_spans, d_huv_weights;
    CUdeviceptr d_vuv_spans, d_vuv_weights;

    int tables_valid;
    int cur_src_w, cur_src_h;
    int cur_src_cw, cur_src_ch;
    int cur_crop_x_odd, cur_crop_y_odd;
    enum AVChromaLocation cur_chroma_loc;
} SiloScaleCUDAContext;

static int fmt_in_list(enum AVPixelFormat fmt, const enum AVPixelFormat *list, int n)
{
    for (int i = 0; i < n; i++)
        if (list[i] == fmt)
            return 1;
    return 0;
}

static int pixfmt_to_id(enum AVPixelFormat fmt)
{
    switch (fmt) {
    case AV_PIX_FMT_NV12:    return SILO_SCALE_FMT_NV12;
    case AV_PIX_FMT_YUV420P: return SILO_SCALE_FMT_YUV420P;
    case AV_PIX_FMT_P010:    return SILO_SCALE_FMT_P010;
    case AV_PIX_FMT_P016:    return SILO_SCALE_FMT_P016;
    default:                 return -1;
    }
}

static void free_gpu_ptr(AVFilterContext *ctx, CUdeviceptr *p)
{
    SiloScaleCUDAContext *s = ctx->priv;
    CudaFunctions *cu = s->hwctx->internal->cuda_dl;
    if (*p) {
        CHECK_CU(cu->cuMemFree(*p));
        *p = 0;
    }
}

static void free_gpu_buffers(AVFilterContext *ctx)
{
    SiloScaleCUDAContext *s = ctx->priv;
    free_gpu_ptr(ctx, &s->d_hy);
    free_gpu_ptr(ctx, &s->d_huv);
    free_gpu_ptr(ctx, &s->d_hy_spans);
    free_gpu_ptr(ctx, &s->d_hy_weights);
    free_gpu_ptr(ctx, &s->d_vy_spans);
    free_gpu_ptr(ctx, &s->d_vy_weights);
    free_gpu_ptr(ctx, &s->d_huv_spans);
    free_gpu_ptr(ctx, &s->d_huv_weights);
    free_gpu_ptr(ctx, &s->d_vuv_spans);
    free_gpu_ptr(ctx, &s->d_vuv_weights);
    s->tables_valid = 0;
}

static int upload_tap_table_cuda(AVFilterContext *ctx,
                                 int in_dim, int out_dim, double scale,
                                 enum SiloScaleAlgo algo,
                                 double shift, float scale_mult,
                                 CUdeviceptr *d_spans, CUdeviceptr *d_weights)
{
    SiloScaleCUDAContext *s = ctx->priv;
    CudaFunctions *cu = s->hwctx->internal->cuda_dl;

    const double fs     = fmax(scale, 1.0);
    const double inv_fs = 1.0 / fs;
    const double rad    = (double)silo_scale_kernel_radius(algo) * fs;
    const int max_raw   = (int)ceil(2.0 * rad) + 4;

    SiloInt4 *spans = av_calloc((size_t)out_dim, sizeof(*spans));
    size_t w_cap = (size_t)out_dim * (size_t)max_raw;
    float *wts   = av_calloc(w_cap, sizeof(*wts));
    size_t w_cnt = 0;
    int ret = 0;

    if (!spans || !wts) {
        ret = AVERROR(ENOMEM);
        goto done;
    }

    for (int o = 0; o < out_dim; o++) {
        double c = ((double)o + 0.5) * scale - 0.5 + shift;
        int x0 = (int)ceil(c - rad);
        int x1 = (int)floor(c + rad);
        int cnt = x1 - x0 + 1;
        if (cnt < 1) {
            x0 = x1 = av_clip((int)llround(c), 0, in_dim - 1);
            cnt = 1;
        }
        if (w_cnt + (size_t)cnt > w_cap) {
            size_t new_cap = FFMAX(w_cap * 2, w_cnt + (size_t)cnt);
            float *nw = av_realloc_array(wts, new_cap, sizeof(*wts));
            if (!nw) {
                ret = AVERROR(ENOMEM);
                goto done;
            }
            wts = nw;
            w_cap = new_cap;
        }
        size_t start = w_cnt;
        double wsum = 0.0;
        for (int k = 0; k < cnt; k++) {
            double w = silo_scale_kernel_weight(algo, (c - (double)(x0 + k)) * inv_fs);
            wts[w_cnt++] = (float)w;
            wsum += w;
        }
        double inv_w = (fabs(wsum) > 1e-12) ? ((double)scale_mult / wsum) : 0.0;
        for (int k = 0; k < cnt; k++)
            wts[start + (size_t)k] = (float)((double)wts[start + (size_t)k] * inv_w);

        spans[o].x = (int32_t)start;
        spans[o].y = (int32_t)cnt;
        spans[o].z = (int32_t)x0;
        spans[o].w = 0;
    }

    if (w_cnt == 0)
        w_cnt = 1;

    free_gpu_ptr(ctx, d_spans);
    free_gpu_ptr(ctx, d_weights);

    ret = CHECK_CU(cu->cuMemAlloc(d_spans, (size_t)out_dim * sizeof(*spans)));
    if (ret < 0)
        goto done;
    ret = CHECK_CU(cu->cuMemcpyHtoDAsync(*d_spans, spans, (size_t)out_dim * sizeof(*spans), s->hwctx->stream));
    if (ret < 0)
        goto done;

    ret = CHECK_CU(cu->cuMemAlloc(d_weights, w_cnt * sizeof(*wts)));
    if (ret < 0)
        goto done;
    ret = CHECK_CU(cu->cuMemcpyHtoDAsync(*d_weights, wts, w_cnt * sizeof(*wts), s->hwctx->stream));
    if (ret < 0)
        goto done;

done:
    av_free(wts);
    av_free(spans);
    return ret;
}

static av_cold int init(AVFilterContext *ctx)
{
    SiloScaleCUDAContext *s = ctx->priv;

    if (!s->format_str || !strcmp(s->format_str, "same") || !strcmp(s->format_str, "auto")) {
        s->out_fmt = AV_PIX_FMT_NONE;
    } else {
        s->out_fmt = av_get_pix_fmt(s->format_str);
        if (!fmt_in_list(s->out_fmt, supported_out_formats, FF_ARRAY_ELEMS(supported_out_formats))) {
            av_log(ctx, AV_LOG_ERROR,
                   "silo_scale_cuda: unsupported output format '%s' (supported: same, nv12, yuv420p)\n",
                   s->format_str);
            return AVERROR(EINVAL);
        }
    }
    return 0;
}

static av_cold void uninit(AVFilterContext *ctx)
{
    SiloScaleCUDAContext *s = ctx->priv;

    if (s->hwctx) {
        CudaFunctions *cu = s->hwctx->internal->cuda_dl;
        CUcontext dummy;
        if (CHECK_CU(cu->cuCtxPushCurrent(s->hwctx->cuda_ctx)) >= 0) {
            free_gpu_buffers(ctx);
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
    SiloScaleCUDAContext *s = ctx->priv;
    AVHWFramesContext *in_frames_ctx;
    AVHWFramesContext *out_frames_ctx;
    CudaFunctions *cu;
    CUcontext dummy;
    int ret;

    extern const unsigned char ff_silo_scale_ptx_data[];
    extern const unsigned int  ff_silo_scale_ptx_len;

    if (!inl->hw_frames_ctx) {
        av_log(ctx, AV_LOG_ERROR, "silo_scale_cuda requires a CUDA hardware frames context\n");
        return AVERROR(EINVAL);
    }

    in_frames_ctx = (AVHWFramesContext *)inl->hw_frames_ctx->data;
    s->in_fmt = in_frames_ctx->sw_format;
    if (!fmt_in_list(s->in_fmt, supported_in_formats, FF_ARRAY_ELEMS(supported_in_formats))) {
        av_log(ctx, AV_LOG_ERROR, "silo_scale_cuda: unsupported input sw format %s\n",
               av_get_pix_fmt_name(s->in_fmt));
        return AVERROR(ENOSYS);
    }

    if (s->out_fmt == AV_PIX_FMT_NONE) {
        if (s->in_fmt == AV_PIX_FMT_YUV420P)
            s->out_fmt = AV_PIX_FMT_YUV420P;
        else
            s->out_fmt = AV_PIX_FMT_NV12;
    }

    s->in_w  = inlink->w;
    s->in_h  = inlink->h;
    s->in_cw = (s->in_w + 1) >> 1;
    s->in_ch = (s->in_h + 1) >> 1;

    ret = silo_ff_resolve_scale_dims(s->in_w, s->in_h, s->opt_w, s->opt_h, &s->out_w, &s->out_h);
    if (ret < 0) {
        av_log(ctx, AV_LOG_ERROR, "silo_scale_cuda: invalid target dims w=%d h=%d for %dx%d\n",
               s->opt_w, s->opt_h, s->in_w, s->in_h);
        return ret;
    }
    s->out_cw = s->out_w >> 1;
    s->out_ch = s->out_h >> 1;
    s->is_scaled = (s->out_w != s->in_w || s->out_h != s->in_h);

    /* If format=same and 1:1 and input is already 8-bit NV12/YUV420P, zero-copy passthrough */
    s->is_passthrough = (s->passthrough && !s->is_scaled && s->in_fmt == s->out_fmt);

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

    s->in_fmt_id  = pixfmt_to_id(s->in_fmt);
    s->out_fmt_id = pixfmt_to_id(s->out_fmt);

    int in_high_depth = (s->in_fmt == AV_PIX_FMT_P010 || s->in_fmt == AV_PIX_FMT_P016);
    s->effective_dither = (s->dither >= 0) ? s->dither : (in_high_depth ? 1 : 0);
    if (s->in_fmt == AV_PIX_FMT_P010)
        s->in_scale_factor = 0.25f;
    else if (s->in_fmt == AV_PIX_FMT_P016)
        s->in_scale_factor = 1.0f / 256.0f;
    else
        s->in_scale_factor = 1.0f;

    av_buffer_unref(&s->frames_ctx);
    if (s->is_passthrough) {
        s->frames_ctx = av_buffer_ref(inl->hw_frames_ctx);
        if (!s->frames_ctx)
            return AVERROR(ENOMEM);
        av_buffer_unref(&outl->hw_frames_ctx);
        outl->hw_frames_ctx = av_buffer_ref(s->frames_ctx);
        if (!outl->hw_frames_ctx)
            return AVERROR(ENOMEM);
        return 0;
    }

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

    ret = CHECK_CU(cu->cuCtxPushCurrent(s->hwctx->cuda_ctx));
    if (ret < 0)
        return ret;

    if (!s->cu_module) {
        ret = ff_cuda_load_module(ctx, s->hwctx, &s->cu_module,
                                  ff_silo_scale_ptx_data, ff_silo_scale_ptx_len);
        if (ret < 0)
            goto fail_pop;
    }

    ret = CHECK_CU(cu->cuModuleGetFunction(&s->cu_func_sep_h, s->cu_module, "silo_scale_sep_h_combined"));
    if (ret < 0) goto fail_pop;
    ret = CHECK_CU(cu->cuModuleGetFunction(&s->cu_func_sep_v, s->cu_module, "silo_scale_sep_v_combined"));
    if (ret < 0) goto fail_pop;
    ret = CHECK_CU(cu->cuModuleGetFunction(&s->cu_func_1to1_p010, s->cu_module, "silo_scale_1to1_p010_nv12_4x2"));
    if (ret < 0) goto fail_pop;
    ret = CHECK_CU(cu->cuModuleGetFunction(&s->cu_func_1to1_generic, s->cu_module, "silo_scale_1to1_generic_2x2"));
    if (ret < 0) goto fail_pop;
    ret = CHECK_CU(cu->cuModuleGetFunction(&s->cu_func_bilinear, s->cu_module, "silo_scale_bilinear_2x2"));
    if (ret < 0) goto fail_pop;

    free_gpu_buffers(ctx);

    if (s->is_scaled && (s->algo != SILO_SCALE_BILINEAR || s->out_w < s->in_w || s->out_h < s->in_h)) {
        size_t hy_bytes  = (size_t)s->out_w  * (size_t)s->in_h  * sizeof(uint16_t);
        size_t huv_bytes = (size_t)s->out_cw * (size_t)s->in_ch * 2 * sizeof(uint16_t);
        ret = CHECK_CU(cu->cuMemAlloc(&s->d_hy, hy_bytes));
        if (ret < 0) goto fail_pop;
        ret = CHECK_CU(cu->cuMemAlloc(&s->d_huv, huv_bytes));
        if (ret < 0) goto fail_pop;
        s->tables_valid = 0;
    }

    CHECK_CU(cu->cuCtxPopCurrent(&dummy));
    return 0;

fail_pop:
    free_gpu_buffers(ctx);
    CHECK_CU(cu->cuCtxPopCurrent(&dummy));
    return ret;
}

static int filter_frame(AVFilterLink *inlink, AVFrame *in)
{
    AVFilterContext *ctx = inlink->dst;
    AVFilterLink *outlink = ctx->outputs[0];
    SiloScaleCUDAContext *s = ctx->priv;
    CudaFunctions *cu;
    CUcontext dummy;
    AVFrame *out = NULL;
    int pushed = 0;
    int ret;

    if (s->is_passthrough)
        return ff_filter_frame(outlink, in);

    out = ff_get_video_buffer(outlink, s->out_w, s->out_h);
    if (!out) {
        av_frame_free(&in);
        return AVERROR(ENOMEM);
    }

    ret = av_frame_copy_props(out, in);
    if (ret < 0)
        goto fail;

    /* Compute active source rect (handles both 16px-padded NVDEC surfaces and AVFrame crop_*).
     * Luma uses the exact (even or odd) crop_left/crop_top origin so excluded
     * border pixels are never sampled; 4:2:0 chroma uses the enclosing chroma
     * span with a +0.5 chroma-pixel phase shift for odd crop origins. */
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
    int crop_x_odd = crop_x & 1;
    int crop_y_odd = crop_y & 1;
    int has_crop = (crop_x != 0 || crop_y != 0 || src_w != in->width || src_h != in->height);

    int frame_scaled = (s->is_scaled || has_crop);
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

    cu = s->hwctx->internal->cuda_dl;
    ret = CHECK_CU(cu->cuCtxPushCurrent(s->hwctx->cuda_ctx));
    if (ret < 0)
        goto fail;
    pushed = 1;

    int sy_st = in->linesize[0], su_st = in->linesize[1], sv_st = in->linesize[2];
    int dy_st = out->linesize[0], du_st = out->linesize[1], dv_st = out->linesize[2];
    int y_elem_bytes  = (s->in_fmt == AV_PIX_FMT_P010 || s->in_fmt == AV_PIX_FMT_P016) ? 2 : 1;
    int uv_elem_bytes = (s->in_fmt == AV_PIX_FMT_P010 || s->in_fmt == AV_PIX_FMT_P016) ? 4 :
                        (s->in_fmt == AV_PIX_FMT_NV12 ? 2 : 1);
    CUdeviceptr src_y = (CUdeviceptr)in->data[0] + (size_t)crop_y * (size_t)sy_st + (size_t)crop_x * (size_t)y_elem_bytes;
    CUdeviceptr src_u = (CUdeviceptr)in->data[1] + (size_t)(crop_y >> 1) * (size_t)su_st + (size_t)(crop_x >> 1) * (size_t)uv_elem_bytes;
    CUdeviceptr src_v = in->data[2]
        ? ((CUdeviceptr)in->data[2] + (size_t)(crop_y >> 1) * (size_t)sv_st + (size_t)(crop_x >> 1))
        : 0;
    CUdeviceptr dst_y = (CUdeviceptr)out->data[0];
    CUdeviceptr dst_u = (CUdeviceptr)out->data[1];
    CUdeviceptr dst_v = (CUdeviceptr)out->data[2];

    int is_downscale = (src_w > s->out_w || src_h > s->out_h);
    int need_sep = frame_scaled && (s->algo != SILO_SCALE_BILINEAR || is_downscale);
    if (need_sep && (!s->d_hy || !s->d_huv)) {
        size_t hy_bytes  = (size_t)s->out_w  * (size_t)s->in_h  * sizeof(uint16_t);
        size_t huv_bytes = (size_t)s->out_cw * (size_t)s->in_ch * 2 * sizeof(uint16_t);
        if (!s->d_hy) {
            ret = CHECK_CU(cu->cuMemAlloc(&s->d_hy, hy_bytes));
            if (ret < 0) goto fail;
        }
        if (!s->d_huv) {
            ret = CHECK_CU(cu->cuMemAlloc(&s->d_huv, huv_bytes));
            if (ret < 0) goto fail;
        }
        s->tables_valid = 0;
    }
    if (!frame_scaled) {
        if (s->in_fmt == AV_PIX_FMT_P010 && s->out_fmt == AV_PIX_FMT_NV12) {
            int w = s->out_w, h = s->out_h, dith = s->effective_dither;
            void *args[] = {
                &src_y, &src_u, &dst_y, &dst_u,
                &sy_st, &su_st, &dy_st, &du_st,
                &w, &h, &dith
            };
            int gx = DIV_UP(DIV_UP(w, 4), 32);
            int gy = DIV_UP(DIV_UP(h, 2), 8);
            ret = CHECK_CU(cu->cuLaunchKernel(s->cu_func_1to1_p010, gx, gy, 1, 32, 8, 1,
                                              0, s->hwctx->stream, args, NULL));
        } else {
            int w = s->out_w, h = s->out_h;
            int ifid = s->in_fmt_id, ofid = s->out_fmt_id, dith = s->effective_dither;
            void *args[] = {
                &src_y, &src_u, &src_v, &dst_y, &dst_u, &dst_v,
                &sy_st, &su_st, &sv_st, &dy_st, &du_st, &dv_st,
                &w, &h, &ifid, &ofid, &dith
            };
            int gx = DIV_UP(DIV_UP(w, 2), 32);
            int gy = DIV_UP(DIV_UP(h, 2), 8);
            ret = CHECK_CU(cu->cuLaunchKernel(s->cu_func_1to1_generic, gx, gy, 1, 32, 8, 1,
                                              0, s->hwctx->stream, args, NULL));
        }
    } else if (!need_sep) {
        double scale_x = (double)src_w / (double)s->out_w;
        double scale_y = (double)src_h / (double)s->out_h;
        double csx, csy;
        silo_scale_chroma_shifts_420(in->chroma_location, scale_x, scale_y, &csx, &csy);
        csx += 0.5 * (double)crop_x_odd;
        csy += 0.5 * (double)crop_y_odd;
        float fcsx = (float)csx, fcsy = (float)csy;
        int iw = src_w, ih = src_h, icw = src_cw, ich = src_ch, ow = s->out_w, oh = s->out_h;
        int ifid = s->in_fmt_id, ofid = s->out_fmt_id, dith = s->effective_dither;
        void *args[] = {
            &src_y, &src_u, &src_v, &dst_y, &dst_u, &dst_v,
            &sy_st, &su_st, &sv_st, &dy_st, &du_st, &dv_st,
            &iw, &ih, &icw, &ich, &ow, &oh, &ifid, &ofid, &dith, &fcsx, &fcsy
        };
        int gx = DIV_UP(DIV_UP(ow, 2), 32);
        int gy = DIV_UP(DIV_UP(oh, 2), 8);
        ret = CHECK_CU(cu->cuLaunchKernel(s->cu_func_bilinear, gx, gy, 1, 32, 8, 1,
                                          0, s->hwctx->stream, args, NULL));
    } else {
        enum AVChromaLocation loc = in->chroma_location;
        if (loc == AVCHROMA_LOC_UNSPECIFIED)
            loc = AVCHROMA_LOC_LEFT;
        if (!s->tables_valid || s->cur_chroma_loc != loc ||
            s->cur_src_w != src_w || s->cur_src_h != src_h ||
            s->cur_src_cw != src_cw || s->cur_src_ch != src_ch ||
            s->cur_crop_x_odd != crop_x_odd || s->cur_crop_y_odd != crop_y_odd) {
            s->tables_valid = 0;
            double scale_x = (double)src_w / (double)s->out_w;
            double scale_y = (double)src_h / (double)s->out_h;
            double csx, csy;
            silo_scale_chroma_shifts_420(loc, scale_x, scale_y, &csx, &csy);
            csx += 0.5 * (double)crop_x_odd;
            csy += 0.5 * (double)crop_y_odd;
            ret = upload_tap_table_cuda(ctx, src_w, s->out_w, scale_x, (enum SiloScaleAlgo)s->algo,
                                        0.0, s->in_scale_factor, &s->d_hy_spans, &s->d_hy_weights);
            if (ret < 0) goto fail;
            ret = upload_tap_table_cuda(ctx, src_h, s->out_h, scale_y, (enum SiloScaleAlgo)s->algo,
                                        0.0, 1.0f, &s->d_vy_spans, &s->d_vy_weights);
            if (ret < 0) goto fail;
            ret = upload_tap_table_cuda(ctx, src_cw, s->out_cw, scale_x, (enum SiloScaleAlgo)s->algo,
                                        csx, s->in_scale_factor, &s->d_huv_spans, &s->d_huv_weights);
            if (ret < 0) goto fail;
            ret = upload_tap_table_cuda(ctx, src_ch, s->out_ch, scale_y, (enum SiloScaleAlgo)s->algo,
                                        csy, 1.0f, &s->d_vuv_spans, &s->d_vuv_weights);
            if (ret < 0) goto fail;
            s->cur_src_w      = src_w;
            s->cur_src_h      = src_h;
            s->cur_src_cw     = src_cw;
            s->cur_src_ch     = src_ch;
            s->cur_crop_x_odd = crop_x_odd;
            s->cur_crop_y_odd = crop_y_odd;
            s->cur_chroma_loc = loc;
            s->tables_valid   = 1;
        }

        int iw = src_w, ih = src_h, ow = s->out_w, oh = s->out_h;
        int icw = src_cw, ich = src_ch, ocw = s->out_cw, och = s->out_ch;
        int ifid = s->in_fmt_id, ofid = s->out_fmt_id, dith = s->effective_dither;

        /* Pass 1: Combined H-pass (z=0 Luma, z=1 Chroma) */
        {
            void *args[] = {
                &src_y, &src_u, &src_v,
                &sy_st, &su_st, &sv_st,
                &s->d_hy, &s->d_huv,
                &s->d_hy_spans, &s->d_hy_weights,
                &s->d_huv_spans, &s->d_huv_weights,
                &iw, &ih, &ow, &icw, &ich, &ocw, &ifid
            };
            int gx = DIV_UP(ow, 32);
            int gy = DIV_UP(DIV_UP(ih, 4), 8);
            ret = CHECK_CU(cu->cuLaunchKernel(s->cu_func_sep_h, gx, gy, 2, 32, 8, 1,
                                              0, s->hwctx->stream, args, NULL));
            if (ret < 0) goto fail;
        }

        /* Pass 2: Combined V-pass (z=0 Luma 4-col/thread, z=1 Chroma 2-pair/thread) */
        {
            void *args[] = {
                &s->d_hy, &s->d_huv,
                &dst_y, &dst_u, &dst_v,
                &dy_st, &du_st, &dv_st,
                &s->d_vy_spans, &s->d_vy_weights,
                &s->d_vuv_spans, &s->d_vuv_weights,
                &ih, &ow, &oh, &ich, &ocw, &och,
                &ofid, &dith
            };
            int gx = DIV_UP(FFMAX(DIV_UP(ow, 4), DIV_UP(ocw, 2)), 32);
            int gy = DIV_UP(oh, 8);
            ret = CHECK_CU(cu->cuLaunchKernel(s->cu_func_sep_v, gx, gy, 2, 32, 8, 1,
                                              0, s->hwctx->stream, args, NULL));
            if (ret < 0) goto fail;
        }
    }

    if (ret < 0)
        goto fail;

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

#define OFFSET(x) offsetof(SiloScaleCUDAContext, x)
static const AVOption silo_scale_cuda_options[] = {
    { "w", "Output width (0=same, -2=preserve aspect even)", OFFSET(opt_w), AV_OPT_TYPE_INT, { .i64 = 0 }, -2, 16384, SILO_SCALE_OPT_FLAGS },
    { "h", "Output height (0=same, -2=preserve aspect even)", OFFSET(opt_h), AV_OPT_TYPE_INT, { .i64 = 0 }, -2, 16384, SILO_SCALE_OPT_FLAGS },
    SILO_SCALE_ALGO_OPTIONS(SiloScaleCUDAContext, algo),
    { "format", "Output pixel format (same, nv12, yuv420p)", OFFSET(format_str), AV_OPT_TYPE_STRING, { .str = "same" }, 0, 0, SILO_SCALE_OPT_FLAGS },
    { "dither", "Apply 8x8 ordered Bayer dithering (-1=auto, 0=off, 1=on)", OFFSET(dither), AV_OPT_TYPE_INT, { .i64 = -1 }, -1, 1, SILO_SCALE_OPT_FLAGS },
    { "passthrough", "Zero-copy passthrough when 1:1 and format matches", OFFSET(passthrough), AV_OPT_TYPE_BOOL, { .i64 = 1 }, 0, 1, SILO_SCALE_OPT_FLAGS },
    { NULL }
};

AVFILTER_DEFINE_CLASS(silo_scale_cuda);

static const AVFilterPad silo_scale_cuda_inputs[] = {
    {
        .name         = "default",
        .type         = AVMEDIA_TYPE_VIDEO,
        .filter_frame = filter_frame,
    },
};

static const AVFilterPad silo_scale_cuda_outputs[] = {
    {
        .name         = "default",
        .type         = AVMEDIA_TYPE_VIDEO,
        .config_props = config_props,
    },
};

const FFFilter ff_vf_silo_scale_cuda = {
    .p.name        = "silo_scale_cuda",
    .p.description = NULL_IF_CONFIG_SMALL("Silo GPU-accelerated anti-aliased SDR scaler (CUDA)"),
    .init          = init,
    .uninit        = uninit,
    .priv_size     = sizeof(SiloScaleCUDAContext),
    .p.priv_class  = &silo_scale_cuda_class,
    FILTER_INPUTS(silo_scale_cuda_inputs),
    FILTER_OUTPUTS(silo_scale_cuda_outputs),
    FILTER_SINGLE_PIXFMT(AV_PIX_FMT_CUDA),
    .flags_internal = FF_FILTER_FLAG_HWFRAME_AWARE,
};
