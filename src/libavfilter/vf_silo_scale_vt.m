/*
 * Silo zero-copy VideoToolbox (IOSurface) Apple Silicon Metal SDR scaler.
 *
 * Separable 2-pass polyphase Metal compute resampling (Lanczos3 / Lanczos2 /
 * Spline36 / Catmull-Rom / Mitchell-Netravali / Bicubic / Bilinear) directly
 * on VideoToolbox CVPixelBuffer NV12/P010 IOSurfaces via CVMetalTextureCache,
 * with synchronous completion verification and 8x8 Bayer ordered dithering for
 * 10-bit -> 8-bit SDR downconversion.
 *
 * Copyright (c) 2026 Silo Contributors
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#include <CoreVideo/CoreVideo.h>
#include <Metal/Metal.h>

#include "libavutil/avassert.h"
#include "libavutil/hwcontext.h"
#include "libavutil/hwcontext_videotoolbox.h"
#include "libavutil/mathematics.h"
#include "libavutil/mem.h"
#include "libavutil/objc.h"
#include "libavutil/opt.h"
#include "libavutil/pixdesc.h"
#include "libavutil/rational.h"

#include "avfilter.h"
#include "filters.h"
#include "formats.h"
#include "scale_eval.h"
#include "video.h"

enum SiloScaleKernel {
    SILO_KERNEL_LANCZOS3 = 0,
    SILO_KERNEL_LANCZOS2,
    SILO_KERNEL_SPLINE36,
    SILO_KERNEL_CATROM,
    SILO_KERNEL_MITCHELL,
    SILO_KERNEL_BICUBIC,
    SILO_KERNEL_BILINEAR,
    SILO_KERNEL_COUNT,
};

typedef struct SiloAxisRow {
    int32_t  start;
    uint32_t count;
    int32_t  near0;
    int32_t  near1;
} SiloAxisRow;

typedef struct SiloScalePassParams {
    uint32_t out_w;
    uint32_t out_h;
    uint32_t stride;
    float    antiring;
    float    dither_scale;
    float    out_scale;
    uint32_t is_p010_out;
    uint32_t src_y_off;
} SiloScalePassParams;

typedef struct SiloCopyParams {
    uint32_t w;
    uint32_t h;
    float    scale;
    float    dither_scale;
    uint32_t is_p010_out;
} SiloCopyParams;

typedef struct SiloAxisTable {
    id<MTLBuffer> rows_buf;
    id<MTLBuffer> weights_buf;
    uint32_t      stride;
} SiloAxisTable;

extern char ff_vf_silo_scale_vt_metallib_data[];
extern unsigned int ff_vf_silo_scale_vt_metallib_len;

typedef struct SiloScaleVTContext {
    const AVClass *class;

    /* AVOptions */
    char *w_expr;
    char *h_expr;
    enum AVPixelFormat out_format;
    int kernel;
    int c_kernel;
    int dither;       /* -1 = auto (on for P010->NV12), 0 = off, 1 = on */
    double antiring;  /* 0.0 .. 1.0 */

    /* Resolved dimensions & formats */
    int in_w, in_h;
    int out_w, out_h;
    enum AVPixelFormat in_sw_fmt;
    enum AVPixelFormat out_sw_fmt;
    enum AVChromaLocation chroma_loc;
    int cur_crop_x, cur_crop_y;
    int cur_src_w, cur_src_h;
    int cur_src_cw, cur_src_ch;
    int tables_valid;

    /* Metal & CoreVideo state */
    int metal_initialized;
    id<MTLDevice>               mtl_device;
    id<MTLLibrary>              mtl_library;
    id<MTLCommandQueue>         mtl_queue;
    id<MTLComputePipelineState> pso_h_y;
    id<MTLComputePipelineState> pso_v_y;
    id<MTLComputePipelineState> pso_h_uv;
    id<MTLComputePipelineState> pso_v_uv;
    id<MTLComputePipelineState> pso_copy_1to1;
    CVMetalTextureCacheRef      texture_cache;
    CFDictionaryRef             rw_tex_attrs;

    /* Precomputed 1D polyphase tables */
    SiloAxisTable y_h;
    SiloAxisTable y_v;
    SiloAxisTable uv_h;
    SiloAxisTable uv_v;

    /* Intermediate Metal textures for 2-pass separable scaling */
    id<MTLTexture> tmp_y;
    id<MTLTexture> tmp_uv;
} SiloScaleVTContext;

static int sw_format_is_supported(enum AVPixelFormat fmt)
{
    return fmt == AV_PIX_FMT_NV12 || fmt == AV_PIX_FMT_P010;
}

static double kernel_radius(int k)
{
    switch (k) {
    case SILO_KERNEL_LANCZOS3: return 3.0;
    case SILO_KERNEL_SPLINE36: return 3.0;
    case SILO_KERNEL_LANCZOS2: return 2.0;
    case SILO_KERNEL_CATROM:   return 2.0;
    case SILO_KERNEL_MITCHELL: return 2.0;
    case SILO_KERNEL_BICUBIC:  return 2.0;
    case SILO_KERNEL_BILINEAR: return 1.0;
    default:                   return 3.0;
    }
}

static double eval_sinc(double x)
{
    if (fabs(x) < 1e-8)
        return 1.0;
    double px = M_PI * x;
    return sin(px) / px;
}

static double eval_cubic(double x, double b, double c)
{
    x = fabs(x);
    if (x < 1.0) {
        return ((12.0 - 9.0 * b - 6.0 * c) * x * x * x +
                (-18.0 + 12.0 * b + 6.0 * c) * x * x +
                (6.0 - 2.0 * b)) / 6.0;
    } else if (x < 2.0) {
        return ((-b - 6.0 * c) * x * x * x +
                (6.0 * b + 30.0 * c) * x * x +
                (-12.0 * b - 48.0 * c) * x +
                (8.0 * b + 24.0 * c)) / 6.0;
    }
    return 0.0;
}

static double eval_kernel(int k, double x)
{
    x = fabs(x);
    switch (k) {
    case SILO_KERNEL_LANCZOS3:
        if (x >= 3.0) return 0.0;
        return eval_sinc(x) * eval_sinc(x / 3.0);
    case SILO_KERNEL_LANCZOS2:
        if (x >= 2.0) return 0.0;
        return eval_sinc(x) * eval_sinc(x / 2.0);
    case SILO_KERNEL_SPLINE36:
        if (x < 1.0) {
            return ((13.0 / 11.0 * x - 453.0 / 209.0) * x - 3.0 / 209.0) * x + 1.0;
        } else if (x < 2.0) {
            double t = x - 1.0;
            return ((-6.0 / 11.0 * t + 270.0 / 209.0) * t - 156.0 / 209.0) * t;
        } else if (x < 3.0) {
            double t = x - 2.0;
            return ((1.0 / 11.0 * t - 45.0 / 209.0) * t + 26.0 / 209.0) * t;
        }
        return 0.0;
    case SILO_KERNEL_CATROM:
        return eval_cubic(x, 0.0, 0.5);
    case SILO_KERNEL_MITCHELL:
        return eval_cubic(x, 1.0 / 3.0, 1.0 / 3.0);
    case SILO_KERNEL_BICUBIC:
        return eval_cubic(x, 0.0, 0.6);
    case SILO_KERNEL_BILINEAR:
        return (x < 1.0) ? (1.0 - x) : 0.0;
    default:
        return 0.0;
    }
}

static void release_axis_table(SiloAxisTable *t)
{
    ff_objc_release(&t->rows_buf);
    ff_objc_release(&t->weights_buf);
    t->stride = 0;
}

static int build_axis_table(AVFilterContext *avctx,
                            id<MTLDevice> dev,
                            int in_dim,
                            int out_dim,
                            double ratio,
                            int src_origin,
                            int kernel_id,
                            double shift_in,
                            double shift_out,
                            double bit_scale,
                            SiloAxisTable *tbl)
{
    double filter_scale = (ratio > 1.0) ? ratio : 1.0;
    double rad = kernel_radius(kernel_id);
    double support = rad * filter_scale;
    uint32_t max_taps = (uint32_t)ceil(2.0 * support) + 4;
    uint32_t stride = (max_taps + 3u) & ~3u;

    SiloAxisRow *rows = av_calloc(out_dim, sizeof(SiloAxisRow));
    float *weights = av_calloc((size_t)out_dim * stride, sizeof(float));
    double *tmp_w = av_malloc_array(in_dim, sizeof(double));
    if (!rows || !weights || !tmp_w) {
        av_free(rows);
        av_free(weights);
        av_free(tmp_w);
        return AVERROR(ENOMEM);
    }

    for (int o = 0; o < out_dim; o++) {
        double center = ((double)o + 0.5 + shift_out) * ratio - 0.5 - shift_in;
        int j_first = (int)floor(center - support);
        int j_last  = (int)ceil(center + support);

        int c_first = av_clip(j_first, 0, in_dim - 1);
        int c_last  = av_clip(j_last,  0, in_dim - 1);
        int span    = c_last - c_first + 1;

        for (int k = 0; k < span; k++)
            tmp_w[k] = 0.0;

        for (int j = j_first; j <= j_last; j++) {
            double d = ((double)j - center) / filter_scale;
            double w = eval_kernel(kernel_id, d);
            int idx = av_clip(j, 0, in_dim - 1);
            tmp_w[idx - c_first] += w;
        }

        double sum = 0.0;
        for (int k = 0; k < span; k++)
            sum += tmp_w[k];

        if (fabs(sum) < 1e-12) {
            int nearest = av_clip((int)llround(center), 0, in_dim - 1);
            c_first = nearest;
            span = 1;
            tmp_w[0] = 1.0;
            sum = 1.0;
        }

        double inv_sum = bit_scale / sum;
        for (int k = 0; k < span; k++)
            tmp_w[k] *= inv_sum;

        /* Trim exact zero tails to keep GPU inner loop minimal */
        int trim_l = 0;
        while (trim_l < span - 1 && fabs(tmp_w[trim_l]) < 1e-7)
            trim_l++;
        int trim_r = span - 1;
        while (trim_r > trim_l && fabs(tmp_w[trim_r]) < 1e-7)
            trim_r--;

        int final_count = trim_r - trim_l + 1;
        if ((uint32_t)final_count > stride)
            final_count = (int)stride;

        rows[o].start = src_origin + c_first + trim_l;
        rows[o].count = (uint32_t)final_count;
        rows[o].near0 = src_origin + av_clip((int)floor(center), 0, in_dim - 1);
        rows[o].near1 = src_origin + av_clip((int)floor(center) + 1, 0, in_dim - 1);

        float *dst_w = weights + (size_t)o * stride;
        for (int k = 0; k < final_count; k++)
            dst_w[k] = (float)tmp_w[trim_l + k];
    }

    release_axis_table(tbl);
    tbl->rows_buf = [dev newBufferWithBytes:rows
                                     length:(NSUInteger)out_dim * sizeof(SiloAxisRow)
                                    options:MTLResourceStorageModeShared];
    tbl->weights_buf = [dev newBufferWithBytes:weights
                                        length:(NSUInteger)out_dim * stride * sizeof(float)
                                       options:MTLResourceStorageModeShared];
    tbl->stride = stride;

    av_free(rows);
    av_free(weights);
    av_free(tmp_w);

    if (!tbl->rows_buf || !tbl->weights_buf) {
        release_axis_table(tbl);
        av_log(avctx, AV_LOG_ERROR, "Failed to allocate Metal scale table buffers\n");
        return AVERROR(ENOMEM);
    }
    return 0;
}

static void chroma_shifts_for_loc(enum AVChromaLocation loc, double *sx, double *sy)
{
    switch (loc) {
    case AVCHROMA_LOC_TOPLEFT:
        *sx = -0.25;
        *sy = -0.25;
        break;
    case AVCHROMA_LOC_TOP:
        *sx = 0.0;
        *sy = -0.25;
        break;
    case AVCHROMA_LOC_BOTTOMLEFT:
        *sx = -0.25;
        *sy = 0.25;
        break;
    case AVCHROMA_LOC_BOTTOM:
        *sx = 0.0;
        *sy = 0.25;
        break;
    case AVCHROMA_LOC_CENTER:
        *sx = 0.0;
        *sy = 0.0;
        break;
    case AVCHROMA_LOC_LEFT:
    default:
        *sx = -0.25;
        *sy = 0.0;
        break;
    }
}

static int ensure_scale_tables(AVFilterContext *avctx,
                               enum AVChromaLocation loc,
                               int crop_x, int crop_y,
                               int src_w, int src_h,
                               int src_cw, int src_ch)
{
    SiloScaleVTContext *ctx = avctx->priv;
    if (ctx->tables_valid && ctx->chroma_loc == loc &&
        ctx->cur_crop_x == crop_x && ctx->cur_crop_y == crop_y &&
        ctx->cur_src_w == src_w && ctx->cur_src_h == src_h &&
        ctx->cur_src_cw == src_cw && ctx->cur_src_ch == src_ch) {
        return 0;
    }

    int ck = (ctx->c_kernel >= 0) ? ctx->c_kernel : ctx->kernel;
    double sx = 0.0, sy = 0.0;
    /* Legal-code-preserving P010<->NV12 ratio: R16Unorm reads (v10 << 6) / 65535;
     * mapping v8 = v10 / 4 requires (v10 << 6) / (4 * 64 * 255) = (v10 << 6) / 65280. */
    double in_bit_scale  = (ctx->in_sw_fmt  == AV_PIX_FMT_P010) ? (65535.0 / 65280.0) : 1.0;
    double out_bit_scale = (ctx->out_sw_fmt == AV_PIX_FMT_P010) ? (65280.0 / 65535.0) : 1.0;
    double scale_x = (double)src_w / (double)ctx->out_w;
    double scale_y = (double)src_h / (double)ctx->out_h;
    int crop_cx = crop_x >> 1;
    int crop_x_odd = crop_x & 1;
    int crop_y_odd = crop_y & 1;
    int ret;

    ctx->tables_valid = 0;
    chroma_shifts_for_loc(loc, &sx, &sy);

    ret = build_axis_table(avctx, ctx->mtl_device,
                           src_w, ctx->out_w, scale_x, crop_x,
                           ctx->kernel, 0.0, 0.0, in_bit_scale, &ctx->y_h);
    if (ret < 0)
        return ret;

    ret = build_axis_table(avctx, ctx->mtl_device,
                           src_h, ctx->out_h, scale_y, 0,
                           ctx->kernel, 0.0, 0.0, out_bit_scale, &ctx->y_v);
    if (ret < 0)
        return ret;

    /* Odd luma crop origins lie +0.5 chroma pixels inside the enclosing
     * chroma plane; subtracting 0.5 from shift_in adds +0.5 to center. */
    ret = build_axis_table(avctx, ctx->mtl_device,
                           src_cw, ctx->out_w >> 1, scale_x, crop_cx,
                           ck, sx - 0.5 * (double)crop_x_odd, sx, in_bit_scale, &ctx->uv_h);
    if (ret < 0)
        return ret;

    ret = build_axis_table(avctx, ctx->mtl_device,
                           src_ch, ctx->out_h >> 1, scale_y, 0,
                           ck, sy - 0.5 * (double)crop_y_odd, sy, out_bit_scale, &ctx->uv_v);
    if (ret < 0)
        return ret;

    ctx->chroma_loc   = loc;
    ctx->cur_crop_x   = crop_x;
    ctx->cur_crop_y   = crop_y;
    ctx->cur_src_w    = src_w;
    ctx->cur_src_h    = src_h;
    ctx->cur_src_cw   = src_cw;
    ctx->cur_src_ch   = src_ch;
    ctx->tables_valid = 1;
    return 0;
}

static id<MTLComputePipelineState> build_pso(AVFilterContext *avctx,
                                             id<MTLDevice> dev,
                                             id<MTLLibrary> lib,
                                             NSString *name)
{
    NSError *ns_err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        av_log(avctx, AV_LOG_ERROR, "Missing Metal function %s\n", name.UTF8String);
        return nil;
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&ns_err];
    [fn release];
    if (!pso || ns_err) {
        av_log(avctx, AV_LOG_ERROR, "Failed to build Metal PSO %s: %s\n",
               name.UTF8String, ns_err ? ns_err.description.UTF8String : "unknown");
        if (pso) [pso release];
        return nil;
    }
    return pso;
}

static int init_metal(AVFilterContext *avctx)
{
    SiloScaleVTContext *ctx = avctx->priv;
    NSError *ns_err = nil;
    dispatch_data_t lib_data = nil;
    CVReturn cv_ret;
    int err = 0;

    if (ctx->metal_initialized)
        return 0;

    ctx->mtl_device = MTLCreateSystemDefaultDevice();
    if (!ctx->mtl_device) {
        av_log(avctx, AV_LOG_ERROR, "Failed to create Metal device\n");
        return AVERROR_EXTERNAL;
    }

    lib_data = dispatch_data_create(ff_vf_silo_scale_vt_metallib_data,
                                    ff_vf_silo_scale_vt_metallib_len,
                                    nil, nil);
    ctx->mtl_library = [ctx->mtl_device newLibraryWithData:lib_data error:&ns_err];
    dispatch_release(lib_data);
    lib_data = nil;
    if (!ctx->mtl_library || ns_err) {
        av_log(avctx, AV_LOG_ERROR, "Failed to load silo_scale_vt Metal library: %s\n",
               ns_err ? ns_err.description.UTF8String : "unknown");
        return AVERROR_EXTERNAL;
    }

    ctx->mtl_queue = [ctx->mtl_device newCommandQueue];
    if (!ctx->mtl_queue) {
        av_log(avctx, AV_LOG_ERROR, "Failed to create Metal command queue\n");
        return AVERROR_EXTERNAL;
    }

    cv_ret = CVMetalTextureCacheCreate(NULL, NULL, ctx->mtl_device, NULL, &ctx->texture_cache);
    if (cv_ret != kCVReturnSuccess) {
        av_log(avctx, AV_LOG_ERROR, "Failed to create CVMetalTextureCache: %d\n", cv_ret);
        return AVERROR_EXTERNAL;
    }

    {
        NSUInteger usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        CFNumberRef num = CFNumberCreate(NULL, kCFNumberNSIntegerType, &usage);
        const void *keys[1] = { kCVMetalTextureUsage };
        const void *vals[1] = { num };
        ctx->rw_tex_attrs = CFDictionaryCreate(NULL, keys, vals, 1,
                                               &kCFTypeDictionaryKeyCallBacks,
                                               &kCFTypeDictionaryValueCallBacks);
        if (num)
            CFRelease(num);
    }

    ctx->pso_h_y       = build_pso(avctx, ctx->mtl_device, ctx->mtl_library, @"silo_scale_h_y");
    ctx->pso_v_y       = build_pso(avctx, ctx->mtl_device, ctx->mtl_library, @"silo_scale_v_y");
    ctx->pso_h_uv      = build_pso(avctx, ctx->mtl_device, ctx->mtl_library, @"silo_scale_h_uv");
    ctx->pso_v_uv      = build_pso(avctx, ctx->mtl_device, ctx->mtl_library, @"silo_scale_v_uv");
    ctx->pso_copy_1to1 = build_pso(avctx, ctx->mtl_device, ctx->mtl_library, @"silo_scale_convert_1to1");
    if (!ctx->pso_h_y || !ctx->pso_v_y || !ctx->pso_h_uv || !ctx->pso_v_uv || !ctx->pso_copy_1to1) {
        err = AVERROR_EXTERNAL;
        return err;
    }

    ctx->metal_initialized = 1;
    return 0;
}

static int ensure_intermediates(AVFilterContext *avctx)
{
    SiloScaleVTContext *ctx = avctx->priv;
    if (ctx->tmp_y && ctx->tmp_uv)
        return 0;

    MTLPixelFormat y_fmt  = (ctx->out_sw_fmt == AV_PIX_FMT_P010) ? MTLPixelFormatR32Float  : MTLPixelFormatR16Float;
    MTLPixelFormat uv_fmt = (ctx->out_sw_fmt == AV_PIX_FMT_P010) ? MTLPixelFormatRG32Float : MTLPixelFormatRG16Float;

    MTLTextureDescriptor *yd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:y_fmt
                                                                                  width:(NSUInteger)ctx->out_w
                                                                                 height:(NSUInteger)ctx->in_h
                                                                              mipmapped:NO];
    yd.storageMode = MTLStorageModePrivate;
    yd.usage       = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;

    MTLTextureDescriptor *uvd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:uv_fmt
                                                                                   width:(NSUInteger)(ctx->out_w >> 1)
                                                                                  height:(NSUInteger)((ctx->in_h + 1) >> 1)
                                                                               mipmapped:NO];
    uvd.storageMode = MTLStorageModePrivate;
    uvd.usage       = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;

    ff_objc_release(&ctx->tmp_y);
    ff_objc_release(&ctx->tmp_uv);
    ctx->tmp_y  = [ctx->mtl_device newTextureWithDescriptor:yd];
    ctx->tmp_uv = [ctx->mtl_device newTextureWithDescriptor:uvd];
    if (!ctx->tmp_y || !ctx->tmp_uv) {
        av_log(avctx, AV_LOG_ERROR, "Failed to allocate intermediate Metal textures\n");
        return AVERROR(ENOMEM);
    }
    return 0;
}

static av_cold int silo_scale_vt_init(AVFilterContext *avctx)
{
    SiloScaleVTContext *ctx = avctx->priv;
    ctx->chroma_loc = AVCHROMA_LOC_LEFT;
    ctx->tables_valid = 0;
    return 0;
}

static av_cold void silo_scale_vt_uninit(AVFilterContext *avctx)
{
    SiloScaleVTContext *ctx = avctx->priv;

    ff_objc_release(&ctx->tmp_y);
    ff_objc_release(&ctx->tmp_uv);

    release_axis_table(&ctx->y_h);
    release_axis_table(&ctx->y_v);
    release_axis_table(&ctx->uv_h);
    release_axis_table(&ctx->uv_v);

    ff_objc_release(&ctx->pso_copy_1to1);
    ff_objc_release(&ctx->pso_v_uv);
    ff_objc_release(&ctx->pso_h_uv);
    ff_objc_release(&ctx->pso_v_y);
    ff_objc_release(&ctx->pso_h_y);
    ff_objc_release(&ctx->mtl_queue);
    ff_objc_release(&ctx->mtl_library);
    ff_objc_release(&ctx->mtl_device);

    if (ctx->texture_cache) {
        CVMetalTextureCacheFlush(ctx->texture_cache, 0);
        CFRelease(ctx->texture_cache);
        ctx->texture_cache = NULL;
    }
    if (ctx->rw_tex_attrs) {
        CFRelease(ctx->rw_tex_attrs);
        ctx->rw_tex_attrs = NULL;
    }
    ctx->metal_initialized = 0;
}

static int silo_scale_vt_config_output(AVFilterLink *outlink)
{
    FilterLink *outl = ff_filter_link(outlink);
    AVFilterContext *avctx = outlink->src;
    AVFilterLink *inlink = avctx->inputs[0];
    FilterLink *inl = ff_filter_link(inlink);
    SiloScaleVTContext *ctx = avctx->priv;
    AVHWFramesContext *in_fc, *out_fc;
    enum AVPixelFormat out_sw;
    int err;

    if (!inl->hw_frames_ctx) {
        av_log(avctx, AV_LOG_ERROR, "Input link lacks VideoToolbox hw_frames_ctx\n");
        return AVERROR(EINVAL);
    }

    in_fc = (AVHWFramesContext *)inl->hw_frames_ctx->data;
    if (!sw_format_is_supported(in_fc->sw_format)) {
        av_log(avctx, AV_LOG_ERROR, "Unsupported input sw_format: %s (expected nv12 or p010le)\n",
               av_get_pix_fmt_name(in_fc->sw_format));
        return AVERROR(ENOSYS);
    }

    out_sw = (ctx->out_format == AV_PIX_FMT_NONE) ? in_fc->sw_format : ctx->out_format;
    if (!sw_format_is_supported(out_sw)) {
        av_log(avctx, AV_LOG_ERROR, "Unsupported output sw_format: %s (expected nv12 or p010le)\n",
               av_get_pix_fmt_name(out_sw));
        return AVERROR(ENOSYS);
    }

    err = ff_scale_eval_dimensions(ctx, ctx->w_expr, ctx->h_expr, inlink, outlink,
                                   &ctx->out_w, &ctx->out_h);
    if (err < 0)
        return err;

    err = ff_scale_adjust_dimensions(inlink, &ctx->out_w, &ctx->out_h,
                                     SCALE_FORCE_OAR_DISABLE, 1, 1.0);
    if (err < 0)
        return err;

    /* Enforce even dimensions for 4:2:0 */
    ctx->out_w = FFMAX(2, ctx->out_w & ~1);
    ctx->out_h = FFMAX(2, ctx->out_h & ~1);
    ctx->in_w  = inlink->w;
    ctx->in_h  = inlink->h;
    ctx->in_sw_fmt  = in_fc->sw_format;
    ctx->out_sw_fmt = out_sw;

    outlink->w = ctx->out_w;
    outlink->h = ctx->out_h;

    if (inlink->sample_aspect_ratio.num > 0 && inlink->sample_aspect_ratio.den > 0) {
        if (ctx->out_w != ctx->in_w || ctx->out_h != ctx->in_h) {
            av_reduce(&outlink->sample_aspect_ratio.num,
                      &outlink->sample_aspect_ratio.den,
                      (int64_t)inlink->sample_aspect_ratio.num * ctx->in_w * ctx->out_h,
                      (int64_t)inlink->sample_aspect_ratio.den * ctx->out_w * ctx->in_h,
                      INT_MAX);
        } else {
            outlink->sample_aspect_ratio = inlink->sample_aspect_ratio;
        }
    }

    /* Zero-cost passthrough if dimensions and format match */
    if (ctx->in_w == ctx->out_w && ctx->in_h == ctx->out_h && ctx->in_sw_fmt == ctx->out_sw_fmt) {
        av_buffer_unref(&outl->hw_frames_ctx);
        outl->hw_frames_ctx = av_buffer_ref(inl->hw_frames_ctx);
        if (!outl->hw_frames_ctx)
            return AVERROR(ENOMEM);
        return 0;
    }

    av_buffer_unref(&outl->hw_frames_ctx);
    outl->hw_frames_ctx = av_hwframe_ctx_alloc(in_fc->device_ref);
    if (!outl->hw_frames_ctx)
        return AVERROR(ENOMEM);

    out_fc            = (AVHWFramesContext *)outl->hw_frames_ctx->data;
    out_fc->format    = AV_PIX_FMT_VIDEOTOOLBOX;
    out_fc->sw_format = out_sw;
    out_fc->width     = ctx->out_w;
    out_fc->height    = ctx->out_h;
    ((AVVTFramesContext *)out_fc->hwctx)->color_range =
        ((AVVTFramesContext *)in_fc->hwctx)->color_range;

    err = ff_filter_init_hw_frames(avctx, outlink, 1);
    if (err < 0)
        return err;

    err = av_hwframe_ctx_init(outl->hw_frames_ctx);
    if (err < 0) {
        av_log(avctx, AV_LOG_ERROR, "Failed to init VideoToolbox output frames context: %s\n",
               av_err2str(err));
        return err;
    }

    @autoreleasepool {
        err = init_metal(avctx);
        if (err < 0)
            return err;

        if (ctx->in_w != ctx->out_w || ctx->in_h != ctx->out_h) {
            err = ensure_scale_tables(avctx, AVCHROMA_LOC_LEFT, 0, 0,
                                      ctx->in_w, ctx->in_h,
                                      (ctx->in_w + 1) >> 1, (ctx->in_h + 1) >> 1);
            if (err < 0)
                return err;

            err = ensure_intermediates(avctx);
            if (err < 0)
                return err;
        }
    }

    return 0;
}

static CVMetalTextureRef wrap_pixbuf_plane(AVFilterContext *avctx,
                                           CVMetalTextureCacheRef cache,
                                           CVPixelBufferRef pixbuf,
                                           int plane,
                                           MTLPixelFormat fmt,
                                           CFDictionaryRef attrs)
{
    CVMetalTextureRef tex = NULL;
    size_t w = CVPixelBufferGetWidthOfPlane(pixbuf, plane);
    size_t h = CVPixelBufferGetHeightOfPlane(pixbuf, plane);
    CVReturn ret = CVMetalTextureCacheCreateTextureFromImage(
        NULL, cache, pixbuf, attrs, fmt, w, h, plane, &tex);
    if (ret != kCVReturnSuccess) {
        av_log(avctx, AV_LOG_ERROR, "CVMetalTextureCacheCreateTextureFromImage failed (plane %d): %d\n",
               plane, ret);
        return NULL;
    }
    return tex;
}

static void copy_color_attachments(CVPixelBufferRef in_pb, CVPixelBufferRef out_pb)
{
    const CFStringRef keys[] = {
        kCVImageBufferYCbCrMatrixKey,
        kCVImageBufferColorPrimariesKey,
        kCVImageBufferTransferFunctionKey,
        kCVImageBufferCGColorSpaceKey,
        kCVImageBufferChromaLocationTopFieldKey,
        kCVImageBufferChromaLocationBottomFieldKey,
    };
    for (size_t i = 0; i < FF_ARRAY_ELEMS(keys); i++) {
        CFTypeRef val = CVBufferCopyAttachment(in_pb, keys[i], NULL);
        if (val) {
            CVBufferSetAttachment(out_pb, keys[i], val, kCVAttachmentMode_ShouldPropagate);
            CFRelease(val);
        }
    }
}

static int silo_scale_vt_filter_frame(AVFilterLink *inlink, AVFrame *input)
{
    AVFilterContext *avctx = inlink->dst;
    AVFilterLink *outlink = avctx->outputs[0];
    SiloScaleVTContext *ctx = avctx->priv;
    AVFrame *output = NULL;
    CVMetalTextureRef in_y_cv = NULL, in_uv_cv = NULL;
    CVMetalTextureRef out_y_cv = NULL, out_uv_cv = NULL;
    int err = 0;

    if (!input->hw_frames_ctx || !input->data[3]) {
        av_frame_free(&input);
        return AVERROR(EINVAL);
    }

    /* Extract active source rectangle from AVFrame crop_* before scaling. */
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
    int in_cw    = (ctx->in_w + 1) >> 1;
    int in_ch    = (ctx->in_h + 1) >> 1;
    int crop_cx  = crop_x >> 1;
    int crop_cy  = crop_y >> 1;
    int end_cx   = FFMIN(in_cw, (crop_x + src_w + 1) >> 1);
    int end_cy   = FFMIN(in_ch, (crop_y + src_h + 1) >> 1);
    int src_cw   = FFMAX(1, end_cx - crop_cx);
    int src_ch   = FFMAX(1, end_cy - crop_cy);
    int has_crop = (crop_x != 0 || crop_y != 0 || src_w != ctx->in_w || src_h != ctx->in_h);
    int needs_scale = (src_w != ctx->out_w || src_h != ctx->out_h || has_crop);

    /* Zero-cost passthrough when uncropped 1:1 and format matches */
    if (!needs_scale && ctx->in_sw_fmt == ctx->out_sw_fmt)
        return ff_filter_frame(outlink, input);

    if (!ctx->metal_initialized) {
        @autoreleasepool {
            err = init_metal(avctx);
        }
        if (err < 0) {
            av_frame_free(&input);
            return err;
        }
    }

    output = ff_get_video_buffer(outlink, outlink->w, outlink->h);
    if (!output) {
        av_frame_free(&input);
        return AVERROR(ENOMEM);
    }

    err = av_frame_copy_props(output, input);
    if (err < 0)
        goto fail;

    output->width  = outlink->w;
    output->height = outlink->h;
    if (needs_scale) {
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
        output->crop_left = output->crop_right = output->crop_top = output->crop_bottom = 0;
        av_frame_side_data_remove_by_props(&output->side_data, &output->nb_side_data,
                                           AV_SIDE_DATA_PROP_SIZE_DEPENDENT);
    } else {
        output->sample_aspect_ratio = outlink->sample_aspect_ratio;
    }

    {
        CVPixelBufferRef in_pb  = (CVPixelBufferRef)input->data[3];
        CVPixelBufferRef out_pb = (CVPixelBufferRef)output->data[3];

        MTLPixelFormat in_y_fmt   = (ctx->in_sw_fmt  == AV_PIX_FMT_P010) ? MTLPixelFormatR16Unorm  : MTLPixelFormatR8Unorm;
        MTLPixelFormat in_uv_fmt  = (ctx->in_sw_fmt  == AV_PIX_FMT_P010) ? MTLPixelFormatRG16Unorm : MTLPixelFormatRG8Unorm;
        MTLPixelFormat out_y_fmt  = (ctx->out_sw_fmt == AV_PIX_FMT_P010) ? MTLPixelFormatR16Unorm  : MTLPixelFormatR8Unorm;
        MTLPixelFormat out_uv_fmt = (ctx->out_sw_fmt == AV_PIX_FMT_P010) ? MTLPixelFormatRG16Unorm : MTLPixelFormatRG8Unorm;

        in_y_cv   = wrap_pixbuf_plane(avctx, ctx->texture_cache, in_pb,  0, in_y_fmt,   NULL);
        in_uv_cv  = wrap_pixbuf_plane(avctx, ctx->texture_cache, in_pb,  1, in_uv_fmt,  NULL);
        out_y_cv  = wrap_pixbuf_plane(avctx, ctx->texture_cache, out_pb, 0, out_y_fmt,  ctx->rw_tex_attrs);
        out_uv_cv = wrap_pixbuf_plane(avctx, ctx->texture_cache, out_pb, 1, out_uv_fmt, ctx->rw_tex_attrs);

        if (!in_y_cv || !in_uv_cv || !out_y_cv || !out_uv_cv) {
            err = AVERROR_EXTERNAL;
            goto fail;
        }

        id<MTLTexture> in_y_tex   = CVMetalTextureGetTexture(in_y_cv);
        id<MTLTexture> in_uv_tex  = CVMetalTextureGetTexture(in_uv_cv);
        id<MTLTexture> out_y_tex  = CVMetalTextureGetTexture(out_y_cv);
        id<MTLTexture> out_uv_tex = CVMetalTextureGetTexture(out_uv_cv);

        int use_dither = (ctx->dither < 0)
            ? (ctx->in_sw_fmt == AV_PIX_FMT_P010 && ctx->out_sw_fmt == AV_PIX_FMT_NV12)
            : (ctx->dither != 0);
        float dither_scale = (use_dither && ctx->out_sw_fmt == AV_PIX_FMT_NV12) ? (1.0f / 255.0f) : 0.0f;

        @autoreleasepool {
            if (needs_scale) {
                enum AVChromaLocation fl = (input->chroma_location != AVCHROMA_LOC_UNSPECIFIED)
                                               ? input->chroma_location
                                               : AVCHROMA_LOC_LEFT;
                err = ensure_intermediates(avctx);
                if (err < 0)
                    goto fail;
                err = ensure_scale_tables(avctx, fl, crop_x, crop_y, src_w, src_h, src_cw, src_ch);
                if (err < 0)
                    goto fail;
            }

            id<MTLCommandBuffer> cmd = [ctx->mtl_queue commandBufferWithUnretainedReferences];
            if (!cmd) {
                err = AVERROR_EXTERNAL;
                goto fail;
            }

            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            if (!enc) {
                err = AVERROR_EXTERNAL;
                goto fail;
            }
            MTLSize tg = MTLSizeMake(16, 8, 1);

            uint32_t is_p010_out = (ctx->out_sw_fmt == AV_PIX_FMT_P010) ? 1u : 0u;
            if (!needs_scale) {
                /* 1:1 uncropped format convert (P010 <-> NV12) */
                float in_sc  = (ctx->in_sw_fmt  == AV_PIX_FMT_P010) ? (65535.0f / 65280.0f) : 1.0f;
                float out_sc = (ctx->out_sw_fmt == AV_PIX_FMT_P010) ? (65280.0f / 65535.0f) : 1.0f;
                SiloCopyParams cp = {
                    .w            = (uint32_t)ctx->out_w,
                    .h            = (uint32_t)ctx->out_h,
                    .scale        = in_sc * out_sc,
                    .dither_scale = dither_scale,
                    .is_p010_out  = is_p010_out,
                };
                [enc setComputePipelineState:ctx->pso_copy_1to1];
                [enc setTexture:in_y_tex   atIndex:0];
                [enc setTexture:in_uv_tex  atIndex:1];
                [enc setTexture:out_y_tex  atIndex:2];
                [enc setTexture:out_uv_tex atIndex:3];
                [enc setBytes:&cp length:sizeof(cp) atIndex:0];
                [enc dispatchThreads:MTLSizeMake(ctx->out_w >> 1, ctx->out_h >> 1, 1)
                    threadsPerThreadgroup:tg];
            } else {
                float in_bit_sc  = (ctx->in_sw_fmt  == AV_PIX_FMT_P010) ? (65535.0f / 65280.0f) : 1.0f;
                float out_bit_sc = (ctx->out_sw_fmt == AV_PIX_FMT_P010) ? (65280.0f / 65535.0f) : 1.0f;
                float ar = (float)ctx->antiring;

                /* Pass 1A: Horizontal Y */
                SiloScalePassParams p_hy = {
                    .out_w        = (uint32_t)ctx->out_w,
                    .out_h        = (uint32_t)src_h,
                    .stride       = ctx->y_h.stride,
                    .antiring     = ar,
                    .dither_scale = 0.0f,
                    .out_scale    = in_bit_sc,
                    .is_p010_out  = 0u,
                    .src_y_off    = (uint32_t)crop_y,
                };
                [enc setComputePipelineState:ctx->pso_h_y];
                [enc setTexture:in_y_tex   atIndex:0];
                [enc setTexture:ctx->tmp_y atIndex:1];
                [enc setBuffer:ctx->y_h.rows_buf    offset:0 atIndex:0];
                [enc setBuffer:ctx->y_h.weights_buf offset:0 atIndex:1];
                [enc setBytes:&p_hy length:sizeof(p_hy) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(ctx->out_w, src_h, 1)
                    threadsPerThreadgroup:tg];

                /* Pass 1B: Horizontal UV */
                SiloScalePassParams p_huv = {
                    .out_w        = (uint32_t)(ctx->out_w >> 1),
                    .out_h        = (uint32_t)src_ch,
                    .stride       = ctx->uv_h.stride,
                    .antiring     = ar,
                    .dither_scale = 0.0f,
                    .out_scale    = in_bit_sc,
                    .is_p010_out  = 0u,
                    .src_y_off    = (uint32_t)crop_cy,
                };
                [enc setComputePipelineState:ctx->pso_h_uv];
                [enc setTexture:in_uv_tex   atIndex:0];
                [enc setTexture:ctx->tmp_uv atIndex:1];
                [enc setBuffer:ctx->uv_h.rows_buf    offset:0 atIndex:0];
                [enc setBuffer:ctx->uv_h.weights_buf offset:0 atIndex:1];
                [enc setBytes:&p_huv length:sizeof(p_huv) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(ctx->out_w >> 1, src_ch, 1)
                    threadsPerThreadgroup:tg];

                /* Pass 2A: Vertical Y */
                SiloScalePassParams p_vy = {
                    .out_w        = (uint32_t)ctx->out_w,
                    .out_h        = (uint32_t)ctx->out_h,
                    .stride       = ctx->y_v.stride,
                    .antiring     = ar,
                    .dither_scale = dither_scale,
                    .out_scale    = out_bit_sc,
                    .is_p010_out  = is_p010_out,
                    .src_y_off    = 0u,
                };
                [enc setComputePipelineState:ctx->pso_v_y];
                [enc setTexture:ctx->tmp_y atIndex:0];
                [enc setTexture:out_y_tex  atIndex:1];
                [enc setBuffer:ctx->y_v.rows_buf    offset:0 atIndex:0];
                [enc setBuffer:ctx->y_v.weights_buf offset:0 atIndex:1];
                [enc setBytes:&p_vy length:sizeof(p_vy) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(ctx->out_w, ctx->out_h, 1)
                    threadsPerThreadgroup:tg];

                /* Pass 2B: Vertical UV */
                SiloScalePassParams p_vuv = {
                    .out_w        = (uint32_t)(ctx->out_w >> 1),
                    .out_h        = (uint32_t)(ctx->out_h >> 1),
                    .stride       = ctx->uv_v.stride,
                    .antiring     = ar,
                    .dither_scale = dither_scale,
                    .out_scale    = out_bit_sc,
                    .is_p010_out  = is_p010_out,
                    .src_y_off    = 0u,
                };
                [enc setComputePipelineState:ctx->pso_v_uv];
                [enc setTexture:ctx->tmp_uv atIndex:0];
                [enc setTexture:out_uv_tex  atIndex:1];
                [enc setBuffer:ctx->uv_v.rows_buf    offset:0 atIndex:0];
                [enc setBuffer:ctx->uv_v.weights_buf offset:0 atIndex:1];
                [enc setBytes:&p_vuv length:sizeof(p_vuv) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(ctx->out_w >> 1, ctx->out_h >> 1, 1)
                    threadsPerThreadgroup:tg];
            }

            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if ([cmd status] != MTLCommandBufferStatusCompleted) {
                NSError *mtl_err = [cmd error];
                av_log(avctx, AV_LOG_ERROR,
                       "Metal command buffer failed (status=%ld): %s\n",
                       (long)[cmd status],
                       mtl_err ? [[mtl_err localizedDescription] UTF8String] : "unknown");
                err = AVERROR_EXTERNAL;
                goto fail;
            }
        }

        CFRelease(in_y_cv);   in_y_cv   = NULL;
        CFRelease(in_uv_cv);  in_uv_cv  = NULL;
        CFRelease(out_y_cv);  out_y_cv  = NULL;
        CFRelease(out_uv_cv); out_uv_cv = NULL;

        copy_color_attachments(in_pb, out_pb);
    }

    av_frame_free(&input);
    return ff_filter_frame(outlink, output);

fail:
    if (in_y_cv)   CFRelease(in_y_cv);
    if (in_uv_cv)  CFRelease(in_uv_cv);
    if (out_y_cv)  CFRelease(out_y_cv);
    if (out_uv_cv) CFRelease(out_uv_cv);
    av_frame_free(&input);
    av_frame_free(&output);
    return err;
}

#define OFFSET(x) offsetof(SiloScaleVTContext, x)
#define FLAGS (AV_OPT_FLAG_VIDEO_PARAM | AV_OPT_FLAG_FILTERING_PARAM)
static const AVOption silo_scale_vt_options[] = {
    { "w", "Output video width", OFFSET(w_expr), AV_OPT_TYPE_STRING, { .str = "iw" }, 0, 0, FLAGS },
    { "h", "Output video height", OFFSET(h_expr), AV_OPT_TYPE_STRING, { .str = "ih" }, 0, 0, FLAGS },
    { "format", "Output pixel format (nv12 or p010)", OFFSET(out_format), AV_OPT_TYPE_PIXEL_FMT,
        { .i64 = AV_PIX_FMT_NONE }, AV_PIX_FMT_NONE, INT_MAX, FLAGS },
    { "kernel", "Luma resampling kernel", OFFSET(kernel), AV_OPT_TYPE_INT,
        { .i64 = SILO_KERNEL_LANCZOS3 }, 0, SILO_KERNEL_COUNT - 1, FLAGS, .unit = "kernel" },
        { "lanczos3", "3-lobe Lanczos windowed sinc", 0, AV_OPT_TYPE_CONST, { .i64 = SILO_KERNEL_LANCZOS3 }, 0, 0, FLAGS, .unit = "kernel" },
        { "lanczos",  "3-lobe Lanczos windowed sinc", 0, AV_OPT_TYPE_CONST, { .i64 = SILO_KERNEL_LANCZOS3 }, 0, 0, FLAGS, .unit = "kernel" },
        { "lanczos2", "2-lobe Lanczos windowed sinc", 0, AV_OPT_TYPE_CONST, { .i64 = SILO_KERNEL_LANCZOS2 }, 0, 0, FLAGS, .unit = "kernel" },
        { "spline36", "Spline36 6-tap piecewise cubic", 0, AV_OPT_TYPE_CONST, { .i64 = SILO_KERNEL_SPLINE36 }, 0, 0, FLAGS, .unit = "kernel" },
        { "catrom",   "Catmull-Rom cubic (B=0, C=0.5)", 0, AV_OPT_TYPE_CONST, { .i64 = SILO_KERNEL_CATROM }, 0, 0, FLAGS, .unit = "kernel" },
        { "mitchell", "Mitchell-Netravali cubic (B=1/3, C=1/3)", 0, AV_OPT_TYPE_CONST, { .i64 = SILO_KERNEL_MITCHELL }, 0, 0, FLAGS, .unit = "kernel" },
        { "bicubic",  "FFmpeg bicubic (B=0, C=0.6)", 0, AV_OPT_TYPE_CONST, { .i64 = SILO_KERNEL_BICUBIC }, 0, 0, FLAGS, .unit = "kernel" },
        { "bilinear", "Bilinear", 0, AV_OPT_TYPE_CONST, { .i64 = SILO_KERNEL_BILINEAR }, 0, 0, FLAGS, .unit = "kernel" },
    { "c_kernel", "Chroma resampling kernel (default mitchell to prevent chroma ringing)", OFFSET(c_kernel), AV_OPT_TYPE_INT,
        { .i64 = SILO_KERNEL_MITCHELL }, -1, SILO_KERNEL_COUNT - 1, FLAGS, .unit = "c_kernel" },
        { "auto",     "Match luma kernel", 0, AV_OPT_TYPE_CONST, { .i64 = -1 }, 0, 0, FLAGS, .unit = "c_kernel" },
        { "lanczos3", "3-lobe Lanczos", 0, AV_OPT_TYPE_CONST, { .i64 = SILO_KERNEL_LANCZOS3 }, 0, 0, FLAGS, .unit = "c_kernel" },
        { "lanczos2", "2-lobe Lanczos", 0, AV_OPT_TYPE_CONST, { .i64 = SILO_KERNEL_LANCZOS2 }, 0, 0, FLAGS, .unit = "c_kernel" },
        { "spline36", "Spline36", 0, AV_OPT_TYPE_CONST, { .i64 = SILO_KERNEL_SPLINE36 }, 0, 0, FLAGS, .unit = "c_kernel" },
        { "catrom",   "Catmull-Rom", 0, AV_OPT_TYPE_CONST, { .i64 = SILO_KERNEL_CATROM }, 0, 0, FLAGS, .unit = "c_kernel" },
        { "mitchell", "Mitchell-Netravali", 0, AV_OPT_TYPE_CONST, { .i64 = SILO_KERNEL_MITCHELL }, 0, 0, FLAGS, .unit = "c_kernel" },
        { "bicubic",  "Bicubic", 0, AV_OPT_TYPE_CONST, { .i64 = SILO_KERNEL_BICUBIC }, 0, 0, FLAGS, .unit = "c_kernel" },
        { "bilinear", "Bilinear", 0, AV_OPT_TYPE_CONST, { .i64 = SILO_KERNEL_BILINEAR }, 0, 0, FLAGS, .unit = "c_kernel" },
    { "dither", "Ordered 8x8 Bayer dithering (-1=auto on P010->NV12, 0=off, 1=on)", OFFSET(dither),
        AV_OPT_TYPE_INT, { .i64 = -1 }, -1, 1, FLAGS },
    { "antiring", "Anti-ringing strength (0.0=off .. 1.0=full)", OFFSET(antiring),
        AV_OPT_TYPE_DOUBLE, { .dbl = 0.0 }, 0.0, 1.0, FLAGS },
    { NULL }
};

AVFILTER_DEFINE_CLASS(silo_scale_vt);

static const AVFilterPad silo_scale_vt_inputs[] = {
    {
        .name         = "default",
        .type         = AVMEDIA_TYPE_VIDEO,
        .filter_frame = silo_scale_vt_filter_frame,
    },
};

static const AVFilterPad silo_scale_vt_outputs[] = {
    {
        .name         = "default",
        .type         = AVMEDIA_TYPE_VIDEO,
        .config_props = silo_scale_vt_config_output,
    },
};

const FFFilter ff_vf_silo_scale_vt = {
    .p.name         = "silo_scale_vt",
    .p.description  = NULL_IF_CONFIG_SMALL("Silo zero-copy Apple Silicon Metal SDR polyphase scaler for VideoToolbox."),
    .priv_size      = sizeof(SiloScaleVTContext),
    .p.priv_class   = &silo_scale_vt_class,
    .init           = silo_scale_vt_init,
    .uninit         = silo_scale_vt_uninit,
    FILTER_INPUTS(silo_scale_vt_inputs),
    FILTER_OUTPUTS(silo_scale_vt_outputs),
    FILTER_SINGLE_PIXFMT(AV_PIX_FMT_VIDEOTOOLBOX),
    .flags_internal = FF_FILTER_FLAG_HWFRAME_AWARE,
    .p.flags        = AVFILTER_FLAG_HWDEVICE,
};
