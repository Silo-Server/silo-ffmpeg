/*
 * Silo zero-copy VideoToolbox (IOSurface) Apple Silicon Metal 3D-LUT HDR-to-SDR
 * tone-mapping and fused scaling filter.
 *
 * Copyright (c) 2026 Silo Contributors
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#include <float.h>
#include <math.h>
#include <string.h>

#include "libavutil/avassert.h"
#include "libavutil/hwcontext.h"
#include "libavutil/hwcontext_videotoolbox.h"
#include "libavutil/mem.h"
#include "libavutil/objc.h"
#include "libavutil/opt.h"
#include "libavutil/pixdesc.h"
#include "libavutil/rational.h"

#include "avfilter.h"
#include "filters.h"
#include "formats.h"
#include "metal/utils.h"
#include "silo_color.h"
#include "silo_ff_common.h"
#include "video.h"

#define SILO_VT_LUT_CACHE_SIZE 16
#define SILO_VT_RING_SIZE      4

typedef struct SiloVTRingSlot {
    id<MTLCommandBuffer> cmd;
    id<MTLBuffer> params_buf;
    AVBufferRef *in_buf;
    AVBufferRef *out_buf;
    CVPixelBufferRef in_pb;
    CVPixelBufferRef out_pb;
    CVMetalTextureRef in_y;
    CVMetalTextureRef in_uv;
    CVMetalTextureRef out_y;
    CVMetalTextureRef out_uv;
} SiloVTRingSlot;

enum { SILO_TAPS_H_Y, SILO_TAPS_H_C, SILO_TAPS_V_Y, SILO_TAPS_V_C, SILO_TAPS_NB };

typedef struct SiloMitchellParams {
    uint32_t in_w;
    uint32_t in_h;
    uint32_t in_cw;
    uint32_t in_ch;
    uint32_t out_w;
    uint32_t out_h;
    uint32_t out_cw;
    uint32_t out_ch;
    float    bit_scale;
    float    chroma_shift_x;
    float    chroma_shift_y;
    float    dv_chroma_dx;
    float    dv_chroma_dy;
    uint32_t taps_stride;            /* floats per weight-table row */
    uint64_t dovi_in_plane_stride;
    uint64_t dovi_h_plane_stride;
} SiloMitchellParams;

/* Taps one output position needs when resizing in to out. */
static uint32_t mitchell_taps(uint32_t in, uint32_t out)
{
    return (uint32_t)(4.0f * FFMAX((float)in / (float)out, 1.0f)) + 2;
}

/* One row per output position: the first source index, the tap count, then the
 * normalized weights. They depend only on the sizes and the chroma siting, so
 * the kernels read them instead of evaluating the filter for every pixel. */
static void fill_mitchell_table(float *row, uint32_t stride, uint32_t in, uint32_t out, float shift)
{
    const float scale = (float)in / (float)out;
    const float fs    = FFMAX(scale, 1.0f);
    const float inv   = 1.0f / fs, rad = 2.0f * fs;

    for (uint32_t i = 0; i < out; i++, row += stride) {
        const float center = ((float)i + 0.5f) * scale - 0.5f + shift;
        const int first = (int)ceilf(center - rad);
        const int count = FFMIN((int)floorf(center + rad) - first + 1, (int)stride - 2);
        float sum = 0.0f;

        row[0] = (float)first;
        row[1] = (float)count;
        for (int k = 0; k < count; k++)
            sum += row[2 + k] = silo_mitchell_weight((center - (float)(first + k)) * inv);
        for (int k = 0; k < count; k++)
            row[2 + k] /= sum;
    }
}

extern char ff_vf_silo_tonemap_vt_metallib_data[];
extern unsigned int ff_vf_silo_tonemap_vt_metallib_len;

typedef struct SiloApplyParams {
    float tex_scale[4];
    float tex_offset[4];
    uint32_t in_w;
    uint32_t in_h;
    uint32_t out_w;
    uint32_t out_h;
    float inv_in_uv_w;
    float inv_in_uv_h;
    float inv_in_y_w;
    float inv_in_y_h;
    float scale_x;
    float scale_y;
    float uv_off_x0;
    float uv_off_x1;
    float uv_off_y0;
    float uv_off_y1;
    float uv_scale_off_x;
    float uv_scale_off_y;
} SiloApplyParams;

typedef struct SiloVTLutSlot {
    int valid;
    uint64_t desc_hash;
    uint64_t resolved_hash;
    uint64_t last_used;
    SiloFrameColorDesc desc;
    SiloColorResolved resolved;
    id<MTLTexture> tex;
} SiloVTLutSlot;

typedef struct SiloTonemapVTContext {
    const AVClass *class;

    SiloTonemapOptions opt;
    enum AVPixelFormat out_format;

    enum AVPixelFormat in_sw_fmt;
    enum AVPixelFormat out_sw_fmt;
    int in_w, in_h;
    int out_w, out_h;
    int lut_n;

    SiloColorState color_state;
    SiloVTLutSlot lut_cache[SILO_VT_LUT_CACHE_SIZE];
    int last_slot;
    uint64_t use_clock;

    /* Fast-path static frame cache (skips desc extraction on consecutive static frames) */
    int last_fast_valid;
    enum AVColorTransferCharacteristic last_trc;
    enum AVColorPrimaries last_prim;
    enum AVColorSpace last_spc;
    enum AVColorRange last_rng;
    enum AVPixelFormat last_sw_fmt;

    /* Metal & CoreVideo state */
    int metal_initialized;
    id<MTLDevice> mtl_device;
    id<MTLLibrary> mtl_library;
    id<MTLCommandQueue> mtl_queue;
    id<MTLComputePipelineState> pso_gamut_lut_gen;
    id<MTLComputePipelineState> pso_lut_gen;
    id<MTLComputePipelineState> pso_apply_4x2;
    id<MTLComputePipelineState> pso_apply_2x2;
    id<MTLComputePipelineState> pso_apply_scale;
    id<MTLComputePipelineState> pso_mitchell_h_y;
    id<MTLComputePipelineState> pso_mitchell_h_uv;
    id<MTLComputePipelineState> pso_mitchell_v_tm;
    id<MTLComputePipelineState> pso_chroma_h_420;
    id<MTLComputePipelineState> pso_chroma_v_420;
    id<MTLComputePipelineState> pso_dovi_lin;
    id<MTLComputePipelineState> pso_mitchell_h_rgb;
    id<MTLComputePipelineState> pso_mitchell_v_tm_rgb;
    id<MTLTexture> gamut_lut_tex;
    id<MTLTexture> dummy_gamut_tex;
    uint64_t gamut_lut_hash;
    int gamut_lut_valid;
    id<MTLBuffer> lut_params_buf;
    id<MTLBuffer> horiz_y_buf;
    id<MTLBuffer> horiz_uv_buf;
    id<MTLBuffer> tm_uv_buf;
    id<MTLBuffer> taps_buf;          /* the four weight tables */
    size_t taps_off[SILO_TAPS_NB];
    float taps_shift_x, taps_shift_y;
    id<MTLBuffer> dovi_rgb_buf;
    id<MTLBuffer> dovi_hrgb_buf;
    uint32_t scratch_in_w, scratch_in_h;
    uint32_t scratch_out_w, scratch_out_h;
    uint64_t dovi_in_plane_stride;
    uint64_t dovi_h_plane_stride;
    CVMetalTextureCacheRef texture_cache;

    /* Cached CVBuffer output color attachments (zero per-frame CoreGraphics allocs) */
    CFDictionaryRef out_cv_attachments;
    CFDictionaryRef rw_tex_attrs;

    /* Bounded in-flight command buffer ring (overlaps CPU prep with GPU execution,
     * paired with waitUntilScheduled so IOSurface kernel fences are registered before
     * downstream consumers access the CVPixelBufferRef). */
    SiloVTRingSlot ring[SILO_VT_RING_SIZE];
    uint32_t ring_idx;
} SiloTonemapVTContext;

static uint64_t fnv1a_bytes(const void *data, size_t len)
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
    h ^= fnv1a_bytes(r->src_lms_to_rgb, sizeof(r->src_lms_to_rgb));
    h *= 1099511628211ULL;
    h ^= fnv1a_bytes(r->dst_rgb_to_lms, sizeof(r->dst_rgb_to_lms));
    h *= 1099511628211ULL;
    h ^= fnv1a_bytes(r->dst_lms_to_rgb, sizeof(r->dst_lms_to_rgb));
    h *= 1099511628211ULL;
    float fvals[7] = {
        r->gamut_min_pq, r->gamut_max_pq,
        r->gamut_min_rgb, r->gamut_max_rgb,
        r->perceptual_deadzone, r->perceptual_strength, r->softclip_knee
    };
    h ^= fnv1a_bytes(fvals, sizeof(fvals));
    return h;
}

static int sw_format_is_supported_in(enum AVPixelFormat fmt)
{
    return fmt == AV_PIX_FMT_P010 || fmt == AV_PIX_FMT_NV12;
}

static int sw_format_is_supported_out(enum AVPixelFormat fmt)
{
    return fmt == AV_PIX_FMT_NV12;
}

static int resolve_lut_size(const SiloTonemapOptions *opt)
{
    if (opt->lut_size > 0)
        return av_clip(opt->lut_size, 17, 65);
    switch (opt->quality) {
    case SILO_QUALITY_FAST:  return 49;
    case SILO_QUALITY_ULTRA: return 65;
    case SILO_QUALITY_HIGH:
    default:                 return 65;
    }
}

static int build_out_cv_attachments(AVFilterContext *avctx)
{
    SiloTonemapVTContext *ctx = avctx->priv;
    enum AVColorSpace spc = (ctx->opt.matrix >= 0) ? (enum AVColorSpace)ctx->opt.matrix : AVCOL_SPC_BT709;
    enum AVColorPrimaries pri = (ctx->opt.primaries >= 0) ? (enum AVColorPrimaries)ctx->opt.primaries : AVCOL_PRI_BT709;
    enum AVColorTransferCharacteristic trc = (ctx->opt.transfer >= 0) ? (enum AVColorTransferCharacteristic)ctx->opt.transfer : AVCOL_TRC_BT709;

    CFStringRef colormatrix = av_map_videotoolbox_color_matrix_from_av(spc);
    CFStringRef colorpri    = av_map_videotoolbox_color_primaries_from_av(pri);
    CFStringRef colortrc    = av_map_videotoolbox_color_trc_from_av(trc);

    if (!colormatrix) colormatrix = kCVImageBufferYCbCrMatrix_ITU_R_709_2;
    if (!colorpri)    colorpri    = kCVImageBufferColorPrimaries_ITU_R_709_2;
    if (!colortrc)    colortrc    = kCVImageBufferTransferFunction_ITU_R_709_2;

    CFMutableDictionaryRef dict = CFDictionaryCreateMutable(
        NULL, 4, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    if (!dict)
        return AVERROR(ENOMEM);

    CFDictionarySetValue(dict, kCVImageBufferYCbCrMatrixKey, colormatrix);
    CFDictionarySetValue(dict, kCVImageBufferColorPrimariesKey, colorpri);
    CFDictionarySetValue(dict, kCVImageBufferTransferFunctionKey, colortrc);

    CGColorSpaceRef cs = CVImageBufferCreateColorSpaceFromAttachments(dict);
    if (cs) {
        CFDictionarySetValue(dict, kCVImageBufferCGColorSpaceKey, cs);
        CFRelease(cs);
    }

    if (ctx->out_cv_attachments)
        CFRelease(ctx->out_cv_attachments);
    ctx->out_cv_attachments = dict;
    return 0;
}

static int build_metal_pso(AVFilterContext *avctx,
                           id<MTLDevice> device,
                           id<MTLLibrary> lib,
                           NSString *name,
                           MTLFunctionConstantValues *fconsts,
                           id<MTLComputePipelineState> *out_pso)
{
    NSError *ns_err = nil;
    id<MTLFunction> fn = nil;

    if (fconsts)
        fn = [lib newFunctionWithName:name constantValues:fconsts error:&ns_err];
    else
        fn = [lib newFunctionWithName:name];

    if (!fn || ns_err) {
        av_log(avctx, AV_LOG_ERROR, "Failed to load Metal function %s: %s\n",
               name.UTF8String, ns_err ? ns_err.description.UTF8String : "not found");
        if (fn) [fn release];
        return AVERROR_EXTERNAL;
    }

    *out_pso = [device newComputePipelineStateWithFunction:fn error:&ns_err];
    [fn release];
    if (!*out_pso || ns_err) {
        av_log(avctx, AV_LOG_ERROR, "Failed to build Metal PSO for %s: %s\n",
               name.UTF8String, ns_err ? ns_err.description.UTF8String : "unknown");
        return AVERROR_EXTERNAL;
    }
    return 0;
}

static int init_metal(AVFilterContext *avctx)
{
    SiloTonemapVTContext *ctx = avctx->priv;
    NSError *ns_err = nil;
    dispatch_data_t lib_data = nil;
    MTLFunctionConstantValues *fconsts = nil;
    CVReturn cv_ret;
    bool enable_dither = ctx->opt.dither != 0;
    int err = 0;

    if (ctx->metal_initialized)
        return 0;

    av_assert0(sizeof(SiloColorResolved) == 5192);
    av_assert0(sizeof(SiloMitchellParams) == 72);

    ctx->mtl_device = MTLCreateSystemDefaultDevice();
    if (!ctx->mtl_device) {
        av_log(avctx, AV_LOG_ERROR, "Failed to create system default Metal device\n");
        return AVERROR_EXTERNAL;
    }

    lib_data = dispatch_data_create(ff_vf_silo_tonemap_vt_metallib_data,
                                    ff_vf_silo_tonemap_vt_metallib_len,
                                    nil, nil);
    ctx->mtl_library = [ctx->mtl_device newLibraryWithData:lib_data error:&ns_err];
    dispatch_release(lib_data);
    lib_data = nil;
    if (!ctx->mtl_library || ns_err) {
        av_log(avctx, AV_LOG_ERROR, "Failed to load silo_tonemap_vt Metal library: %s\n",
               ns_err ? ns_err.description.UTF8String : "unknown");
        err = AVERROR_EXTERNAL;
        goto fail;
    }

    ctx->mtl_queue = [ctx->mtl_device newCommandQueue];
    if (!ctx->mtl_queue) {
        av_log(avctx, AV_LOG_ERROR, "Failed to create Metal command queue\n");
        err = AVERROR_EXTERNAL;
        goto fail;
    }

    cv_ret = CVMetalTextureCacheCreate(NULL, NULL, ctx->mtl_device, NULL, &ctx->texture_cache);
    if (cv_ret != kCVReturnSuccess) {
        av_log(avctx, AV_LOG_ERROR, "Failed to create CVMetalTextureCache: %d\n", cv_ret);
        err = AVERROR_EXTERNAL;
        goto fail;
    }

    /* Texture attributes requesting shader write for output planes */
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

    fconsts = [MTLFunctionConstantValues new];
    [fconsts setConstantValue:&enable_dither type:MTLDataTypeBool atIndex:0];

    if ((err = build_metal_pso(avctx, ctx->mtl_device, ctx->mtl_library, @"silo_gamut_lut_gen_metal", nil, &ctx->pso_gamut_lut_gen)) < 0)
        goto fail;
    if ((err = build_metal_pso(avctx, ctx->mtl_device, ctx->mtl_library, @"silo_lut_gen_metal", nil, &ctx->pso_lut_gen)) < 0)
        goto fail;
    if ((err = build_metal_pso(avctx, ctx->mtl_device, ctx->mtl_library, @"silo_tonemap_apply_4x2", fconsts, &ctx->pso_apply_4x2)) < 0)
        goto fail;
    if ((err = build_metal_pso(avctx, ctx->mtl_device, ctx->mtl_library, @"silo_tonemap_apply_2x2", fconsts, &ctx->pso_apply_2x2)) < 0)
        goto fail;
    if ((err = build_metal_pso(avctx, ctx->mtl_device, ctx->mtl_library, @"silo_tonemap_apply_scale", fconsts, &ctx->pso_apply_scale)) < 0)
        goto fail;
    if ((err = build_metal_pso(avctx, ctx->mtl_device, ctx->mtl_library, @"silo_mitchell_h_y_metal", nil, &ctx->pso_mitchell_h_y)) < 0)
        goto fail;
    if ((err = build_metal_pso(avctx, ctx->mtl_device, ctx->mtl_library, @"silo_mitchell_h_uv_metal", nil, &ctx->pso_mitchell_h_uv)) < 0)
        goto fail;
    if ((err = build_metal_pso(avctx, ctx->mtl_device, ctx->mtl_library, @"silo_mitchell_v_tonemap_444_metal", fconsts, &ctx->pso_mitchell_v_tm)) < 0)
        goto fail;
    if ((err = build_metal_pso(avctx, ctx->mtl_device, ctx->mtl_library, @"silo_chroma_h_mitchell_420_metal", nil, &ctx->pso_chroma_h_420)) < 0)
        goto fail;
    if ((err = build_metal_pso(avctx, ctx->mtl_device, ctx->mtl_library, @"silo_chroma_v_mitchell_420_metal", fconsts, &ctx->pso_chroma_v_420)) < 0)
        goto fail;
    if ((err = build_metal_pso(avctx, ctx->mtl_device, ctx->mtl_library, @"silo_dovi_linearize_metal", nil, &ctx->pso_dovi_lin)) < 0)
        goto fail;
    if ((err = build_metal_pso(avctx, ctx->mtl_device, ctx->mtl_library, @"silo_mitchell_h_rgb_metal", nil, &ctx->pso_mitchell_h_rgb)) < 0)
        goto fail;
    if ((err = build_metal_pso(avctx, ctx->mtl_device, ctx->mtl_library, @"silo_mitchell_v_tonemap_rgb_metal", fconsts, &ctx->pso_mitchell_v_tm_rgb)) < 0)
        goto fail;

    [fconsts release];
    fconsts = nil;

    ctx->lut_params_buf = [ctx->mtl_device newBufferWithLength:sizeof(SiloColorResolved)
                                                       options:MTLResourceStorageModeShared];
    if (!ctx->lut_params_buf) {
        err = AVERROR(ENOMEM);
        goto fail;
    }

    for (int i = 0; i < SILO_VT_RING_SIZE; i++) {
        ctx->ring[i].params_buf = [ctx->mtl_device newBufferWithLength:sizeof(SiloColorResolved)
                                                               options:MTLResourceStorageModeShared];
        if (!ctx->ring[i].params_buf) {
            err = AVERROR(ENOMEM);
            goto fail;
        }
    }

    {
        MTLTextureDescriptor *td = [[MTLTextureDescriptor alloc] init];
        if (!td) {
            err = AVERROR(ENOMEM);
            goto fail;
        }
        td.textureType = MTLTextureType3D;
        td.pixelFormat = MTLPixelFormatRGBA16Unorm;
        td.width       = 1;
        td.height      = 1;
        td.depth       = 1;
        td.storageMode = MTLStorageModePrivate;
        td.usage       = MTLTextureUsageShaderRead;
        ctx->dummy_gamut_tex = [ctx->mtl_device newTextureWithDescriptor:td];
        [td release];
        if (!ctx->dummy_gamut_tex) {
            err = AVERROR(ENOMEM);
            goto fail;
        }
    }

    ctx->metal_initialized = 1;
    return 0;

fail:
    if (fconsts)  [fconsts release];
    return err;
}

static av_cold int silo_tonemap_vt_init(AVFilterContext *avctx)
{
    SiloTonemapVTContext *ctx = avctx->priv;
    int ret = silo_ff_validate_options(avctx, &ctx->opt);
    if (ret < 0)
        return ret;
    silo_color_state_init(&ctx->color_state);
    ctx->last_slot = -1;
    ctx->lut_n = resolve_lut_size(&ctx->opt);
    return 0;
}

static int drain_ring_slot(AVFilterContext *avctx, SiloVTRingSlot *s)
{
    int ret = 0;
    if (s->cmd) {
        [s->cmd waitUntilCompleted];
        if (s->cmd.status == MTLCommandBufferStatusError) {
            av_log(avctx, AV_LOG_ERROR, "silo_tonemap_vt Metal command buffer failed: %s\n",
                   s->cmd.error ? s->cmd.error.description.UTF8String : "unknown");
            ret = AVERROR_EXTERNAL;
        }
        [s->cmd release];
        s->cmd = nil;
    }
    if (s->in_y)   { CFRelease(s->in_y);   s->in_y   = NULL; }
    if (s->in_uv)  { CFRelease(s->in_uv);  s->in_uv  = NULL; }
    if (s->out_y)  { CFRelease(s->out_y);  s->out_y  = NULL; }
    if (s->out_uv) { CFRelease(s->out_uv); s->out_uv = NULL; }
    if (s->in_pb)  { CVPixelBufferRelease(s->in_pb);  s->in_pb  = NULL; }
    if (s->out_pb) { CVPixelBufferRelease(s->out_pb); s->out_pb = NULL; }
    av_buffer_unref(&s->in_buf);
    av_buffer_unref(&s->out_buf);
    return ret;
}

static int drain_all_ring_slots(AVFilterContext *avctx)
{
    SiloTonemapVTContext *ctx = avctx->priv;
    int ret = 0;
    for (int i = 0; i < SILO_VT_RING_SIZE; i++) {
        int slot_ret = drain_ring_slot(avctx, &ctx->ring[i]);
        if (slot_ret < 0 && ret == 0)
            ret = slot_ret;
    }
    return ret;
}

static void release_metal_scratch_buffers(SiloTonemapVTContext *ctx)
{
    ff_objc_release(&ctx->dovi_hrgb_buf);
    ff_objc_release(&ctx->dovi_rgb_buf);
    ff_objc_release(&ctx->tm_uv_buf);
    ff_objc_release(&ctx->taps_buf);
    ff_objc_release(&ctx->horiz_uv_buf);
    ff_objc_release(&ctx->horiz_y_buf);
    ctx->scratch_in_w = ctx->scratch_in_h = 0;
    ctx->scratch_out_w = ctx->scratch_out_h = 0;
    ctx->dovi_in_plane_stride = 0;
    ctx->dovi_h_plane_stride = 0;
}

static int ensure_metal_scale_buffers(AVFilterContext *avctx,
                                      uint32_t iw, uint32_t ih,
                                      uint32_t ow, uint32_t oh,
                                      int need_dovi)
{
    SiloTonemapVTContext *ctx = avctx->priv;

    if (!ctx->horiz_y_buf || !ctx->horiz_uv_buf || !ctx->tm_uv_buf ||
        ctx->scratch_in_w != iw || ctx->scratch_in_h != ih ||
        ctx->scratch_out_w != ow || ctx->scratch_out_h != oh) {
        int ret = drain_all_ring_slots(avctx);
        if (ret < 0)
            return ret;
        release_metal_scratch_buffers(ctx);

        uint32_t in_ch  = (ih + 1u) >> 1;
        uint32_t out_cw = (ow + 1u) >> 1;
        size_t hy_bytes  = (size_t)ow * (size_t)ih * sizeof(uint16_t);
        /* Half pairs from the source, then float pairs for the 4:2:0 pass. */
        size_t huv_bytes = FFMAX((size_t)ow * (size_t)in_ch * 2 * sizeof(uint16_t),
                                 (size_t)out_cw * (size_t)oh * 2 * sizeof(float));
        size_t tm_bytes  = (size_t)ow * (size_t)oh * 2 * sizeof(uint16_t);

        ctx->horiz_y_buf  = [ctx->mtl_device newBufferWithLength:hy_bytes  options:MTLResourceStorageModePrivate];
        ctx->horiz_uv_buf = [ctx->mtl_device newBufferWithLength:huv_bytes options:MTLResourceStorageModePrivate];
        ctx->tm_uv_buf    = [ctx->mtl_device newBufferWithLength:tm_bytes  options:MTLResourceStorageModePrivate];
        if (!ctx->horiz_y_buf || !ctx->horiz_uv_buf || !ctx->tm_uv_buf) {
            release_metal_scratch_buffers(ctx);
            return AVERROR(ENOMEM);
        }
        ctx->scratch_in_w  = iw;
        ctx->scratch_in_h  = ih;
        ctx->scratch_out_w = ow;
        ctx->scratch_out_h = oh;
    }

    if (need_dovi && (!ctx->dovi_rgb_buf || !ctx->dovi_hrgb_buf)) {
        uint64_t in_plane = FFALIGN((uint64_t)iw * (uint64_t)ih, 64ULL);
        uint64_t h_plane  = FFALIGN((uint64_t)ow * (uint64_t)ih, 64ULL);
        size_t in_bytes   = (size_t)(in_plane * 3ULL) * sizeof(float);
        size_t h_bytes    = (size_t)(h_plane * 3ULL) * sizeof(float);

        ctx->dovi_rgb_buf  = [ctx->mtl_device newBufferWithLength:in_bytes options:MTLResourceStorageModePrivate];
        ctx->dovi_hrgb_buf = [ctx->mtl_device newBufferWithLength:h_bytes  options:MTLResourceStorageModePrivate];
        if (!ctx->dovi_rgb_buf || !ctx->dovi_hrgb_buf) {
            ff_objc_release(&ctx->dovi_hrgb_buf);
            ff_objc_release(&ctx->dovi_rgb_buf);
            return AVERROR(ENOMEM);
        }
        ctx->dovi_in_plane_stride = in_plane;
        ctx->dovi_h_plane_stride  = h_plane;
    }

    return 0;
}

static int ensure_mitchell_tables(AVFilterContext *avctx, SiloMitchellParams *mp)
{
    SiloTonemapVTContext *ctx = avctx->priv;
    uint32_t stride = 2 + FFMAX(FFMAX(mitchell_taps(mp->in_w,  mp->out_w),
                                      mitchell_taps(mp->in_h,  mp->out_h)),
                                FFMAX(mitchell_taps(mp->in_cw, mp->out_w),
                                      mitchell_taps(mp->in_ch, mp->out_h)));
    int ret;

    mp->taps_stride = stride;
    if (ctx->taps_buf && ctx->taps_shift_x == mp->chroma_shift_x && ctx->taps_shift_y == mp->chroma_shift_y)
        return 0;

    /* Frames in flight still read the old tables. */
    ret = drain_all_ring_slots(avctx);
    if (ret < 0)
        return ret;
    ff_objc_release(&ctx->taps_buf);
    ctx->taps_buf = [ctx->mtl_device newBufferWithLength:2 * sizeof(float) * stride * ((size_t)mp->out_w + mp->out_h)
                                                 options:MTLResourceStorageModeShared];
    if (!ctx->taps_buf)
        return AVERROR(ENOMEM);

    const size_t w = (size_t)stride * mp->out_w, h = (size_t)stride * mp->out_h;
    float *base = ctx->taps_buf.contents;
    ctx->taps_off[SILO_TAPS_H_Y] = 0;
    ctx->taps_off[SILO_TAPS_H_C] = w * sizeof(float);
    ctx->taps_off[SILO_TAPS_V_Y] = 2 * w * sizeof(float);
    ctx->taps_off[SILO_TAPS_V_C] = (2 * w + h) * sizeof(float);
    fill_mitchell_table(base,             stride, mp->in_w,  mp->out_w, 0.0f);
    fill_mitchell_table(base + w,         stride, mp->in_cw, mp->out_w, mp->chroma_shift_x);
    fill_mitchell_table(base + 2 * w,     stride, mp->in_h,  mp->out_h, 0.0f);
    fill_mitchell_table(base + 2 * w + h, stride, mp->in_ch, mp->out_h, mp->chroma_shift_y);
    ctx->taps_shift_x = mp->chroma_shift_x;
    ctx->taps_shift_y = mp->chroma_shift_y;
    return 0;
}

static av_cold void silo_tonemap_vt_uninit(AVFilterContext *avctx)
{
    SiloTonemapVTContext *ctx = avctx->priv;

    drain_all_ring_slots(avctx);

    for (int i = 0; i < SILO_VT_RING_SIZE; i++)
        ff_objc_release(&ctx->ring[i].params_buf);

    release_metal_scratch_buffers(ctx);

    for (int i = 0; i < SILO_VT_LUT_CACHE_SIZE; i++) {
        ff_objc_release(&ctx->lut_cache[i].tex);
        ctx->lut_cache[i].valid = 0;
    }

    ff_objc_release(&ctx->dummy_gamut_tex);
    ff_objc_release(&ctx->gamut_lut_tex);
    ctx->gamut_lut_valid = 0;
    ctx->gamut_lut_hash  = 0;

    ff_objc_release(&ctx->lut_params_buf);
    ff_objc_release(&ctx->pso_mitchell_v_tm_rgb);
    ff_objc_release(&ctx->pso_mitchell_h_rgb);
    ff_objc_release(&ctx->pso_dovi_lin);
    ff_objc_release(&ctx->pso_chroma_v_420);
    ff_objc_release(&ctx->pso_chroma_h_420);
    ff_objc_release(&ctx->pso_mitchell_v_tm);
    ff_objc_release(&ctx->pso_mitchell_h_uv);
    ff_objc_release(&ctx->pso_mitchell_h_y);
    ff_objc_release(&ctx->pso_apply_scale);
    ff_objc_release(&ctx->pso_apply_2x2);
    ff_objc_release(&ctx->pso_apply_4x2);
    ff_objc_release(&ctx->pso_lut_gen);
    ff_objc_release(&ctx->pso_gamut_lut_gen);
    ff_objc_release(&ctx->mtl_queue);
    ff_objc_release(&ctx->mtl_library);
    ff_objc_release(&ctx->mtl_device);

    if (ctx->texture_cache) {
        CVMetalTextureCacheFlush(ctx->texture_cache, 0);
        CFRelease(ctx->texture_cache);
        ctx->texture_cache = NULL;
    }
    if (ctx->out_cv_attachments) {
        CFRelease(ctx->out_cv_attachments);
        ctx->out_cv_attachments = NULL;
    }
    if (ctx->rw_tex_attrs) {
        CFRelease(ctx->rw_tex_attrs);
        ctx->rw_tex_attrs = NULL;
    }
    ctx->metal_initialized = 0;
}

static int silo_tonemap_vt_query_formats(AVFilterContext *avctx)
{
    SiloTonemapVTContext *ctx = avctx->priv;
    const enum AVPixelFormat pix_fmts[] = { AV_PIX_FMT_VIDEOTOOLBOX, AV_PIX_FMT_NONE };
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

    int out_spc = (ctx->opt.matrix >= 0) ? ctx->opt.matrix : AVCOL_SPC_BT709;
    int out_rng = (ctx->opt.range  >= 0) ? ctx->opt.range  : AVCOL_RANGE_MPEG;

    if ((ret = ff_formats_ref(ff_make_formats_list_singleton(out_spc),
                              &avctx->outputs[0]->incfg.color_spaces)) < 0)
        return ret;
    if ((ret = ff_formats_ref(ff_make_formats_list_singleton(out_rng),
                              &avctx->outputs[0]->incfg.color_ranges)) < 0)
        return ret;

    return 0;
}

static int silo_tonemap_vt_config_output(AVFilterLink *outlink)
{
    FilterLink *outl = ff_filter_link(outlink);
    AVFilterContext *avctx = outlink->src;
    AVFilterLink *inlink = avctx->inputs[0];
    FilterLink *inl = ff_filter_link(inlink);
    SiloTonemapVTContext *ctx = avctx->priv;
    AVHWFramesContext *in_frames_ctx, *out_frames_ctx;
    enum AVPixelFormat out_sw;
    int ret;

    if (!inl->hw_frames_ctx) {
        av_log(avctx, AV_LOG_ERROR, "Input frame link lacks a VideoToolbox hw_frames_ctx\n");
        return AVERROR(EINVAL);
    }

    in_frames_ctx = (AVHWFramesContext *)inl->hw_frames_ctx->data;
    if (!sw_format_is_supported_in(in_frames_ctx->sw_format)) {
        av_log(avctx, AV_LOG_ERROR, "Unsupported input sw_format: %s (expected p010le or nv12)\n",
               av_get_pix_fmt_name(in_frames_ctx->sw_format));
        return AVERROR(ENOSYS);
    }

    out_sw = (ctx->out_format == AV_PIX_FMT_NONE) ? AV_PIX_FMT_NV12 : ctx->out_format;
    if (!sw_format_is_supported_out(out_sw)) {
        av_log(avctx, AV_LOG_ERROR, "Unsupported output sw_format: %s (expected nv12)\n",
               av_get_pix_fmt_name(out_sw));
        return AVERROR(ENOSYS);
    }

    ctx->in_sw_fmt  = in_frames_ctx->sw_format;
    ctx->out_sw_fmt = out_sw;
    ctx->in_w       = inlink->w;
    ctx->in_h       = inlink->h;
    ctx->lut_n      = resolve_lut_size(&ctx->opt);

    ret = silo_ff_resolve_scale_dims(inlink->w, inlink->h,
                                     ctx->opt.out_w, ctx->opt.out_h,
                                     &ctx->out_w, &ctx->out_h);
    if (ret < 0) {
        av_log(avctx, AV_LOG_ERROR, "Invalid scale dimensions w=%d h=%d for input %dx%d\n",
               ctx->opt.out_w, ctx->opt.out_h, inlink->w, inlink->h);
        return ret;
    }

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

    av_buffer_unref(&outl->hw_frames_ctx);
    outl->hw_frames_ctx = av_hwframe_ctx_alloc(in_frames_ctx->device_ref);
    if (!outl->hw_frames_ctx)
        return AVERROR(ENOMEM);

    out_frames_ctx            = (AVHWFramesContext *)outl->hw_frames_ctx->data;
    out_frames_ctx->format    = AV_PIX_FMT_VIDEOTOOLBOX;
    out_frames_ctx->sw_format = out_sw;
    out_frames_ctx->width     = ctx->out_w;
    out_frames_ctx->height    = ctx->out_h;

    ((AVVTFramesContext *)out_frames_ctx->hwctx)->color_range =
        (ctx->opt.range >= 0) ? (enum AVColorRange)ctx->opt.range : AVCOL_RANGE_MPEG;

    ret = ff_filter_init_hw_frames(avctx, outlink, 1);
    if (ret < 0)
        return ret;

    ret = av_hwframe_ctx_init(outl->hw_frames_ctx);
    if (ret < 0) {
        av_log(avctx, AV_LOG_ERROR, "Failed to init VideoToolbox output frames context: %s\n",
               av_err2str(ret));
        return ret;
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

    ret = build_out_cv_attachments(avctx);
    if (ret < 0)
        return ret;

    ret = init_metal(avctx);
    if (ret < 0)
        return ret;

    return 0;
}

static SiloVTLutSlot *acquire_lut_slot(SiloTonemapVTContext *ctx,
                                       const AVFrame *in,
                                       enum AVPixelFormat in_sw_fmt,
                                       int need_3d_lut,
                                       int *need_gpu_gen)
{
    *need_gpu_gen = 0;

    /* Ultra-fast path: consecutive frame with no side data and identical color tags */
    if (ctx->last_fast_valid && ctx->last_slot >= 0 && in->nb_side_data == 0 &&
        in->color_trc       == ctx->last_trc &&
        in->color_primaries == ctx->last_prim &&
        in->colorspace      == ctx->last_spc &&
        in->color_range     == ctx->last_rng &&
        in_sw_fmt           == ctx->last_sw_fmt) {
        SiloVTLutSlot *slot = &ctx->lut_cache[ctx->last_slot];
        if (!need_3d_lut || slot->tex) {
            slot->last_used = ++ctx->use_clock;
            return slot;
        }
    }

    SiloFrameColorDesc desc;
    silo_ff_extract_frame_color_desc(in, in_sw_fmt, &ctx->opt, &desc);

    /* Fast path: identical to previous frame's descriptor */
    if (ctx->last_slot >= 0) {
        SiloVTLutSlot *slot = &ctx->lut_cache[ctx->last_slot];
        if (slot->valid && (!need_3d_lut || slot->tex) &&
            memcmp(&desc, &slot->desc, sizeof(desc)) == 0) {
            slot->last_used = ++ctx->use_clock;
            if (in->nb_side_data == 0) {
                ctx->last_fast_valid = 1;
                ctx->last_trc    = in->color_trc;
                ctx->last_prim   = in->color_primaries;
                ctx->last_spc    = in->colorspace;
                ctx->last_rng    = in->color_range;
                ctx->last_sw_fmt = in_sw_fmt;
            }
            return slot;
        }
    }

    uint64_t dhash = fnv1a_bytes(&desc, sizeof(desc));

    /* Check 16-slot cache by exact descriptor match (skips silo_color_resolve!) */
    for (int i = 0; i < SILO_VT_LUT_CACHE_SIZE; i++) {
        SiloVTLutSlot *slot = &ctx->lut_cache[i];
        if (slot->valid && (!need_3d_lut || slot->tex) &&
            slot->desc_hash == dhash &&
            memcmp(&desc, &slot->desc, sizeof(desc)) == 0) {
            slot->last_used = ++ctx->use_clock;
            ctx->last_slot = i;
            ctx->last_fast_valid = 0;
            return slot;
        }
    }

    /* Resolve full color parameters */
    SiloColorResolved resolved;
    silo_color_resolve(&ctx->color_state, &desc, &resolved);

    /* Check 16-slot cache by resolved hash (catches equivalent metadata) */
    for (int i = 0; i < SILO_VT_LUT_CACHE_SIZE; i++) {
        SiloVTLutSlot *slot = &ctx->lut_cache[i];
        if (slot->valid && (!need_3d_lut || slot->tex) &&
            slot->resolved_hash == resolved.hash) {
            slot->desc_hash = dhash;
            slot->desc      = desc;
            slot->last_used = ++ctx->use_clock;
            ctx->last_slot = i;
            ctx->last_fast_valid = 0;
            return slot;
        }
    }

    /* Cache miss: choose empty or LRU slot */
    int victim = 0;
    uint64_t oldest = UINT64_MAX;
    for (int i = 0; i < SILO_VT_LUT_CACHE_SIZE; i++) {
        if (!ctx->lut_cache[i].valid) {
            victim = i;
            break;
        }
        if (ctx->lut_cache[i].last_used < oldest) {
            oldest = ctx->lut_cache[i].last_used;
            victim = i;
        }
    }

    SiloVTLutSlot *slot = &ctx->lut_cache[victim];
    if (need_3d_lut && !slot->tex) {
        MTLTextureDescriptor *td = [[MTLTextureDescriptor alloc] init];
        if (!td)
            return NULL;
        td.textureType = MTLTextureType3D;
        td.pixelFormat = MTLPixelFormatRGB10A2Unorm;
        td.width       = (NSUInteger)ctx->lut_n;
        td.height      = (NSUInteger)ctx->lut_n;
        td.depth       = (NSUInteger)ctx->lut_n;
        td.storageMode = MTLStorageModePrivate;
        td.usage       = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        slot->tex = [ctx->mtl_device newTextureWithDescriptor:td];
        [td release];
        if (!slot->tex)
            return NULL;
    }

    slot->valid         = 1;
    slot->desc_hash     = dhash;
    slot->resolved_hash = resolved.hash;
    slot->desc          = desc;
    slot->resolved      = resolved;
    slot->last_used     = ++ctx->use_clock;

    ctx->last_slot = victim;
    ctx->last_fast_valid = (in->nb_side_data == 0);
    if (ctx->last_fast_valid) {
        ctx->last_trc    = in->color_trc;
        ctx->last_prim   = in->color_primaries;
        ctx->last_spc    = in->colorspace;
        ctx->last_rng    = in->color_range;
        ctx->last_sw_fmt = in_sw_fmt;
    }

    *need_gpu_gen = need_3d_lut ? 1 : 0;
    return slot;
}

static int prepare_metal_gamut_lut(AVFilterContext *avctx,
                                   const SiloColorResolved *resolved,
                                   id<MTLTexture> *out_tex,
                                   int *need_gen,
                                   uint64_t *out_hash)
{
    SiloTonemapVTContext *ctx = avctx->priv;
    *need_gen = 0;
    *out_hash = 0;

    if (!resolved->need_gamut_map || resolved->gamut_mode != SILO_GAMUT_PERCEPTUAL) {
        *out_tex = ctx->dummy_gamut_tex;
        return 0;
    }

    uint64_t ghash = compute_gamut_lut_hash(resolved);
    if (ctx->gamut_lut_valid && ctx->gamut_lut_tex && ctx->gamut_lut_hash == ghash) {
        *out_tex = ctx->gamut_lut_tex;
        return 0;
    }

    if (!ctx->gamut_lut_tex) {
        MTLTextureDescriptor *td = [[MTLTextureDescriptor alloc] init];
        if (!td)
            return AVERROR(ENOMEM);
        td.textureType = MTLTextureType3D;
        td.pixelFormat = MTLPixelFormatRGBA16Unorm;
        td.width       = 48;
        td.height      = 32;
        td.depth       = 256;
        td.storageMode = MTLStorageModePrivate;
        td.usage       = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        ctx->gamut_lut_tex = [ctx->mtl_device newTextureWithDescriptor:td];
        [td release];
        if (!ctx->gamut_lut_tex)
            return AVERROR(ENOMEM);
    } else {
        /* Drain in-flight ring slots before overwriting the shared gamut texture */
        int ret = drain_all_ring_slots(avctx);
        if (ret < 0)
            return ret;
    }

    *out_tex  = ctx->gamut_lut_tex;
    *need_gen = 1;
    *out_hash = ghash;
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

static int silo_tonemap_vt_filter_frame(AVFilterLink *inlink, AVFrame *input)
{
    AVFilterContext *avctx = inlink->dst;
    AVFilterLink *outlink = avctx->outputs[0];
    SiloTonemapVTContext *ctx = avctx->priv;
    AVFrame *output = NULL;
    CVMetalTextureRef in_y_cv = NULL, in_uv_cv = NULL;
    CVMetalTextureRef out_y_cv = NULL, out_uv_cv = NULL;
    int err = 0;

    if (!input->hw_frames_ctx || !input->data[3]) {
        av_frame_free(&input);
        return AVERROR(EINVAL);
    }

    output = ff_get_video_buffer(outlink, outlink->w, outlink->h);
    if (!output) {
        av_frame_free(&input);
        return AVERROR(ENOMEM);
    }

    err = av_frame_copy_props(output, input);
    if (err < 0)
        goto fail;

    silo_ff_update_output_frame_props(output, &ctx->opt);
    if (ctx->out_w != ctx->in_w || ctx->out_h != ctx->in_h) {
        output->sample_aspect_ratio = outlink->sample_aspect_ratio;
        output->crop_top = output->crop_bottom = output->crop_left = output->crop_right = 0;
    }

    {
        AVHWFramesContext *in_fc = (AVHWFramesContext *)input->hw_frames_ctx->data;
        enum AVPixelFormat in_sw = in_fc ? in_fc->sw_format : ctx->in_sw_fmt;

        CVPixelBufferRef in_pb  = (CVPixelBufferRef)input->data[3];
        CVPixelBufferRef out_pb = (CVPixelBufferRef)output->data[3];

        MTLPixelFormat in_y_fmt  = (in_sw == AV_PIX_FMT_P010) ? MTLPixelFormatR16Unorm  : MTLPixelFormatR8Unorm;
        MTLPixelFormat in_uv_fmt = (in_sw == AV_PIX_FMT_P010) ? MTLPixelFormatRG16Unorm : MTLPixelFormatRG8Unorm;

        in_y_cv   = wrap_pixbuf_plane(avctx, ctx->texture_cache, in_pb,  0, in_y_fmt,  NULL);
        in_uv_cv  = wrap_pixbuf_plane(avctx, ctx->texture_cache, in_pb,  1, in_uv_fmt, NULL);
        out_y_cv  = wrap_pixbuf_plane(avctx, ctx->texture_cache, out_pb, 0, MTLPixelFormatR8Unorm,  ctx->rw_tex_attrs);
        out_uv_cv = wrap_pixbuf_plane(avctx, ctx->texture_cache, out_pb, 1, MTLPixelFormatRG8Unorm, ctx->rw_tex_attrs);

        if (!in_y_cv || !in_uv_cv || !out_y_cv || !out_uv_cv) {
            err = AVERROR_EXTERNAL;
            goto fail;
        }

        id<MTLTexture> in_y_tex   = CVMetalTextureGetTexture(in_y_cv);
        id<MTLTexture> in_uv_tex  = CVMetalTextureGetTexture(in_uv_cv);
        id<MTLTexture> out_y_tex  = CVMetalTextureGetTexture(out_y_cv);
        id<MTLTexture> out_uv_tex = CVMetalTextureGetTexture(out_uv_cv);

        uint32_t iw = (uint32_t)in_y_tex.width;
        uint32_t ih = (uint32_t)in_y_tex.height;
        uint32_t ow = (uint32_t)out_y_tex.width;
        uint32_t oh = (uint32_t)out_y_tex.height;
        int use_mitchell_scaled = ((iw != ow || ih != oh) && ctx->opt.quality != SILO_QUALITY_FAST);
        int need_lut_gen = 0;

        SiloVTLutSlot *slot = acquire_lut_slot(ctx, input, in_sw, !use_mitchell_scaled, &need_lut_gen);
        if (!slot) {
            err = AVERROR(ENOMEM);
            goto fail;
        }

        const float bit_scale = (in_sw == AV_PIX_FMT_P010) ? (65535.0f / 65472.0f) : 1.0f;

        SiloVTRingSlot *rs = &ctx->ring[ctx->ring_idx++ & (SILO_VT_RING_SIZE - 1)];
        err = drain_ring_slot(avctx, rs);
        if (err < 0)
            goto fail;

        if (use_mitchell_scaled) {
            err = ensure_metal_scale_buffers(avctx, iw, ih, ow, oh, slot->resolved.src_is_dovi_ipt);
            if (err < 0)
                goto fail;

            memcpy(rs->params_buf.contents, &slot->resolved, sizeof(SiloColorResolved));

            SiloMitchellParams mp;
            memset(&mp, 0, sizeof(mp));
            mp.in_w   = iw;
            mp.in_h   = ih;
            mp.in_cw  = (uint32_t)in_uv_tex.width;
            mp.in_ch  = (uint32_t)in_uv_tex.height;
            mp.out_w  = ow;
            mp.out_h  = oh;
            mp.out_cw = (uint32_t)out_uv_tex.width;
            mp.out_ch = (uint32_t)out_uv_tex.height;
            mp.bit_scale = bit_scale;
            mp.dovi_in_plane_stride = ctx->dovi_in_plane_stride;
            mp.dovi_h_plane_stride  = ctx->dovi_h_plane_stride;

            switch (input->chroma_location) {
            case AVCHROMA_LOC_TOPLEFT:
                mp.chroma_shift_x = 0.25f; mp.chroma_shift_y = 0.25f; break;
            case AVCHROMA_LOC_CENTER:
                mp.chroma_shift_x = 0.0f;  mp.chroma_shift_y = 0.0f;  break;
            case AVCHROMA_LOC_TOP:
                mp.chroma_shift_x = 0.0f;  mp.chroma_shift_y = 0.25f; break;
            case AVCHROMA_LOC_BOTTOMLEFT:
                mp.chroma_shift_x = 0.25f; mp.chroma_shift_y = -0.25f; break;
            case AVCHROMA_LOC_BOTTOM:
                mp.chroma_shift_x = 0.0f;  mp.chroma_shift_y = -0.25f; break;
            case AVCHROMA_LOC_LEFT:
            default:
                mp.chroma_shift_x = 0.25f; mp.chroma_shift_y = 0.0f;  break;
            }
            mp.dv_chroma_dx = mp.chroma_shift_x / (float)mp.in_cw;
            mp.dv_chroma_dy = mp.chroma_shift_y / (float)mp.in_ch;

            output->chroma_location = AVCHROMA_LOC_LEFT;

            err = ensure_mitchell_tables(avctx, &mp);
            if (err < 0)
                goto fail;

            id<MTLTexture> gamut_tex = ctx->dummy_gamut_tex;
            int need_gamut_gen = 0;
            uint64_t gamut_hash = 0;
            err = prepare_metal_gamut_lut(avctx, &slot->resolved, &gamut_tex, &need_gamut_gen, &gamut_hash);
            if (err < 0)
                goto fail;

            @autoreleasepool {
                id<MTLCommandBuffer> cmd = [ctx->mtl_queue commandBufferWithUnretainedReferences];
                if (!cmd) {
                    err = AVERROR_EXTERNAL;
                    goto fail;
                }

                if (need_gamut_gen) {
                    id<MTLComputeCommandEncoder> genc = [cmd computeCommandEncoder];
                    [genc setComputePipelineState:ctx->pso_gamut_lut_gen];
                    [genc setBuffer:rs->params_buf offset:0 atIndex:0];
                    [genc setTexture:gamut_tex atIndex:0];
                    [genc dispatchThreads:MTLSizeMake(48, 32, 256)
                    threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];
                    [genc endEncoding];
                    ctx->gamut_lut_hash  = gamut_hash;
                    ctx->gamut_lut_valid = 1;
                }

                MTLSize tg = MTLSizeMake(16, 16, 1);
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

                if (slot->resolved.src_is_dovi_ipt) {
                    [enc setComputePipelineState:ctx->pso_dovi_lin];
                    [enc setTexture:in_y_tex  atIndex:0];
                    [enc setTexture:in_uv_tex atIndex:1];
                    [enc setBuffer:ctx->dovi_rgb_buf offset:0 atIndex:0];
                    [enc setBuffer:rs->params_buf    offset:0 atIndex:1];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(iw, ih, 1) threadsPerThreadgroup:tg];

                    [enc setComputePipelineState:ctx->pso_mitchell_h_rgb];
                    [enc setBuffer:ctx->dovi_rgb_buf  offset:0 atIndex:0];
                    [enc setBuffer:ctx->dovi_hrgb_buf offset:0 atIndex:1];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:2];
                    [enc setBuffer:ctx->taps_buf offset:ctx->taps_off[SILO_TAPS_H_Y] atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(ow, ih, 1) threadsPerThreadgroup:tg];

                    [enc setComputePipelineState:ctx->pso_mitchell_v_tm_rgb];
                    [enc setBuffer:ctx->dovi_hrgb_buf offset:0 atIndex:0];
                    [enc setBuffer:ctx->tm_uv_buf     offset:0 atIndex:1];
                    [enc setBuffer:rs->params_buf     offset:0 atIndex:2];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:3];
                    [enc setBuffer:ctx->taps_buf offset:ctx->taps_off[SILO_TAPS_V_Y] atIndex:4];
                    [enc setTexture:out_y_tex atIndex:0];
                    [enc setTexture:gamut_tex atIndex:1];
                    [enc dispatchThreads:MTLSizeMake(ow, oh, 1) threadsPerThreadgroup:tg];
                } else {
                    [enc setComputePipelineState:ctx->pso_mitchell_h_y];
                    [enc setTexture:in_y_tex atIndex:0];
                    [enc setBuffer:ctx->horiz_y_buf offset:0 atIndex:0];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:1];
                    [enc setBuffer:ctx->taps_buf offset:ctx->taps_off[SILO_TAPS_H_Y] atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(ow, ih, 1) threadsPerThreadgroup:tg];

                    [enc setComputePipelineState:ctx->pso_mitchell_h_uv];
                    [enc setTexture:in_uv_tex atIndex:0];
                    [enc setBuffer:ctx->horiz_uv_buf offset:0 atIndex:0];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:1];
                    [enc setBuffer:ctx->taps_buf offset:ctx->taps_off[SILO_TAPS_H_C] atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(ow, mp.in_ch, 1) threadsPerThreadgroup:tg];

                    [enc setComputePipelineState:ctx->pso_mitchell_v_tm];
                    [enc setBuffer:ctx->horiz_y_buf  offset:0 atIndex:0];
                    [enc setBuffer:ctx->horiz_uv_buf offset:0 atIndex:1];
                    [enc setBuffer:ctx->tm_uv_buf    offset:0 atIndex:2];
                    [enc setBuffer:rs->params_buf    offset:0 atIndex:3];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:4];
                    [enc setBuffer:ctx->taps_buf offset:ctx->taps_off[SILO_TAPS_V_Y] atIndex:5];
                    [enc setBuffer:ctx->taps_buf offset:ctx->taps_off[SILO_TAPS_V_C] atIndex:6];
                    [enc setTexture:out_y_tex atIndex:0];
                    [enc setTexture:gamut_tex atIndex:1];
                    [enc dispatchThreads:MTLSizeMake(ow, oh, 1) threadsPerThreadgroup:tg];
                }

                /* Separable 4:4:4 -> 4:2:0 Mitchell chroma downsampling (reuses horiz_uv_buf) */
                [enc setComputePipelineState:ctx->pso_chroma_h_420];
                [enc setBuffer:ctx->tm_uv_buf    offset:0 atIndex:0];
                [enc setBuffer:ctx->horiz_uv_buf offset:0 atIndex:1];
                [enc setBytes:&mp length:sizeof(mp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(mp.out_cw, oh, 1) threadsPerThreadgroup:tg];

                [enc setComputePipelineState:ctx->pso_chroma_v_420];
                [enc setBuffer:ctx->horiz_uv_buf offset:0 atIndex:0];
                [enc setBytes:&mp length:sizeof(mp) atIndex:1];
                [enc setTexture:out_uv_tex atIndex:0];
                [enc dispatchThreads:MTLSizeMake(mp.out_cw, mp.out_ch, 1) threadsPerThreadgroup:tg];

                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilScheduled];

                rs->cmd    = [cmd retain];
                rs->in_y   = in_y_cv;   in_y_cv   = NULL;
                rs->in_uv  = in_uv_cv;  in_uv_cv  = NULL;
                rs->out_y  = out_y_cv;  out_y_cv  = NULL;
                rs->out_uv = out_uv_cv; out_uv_cv = NULL;
                if (input->buf[0])
                    rs->in_buf = av_buffer_ref(input->buf[0]);
                else
                    rs->in_pb = CVPixelBufferRetain(in_pb);
                if (output->buf[0])
                    rs->out_buf = av_buffer_ref(output->buf[0]);
                else
                    rs->out_pb = CVPixelBufferRetain(out_pb);
            }
        } else {
            /* Prepare fused LUT coordinate scale/offset (folds P010 65535/65472 normalization!) */
            SiloApplyParams p;
            const float shrink = (float)(ctx->lut_n - 1) / (float)ctx->lut_n;
            const float half_t = 0.5f / (float)ctx->lut_n;
            for (int c = 0; c < 3; c++) {
                p.tex_scale[c]  = bit_scale * slot->resolved.lut_scale[c] * shrink;
                p.tex_offset[c] = slot->resolved.lut_offset[c] * shrink + half_t;
            }
            p.tex_scale[3]  = 0.0f;
            p.tex_offset[3] = 0.0f;

            p.in_w        = iw;
            p.in_h        = ih;
            p.out_w       = ow;
            p.out_h       = oh;
            p.inv_in_uv_w = 1.0f / (float)in_uv_tex.width;
            p.inv_in_uv_h = 1.0f / (float)in_uv_tex.height;
            p.inv_in_y_w  = 1.0f / (float)iw;
            p.inv_in_y_h  = 1.0f / (float)ih;
            p.scale_x     = (float)iw / (float)ow;
            p.scale_y     = (float)ih / (float)oh;

            switch (input->chroma_location) {
            case AVCHROMA_LOC_TOPLEFT:
                p.uv_off_x0 = 0.5f; p.uv_off_x1 = 1.0f;
                p.uv_off_y0 = 0.5f; p.uv_off_y1 = 1.0f;
                p.uv_scale_off_x = 0.25f; p.uv_scale_off_y = 0.25f;
                break;
            case AVCHROMA_LOC_CENTER:
                p.uv_off_x0 = 0.25f; p.uv_off_x1 = 0.75f;
                p.uv_off_y0 = 0.25f; p.uv_off_y1 = 0.75f;
                p.uv_scale_off_x = 0.0f; p.uv_scale_off_y = 0.0f;
                break;
            case AVCHROMA_LOC_LEFT:
            default:
                p.uv_off_x0 = 0.5f;  p.uv_off_x1 = 1.0f;
                p.uv_off_y0 = 0.25f; p.uv_off_y1 = 0.75f;
                p.uv_scale_off_x = 0.25f; p.uv_scale_off_y = 0.0f;
                break;
            }

            @autoreleasepool {
                id<MTLCommandBuffer> cmd = [ctx->mtl_queue commandBufferWithUnretainedReferences];
                if (!cmd) {
                    err = AVERROR_EXTERNAL;
                    goto fail;
                }

                if (need_lut_gen) {
                    id<MTLTexture> gamut_tex = ctx->dummy_gamut_tex;
                    int need_gamut_gen = 0;
                    uint64_t gamut_hash = 0;
                    err = drain_all_ring_slots(avctx);
                    if (err < 0)
                        goto fail;
                    err = prepare_metal_gamut_lut(avctx, &slot->resolved, &gamut_tex, &need_gamut_gen, &gamut_hash);
                    if (err < 0)
                        goto fail;
                    memcpy(ctx->lut_params_buf.contents, &slot->resolved, sizeof(SiloColorResolved));
                    if (need_gamut_gen) {
                        id<MTLComputeCommandEncoder> genc = [cmd computeCommandEncoder];
                        [genc setComputePipelineState:ctx->pso_gamut_lut_gen];
                        [genc setBuffer:ctx->lut_params_buf offset:0 atIndex:0];
                        [genc setTexture:gamut_tex atIndex:0];
                        [genc dispatchThreads:MTLSizeMake(48, 32, 256)
                        threadsPerThreadgroup:MTLSizeMake(8, 8, 4)];
                        [genc endEncoding];
                        ctx->gamut_lut_hash  = gamut_hash;
                        ctx->gamut_lut_valid = 1;
                    }
                    uint32_t lut_n = (uint32_t)ctx->lut_n;
                    id<MTLComputeCommandEncoder> lenc = [cmd computeCommandEncoder];
                    [lenc setComputePipelineState:ctx->pso_lut_gen];
                    [lenc setBuffer:ctx->lut_params_buf offset:0 atIndex:0];
                    [lenc setBytes:&lut_n length:sizeof(lut_n) atIndex:1];
                    [lenc setTexture:slot->tex atIndex:0];
                    [lenc setTexture:gamut_tex atIndex:1];
                    MTLSize lgrid = MTLSizeMake(lut_n, lut_n, lut_n);
                    MTLSize ltg   = MTLSizeMake(8, 8, 4);
                    [lenc dispatchThreads:lgrid threadsPerThreadgroup:ltg];
                    [lenc endEncoding];
                }

                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setTexture:in_y_tex   atIndex:0];
                [enc setTexture:in_uv_tex  atIndex:1];
                [enc setTexture:slot->tex  atIndex:2];
                [enc setTexture:out_y_tex  atIndex:3];
                [enc setTexture:out_uv_tex atIndex:4];
                [enc setBytes:&p length:sizeof(p) atIndex:0];

                MTLSize tg = MTLSizeMake(16, 8, 1);
                if (iw == ow && ih == oh) {
                    if (input->chroma_location == AVCHROMA_LOC_CENTER) {
                        NSUInteger gw = ow >> 1;
                        NSUInteger gh = oh >> 1;
                        [enc setComputePipelineState:ctx->pso_apply_2x2];
                        [enc dispatchThreads:MTLSizeMake(gw, gh, 1) threadsPerThreadgroup:tg];
                    } else {
                        NSUInteger gw = (ow + 3u) >> 2;
                        NSUInteger gh = oh >> 1;
                        [enc setComputePipelineState:ctx->pso_apply_4x2];
                        [enc dispatchThreads:MTLSizeMake(gw, gh, 1) threadsPerThreadgroup:tg];
                    }
                } else {
                    NSUInteger gw = ow >> 1;
                    NSUInteger gh = oh >> 1;
                    [enc setComputePipelineState:ctx->pso_apply_scale];
                    [enc dispatchThreads:MTLSizeMake(gw, gh, 1) threadsPerThreadgroup:tg];
                }

                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilScheduled];

                rs->cmd    = [cmd retain];
                rs->in_y   = in_y_cv;   in_y_cv   = NULL;
                rs->in_uv  = in_uv_cv;  in_uv_cv  = NULL;
                rs->out_y  = out_y_cv;  out_y_cv  = NULL;
                rs->out_uv = out_uv_cv; out_uv_cv = NULL;
                if (input->buf[0])
                    rs->in_buf = av_buffer_ref(input->buf[0]);
                else
                    rs->in_pb = CVPixelBufferRetain(in_pb);
                if (output->buf[0])
                    rs->out_buf = av_buffer_ref(output->buf[0]);
                else
                    rs->out_pb = CVPixelBufferRetain(out_pb);
            }
        }

        if (ctx->out_cv_attachments) {
            CVBufferSetAttachments(out_pb, ctx->out_cv_attachments,
                                   kCVAttachmentMode_ShouldPropagate);
        }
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

static const AVOption silo_tonemap_vt_options[] = {
    SILO_TONEMAP_COMMON_OPTIONS(SiloTonemapVTContext, opt),
    { "format", "Output pixel format (nv12)", offsetof(SiloTonemapVTContext, out_format), AV_OPT_TYPE_PIXEL_FMT, { .i64 = AV_PIX_FMT_NV12 }, AV_PIX_FMT_NONE, INT_MAX, SILO_TONEMAP_OPT_FLAGS },
    { NULL }
};

AVFILTER_DEFINE_CLASS(silo_tonemap_vt);

static const AVFilterPad silo_tonemap_vt_inputs[] = {
    {
        .name         = "default",
        .type         = AVMEDIA_TYPE_VIDEO,
        .filter_frame = silo_tonemap_vt_filter_frame,
    },
};

static const AVFilterPad silo_tonemap_vt_outputs[] = {
    {
        .name         = "default",
        .type         = AVMEDIA_TYPE_VIDEO,
        .config_props = silo_tonemap_vt_config_output,
    },
};

const FFFilter ff_vf_silo_tonemap_vt = {
    .p.name         = "silo_tonemap_vt",
    .p.description  = NULL_IF_CONFIG_SMALL("Silo zero-copy Metal 3D-LUT HDR-to-SDR tone mapping and fused scaling for VideoToolbox."),
    .priv_size      = sizeof(SiloTonemapVTContext),
    .p.priv_class   = &silo_tonemap_vt_class,
    .init           = silo_tonemap_vt_init,
    .uninit         = silo_tonemap_vt_uninit,
    FILTER_INPUTS(silo_tonemap_vt_inputs),
    FILTER_OUTPUTS(silo_tonemap_vt_outputs),
    FILTER_QUERY_FUNC(silo_tonemap_vt_query_formats),
    .flags_internal = FF_FILTER_FLAG_HWFRAME_AWARE,
    .p.flags        = AVFILTER_FLAG_HWDEVICE,
};
